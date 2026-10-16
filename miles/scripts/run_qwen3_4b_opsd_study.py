"""Full-parameter, non-thinking dense Qwen3, Gemma 3 and Olmo 3 OPSD study and capacity smoke runs.

Requires a pinned local base checkpoint, filtered study JSONL, and an isolated
Ray cluster. The effective batch remains four when tuning microbatch size.
Gemma 3 needs a text-only Gemma3ForCausalLM checkpoint extracted from
google/gemma-3-4b-it (config, safetensors, tokenizer and chat template).
Olmo 3 uses the allenai/Olmo-3-7B-Instruct checkpoint as published; SGLang serves it
with its Olmo 2 implementation, which already handles the Olmo 3 sliding windows and
full-attention-only YaRN.
Evaluation workers consume immutable full HF checkpoints separately. Previous
LoRA capacity measurements do not validate this full-parameter recipe.
Set WANDB_ENTITY and WANDB_PROJECT after authenticating the SDK on every worker
to enable the restricted OPSD tracking profile; credentials never enter argv.

Args:
  --model-dir / --data-dir / --output-dir: Local checkpoint, input and result roots.
  --context: none, answer, worked, unrelated, or empty-wrapper diagnostic.
  --target: frozen, current, or transported full-vocabulary distribution.
  --num-rollout: Completed updates; at most 64 normally or 88 for the cyclic screen.
  --micro-batch-size: One, two, or four; sample-mean loss preserves weighting.
  --initial-checkpoint: Optional starting full HF or native checkpoint; Adam resets.
  --stop-after-rollout: Stop this job early while retaining the planned eval cadence.
  --save-checkpoints: Opt in to recovery saves; otherwise only temporary eval snapshots.
  --snapshot-interval: Export interval; seven for a seven-update warm-up, one for branches.
  --retain-final-snapshot: Keep the final HF snapshot until paired branches have consumed it.
  --model-name: Qwen3-1.7B, Qwen3-4B, Qwen3-8B, gemma-3-4b-text or Olmo-3-7B-Instruct (math only); the
      legacy entrypoint name stays stable. The cyclic screen accepts Qwen3-4B/8B, gemma-3-4b-text and
      Olmo-3-7B-Instruct. Olmo 3 has no thinking mode, so --thinking is rejected for it.
      Gemma rollouts run without SGLang deterministic inference (wrong log-probs past 2048 tokens).
  --task: Math or code prompt contract.
  --teacher-ema-decay / --ema-source: Optional EMA policy and its matched FP32 warm-up state.
  --cyclic-teacher-policy: Fixed original or refresh after each completed PI/OPD cycle.
  --cyclic-pi-updates / --cyclic-opd-updates: Positive phase lengths.
  --cyclic-optimizer-policy: Reset Adam each phase (default), or carry moments and counters.
  --cyclic-lr-schedule: Constant (default), or global linear 5e-6 to 5e-7 on applied updates.
  --cyclic-pi-token-clip: Optional point-wise vocabulary clip on worked-PI updates only (OPD stays unclipped).
  --cyclic-opd-context: none (default OPD) or worked, which replaces each cycle's OPD slots with PI updates.
  --thinking: Render student and teacher prefixes with the thinking chat template (default non-thinking).
  --alpha-schedule kl_budget: KL-budgeted alpha targets with --alpha-kl-budget, --alpha-max, --alpha-window and
      --alpha-eos-anchor; no PI/OPD phases, and the cyclic phase lengths only place the evaluations.
  --alpha-schedule per_update --alpha-preset square|constant|shuffled|block: one alpha per update on the cyclic
      refresh/Adam layout (dose 72/88 for 9/2); --alpha-shuffle-seed fixes the shuffled order.
  --eval-schedule: phase (default) or cycle_ends (validation at cycle ends, benchmarks at 0/mid/end).
  --rollout-max-response-len / --seq-length: Response cap (4096) and packed length (8192); target budgets scale.

Example:
  MILES_SCRIPT_EXTERNAL_RAY=1 python scripts/run_qwen3_4b_opsd_study.py --num-rollout 2
  MILES_SCRIPT_EXTERNAL_RAY=1 python scripts/run_qwen3_4b_opsd_study.py --model-name gemma-3-4b-text \\
      --num-rollout 88 --cyclic-teacher-policy cycle_refresh --cyclic-pi-updates 9 --cyclic-opd-updates 2 \\
      --evaluation-queue /path/to/queue
"""

import math
import os
import random
import shlex
from dataclasses import dataclass, field
from typing import Literal

import typer

import miles.utils.external_utils.command_utils as U

_MODEL_NAMES = Literal["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "gemma-3-4b-text", "Olmo-3-7B-Instruct"]


@dataclass(frozen=True)
class _Model:
    megatron_model_type: str
    tasks: tuple[str, ...]
    cyclic_tasks: tuple[str, ...]
    # CPU teacher-target budget per worker and per microbatch sample, at TP2 and a 4096-token response.
    target_cache_gib: int = 8
    target_microbatch_gib_per_sample: int = 2
    deterministic_rollout: bool = True
    # Alpha targets stage PI, no-PI and combined distributions on CPU (four response-sized tensors).
    alpha_staging_gib: int = 24
    # Whether the chat template has an enable_thinking switch.
    thinking_template: bool = True
    # Model-specific SGLang server flags.
    sglang_args: str = ""


_MODELS: dict[str, _Model] = {
    "Qwen3-1.7B": _Model("qwen3-1.7B", tasks=("math", "code"), cyclic_tasks=()),
    "Qwen3-4B": _Model("qwen3-4B", tasks=("math", "code"), cyclic_tasks=("math",)),
    "Qwen3-8B": _Model("qwen3-8B", tasks=("math", "code"), cyclic_tasks=("math",)),
    # Text-only checkpoint directory; the 262208-token vocabulary makes one full
    # 4096-token response target 4096 * 131136 * 4 B, just above 2 GiB per TP rank.
    # SGLang deterministic inference diverges from HF past position 2048 for Gemma 3.
    "gemma-3-4b-text": _Model(
        "gemma-3-4b-it", tasks=("math",), cyclic_tasks=("math",), target_cache_gib=9,
        target_microbatch_gib_per_sample=3, deterministic_rollout=False, alpha_staging_gib=40,
    ),
    # Published checkpoint, unchanged. SGLang registers no Olmo3ForCausalLM; its Olmo2 model
    # implements Olmo 3 (sliding windows from layer_types, YaRN on full-attention layers only).
    # The 100278-token vocabulary keeps the Qwen3 target budgets.
    "Olmo-3-7B-Instruct": _Model(
        "olmo-3-7b-instruct", tasks=("math",), cyclic_tasks=("math",), thinking_template=False,
        sglang_args="--sglang-json-model-override-args '{\"architectures\": [\"Olmo2ForCausalLM\"]}' ",
    ),
}


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = field(default_factory=U.create_run_id)
    model_dir: str = "/root/models"
    model_name: _MODEL_NAMES = "Qwen3-4B"
    task: str = "math"
    teacher_ema_decay: float | None = None
    ema_source: str | None = None
    cyclic_teacher_policy: str | None = None
    cyclic_pi_updates: int = 7
    cyclic_opd_updates: int = 4
    cyclic_optimizer_policy: str = "reset_each_phase"
    cyclic_lr_schedule: str = "constant"
    cyclic_pi_token_clip: float | None = None
    cyclic_opd_context: str = "none"
    cyclic_opd_divergence: str = "forward"
    thinking: bool = False
    alpha_schedule: str | None = None
    alpha_max: float = 1.0
    alpha_kl_budget: float | None = None
    alpha_window: int = 11
    alpha_eos_anchor: bool = True
    alpha_preset: str | None = None
    alpha_shuffle_seed: int = 137
    eval_schedule: str = "phase"
    rollout_max_response_len: int = 4096
    seq_length: int = 8192
    data_dir: str = "/root/datasets"
    dataset_name: str = "warmup.jsonl"
    num_gpus_per_node: int = 2
    num_rollout: int = 2
    stop_after_rollout: int | None = None
    micro_batch_size: int = 1
    context: str = "worked"
    target: str = "frozen"
    initial_checkpoint: str | None = None
    replay_path: str | None = None
    capture_full_update: bool = False
    evaluation_queue: str | None = None
    save_checkpoints: bool = False
    snapshot_interval: int = 1
    retain_final_snapshot: bool = False
    seed: int = 17
    rollout_seed: int = 17
    megatron_path: str = "/root/Megatron-LM"

    @property
    def model(self) -> _Model:
        return _MODELS[self.model_name]

    @property
    def alpha_values(self) -> list[float]:
        """Per-update alpha on the PI/OPD layout; every preset but pi_only carries the square schedule's dose.

        pi_only keeps the refresh/Adam layout but sets alpha to one on every update (no OPD targets)."""
        cycle = self.cyclic_pi_updates + self.cyclic_opd_updates
        square = [1.0 if update % cycle < self.cyclic_pi_updates else 0.0 for update in range(self.num_rollout)]
        dose = int(sum(square))
        if self.alpha_preset == "square":
            return square
        if self.alpha_preset == "constant":
            return [self.cyclic_pi_updates / cycle] * self.num_rollout
        if self.alpha_preset == "shuffled":
            shuffled = list(square)
            random.Random(self.alpha_shuffle_seed).shuffle(shuffled)
            return shuffled
        if self.alpha_preset == "block":
            return [1.0] * dose + [0.0] * (self.num_rollout - dose)
        if self.alpha_preset == "pi_only":
            return [1.0] * self.num_rollout
        raise ValueError("Unknown per-update alpha preset")

    @property
    def target_cache_gib(self) -> int:
        # Table budgets assume 4096-token responses; full-vocabulary targets scale with the cap.
        return math.ceil(self.model.target_cache_gib * self.rollout_max_response_len / 4096)

    @property
    def target_microbatch_gib_per_sample(self) -> int:
        return math.ceil(self.model.target_microbatch_gib_per_sample * self.rollout_max_response_len / 4096)

    def __post_init__(self):
        if self.model_name not in _MODELS or self.task not in self.model.tasks:
            raise ValueError("Use a supported model and one of its study tasks")
        if self.thinking and not self.model.thinking_template:
            raise ValueError("This model's chat template has no thinking mode")
        if not 0 < self.rollout_max_response_len < self.seq_length:
            raise ValueError("The response cap must leave room for the prompt inside --seq-length")
        if self.num_nodes != 1 or self.num_gpus_per_node != 2:
            raise ValueError("Study training requires one TP2/DP1 actor per node")
        limit = 88 if self.cyclic_teacher_policy is not None or self.alpha_schedule is not None else 64
        if not 1 <= self.num_rollout <= limit or self.micro_batch_size not in (1, 2, 4):
            raise ValueError(f"Use 1–{limit} updates and microbatch 1, 2 or 4 with effective batch four")
        if self.stop_after_rollout is not None and not 1 <= self.stop_after_rollout <= self.num_rollout:
            raise ValueError("Early stopping must be within the planned optimizer updates")
        if self.context not in {"none", "answer", "worked", "unrelated", "empty"}:
            raise ValueError("Unknown study context")
        if self.target not in {"frozen", "current", "transported"}:
            raise ValueError("Unknown study target")
        if not 1 <= self.snapshot_interval <= self.num_rollout:
            raise ValueError("Snapshot interval must fit the planned updates")
        if self.retain_final_snapshot and self.evaluation_queue is None:
            raise ValueError("Retaining a paired source requires its evaluation queue")
        if self.alpha_schedule is not None:
            self._validate_alpha()
        if self.eval_schedule not in {"phase", "cycle_ends"} or (
            self.eval_schedule != "phase" and self.cyclic_teacher_policy is None
        ):
            raise ValueError("The cycle-end evaluation schedule requires a cyclic run")
        if self.cyclic_teacher_policy is not None:
            self._validate_cyclic()
        elif (self.cyclic_optimizer_policy != "reset_each_phase" or self.cyclic_lr_schedule != "constant"
              or self.cyclic_pi_token_clip is not None or self.cyclic_opd_context != "none"
              or self.cyclic_opd_divergence != "forward"):
            raise ValueError("Cyclic optimizer/LR/clip policies require a cyclic teacher policy")

    def _validate_alpha(self):
        if self.alpha_schedule == "per_update":
            if self.cyclic_teacher_policy is None or self.alpha_preset not in {"square", "constant", "shuffled", "block", "pi_only"}:
                raise ValueError("Per-update alpha needs a cyclic refresh/Adam layout and a known preset")
            if self.alpha_kl_budget is not None or self.cyclic_pi_token_clip is not None or self.cyclic_opd_context != "none":
                raise ValueError("Per-update alpha has no KL budget, PI clip or worked OPD slots")
            return
        if self.alpha_preset is not None:
            raise ValueError("Alpha presets belong to the per-update schedule")
        if self.alpha_schedule != "kl_budget" or self.cyclic_teacher_policy is not None or self.task != "math":
            raise ValueError("The alpha schedule is the KL-budget math recipe without cyclic phases")
        if self.alpha_kl_budget is None or not self.alpha_kl_budget > 0 or not self.alpha_max > 0 or self.alpha_window < 1:
            raise ValueError("The alpha schedule needs a positive KL budget, alpha cap and window")
        if self.context != "worked" or self.target != "frozen" or self.micro_batch_size != 1:
            raise ValueError("Alpha training requires worked/frozen launch context and microbatch one")
        if self.teacher_ema_decay is not None or self.ema_source is not None or self.replay_path is not None:
            raise ValueError("Alpha training cannot combine EMA or replay")
        if self.save_checkpoints or self.evaluation_queue is None or self.snapshot_interval != 1:
            raise ValueError("Alpha evaluation requires its queue, temporary snapshots and the per-update decision")

    def _validate_cyclic(self):
        if self.cyclic_teacher_policy not in {"fixed_original", "cycle_refresh"}:
            raise ValueError("Unknown cyclic teacher policy")
        if self.cyclic_optimizer_policy not in {"reset_each_phase", "carry"}:
            raise ValueError("Unknown cyclic optimizer policy")
        if self.cyclic_opd_context not in {"none", "worked"}:
            raise ValueError("Unknown cyclic OPD-slot context")
        if self.cyclic_opd_divergence not in {"forward", "reverse"} or (
                self.cyclic_opd_divergence == "reverse" and self.alpha_schedule != "per_update"):
            raise ValueError("Reverse-KL OPD updates require the per-update alpha schedule")
        if self.cyclic_lr_schedule not in {"constant", "global_linear"}:
            raise ValueError("Unknown cyclic LR schedule")
        if min(self.cyclic_pi_updates, self.cyclic_opd_updates) < 1:
            raise ValueError("Cyclic phase lengths must be positive")
        if self.num_rollout % (self.cyclic_pi_updates + self.cyclic_opd_updates):
            raise ValueError("A cyclic job must end after a complete PI/OPD cycle")
        if self.task not in self.model.cyclic_tasks:
            raise ValueError("The cyclic screen supports Qwen3 4B/8B, Gemma 3 4B and Olmo 3 7B math only")
        if self.context != "worked" or self.target != "frozen" or self.micro_batch_size != 1:
            raise ValueError("Cyclic training requires worked/frozen launch context and microbatch one")
        if self.teacher_ema_decay is not None or self.ema_source is not None or self.replay_path is not None:
            raise ValueError("Cyclic training cannot combine EMA or replay")
        if self.save_checkpoints or self.retain_final_snapshot or self.stop_after_rollout is not None:
            raise ValueError("Cyclic jobs require complete cycles and temporary evaluation snapshots only")
        if self.evaluation_queue is None or self.snapshot_interval != 1:
            raise ValueError("Cyclic evaluation requires its queue and the per-update snapshot decision")


def execute(args: ScriptArgs):
    if os.environ.get("MILES_SCRIPT_EXTERNAL_RAY") != "1" or not os.environ.get("RAY_ADDRESS"):
        raise ValueError("Create an isolated Ray cluster and set MILES_SCRIPT_EXTERNAL_RAY=1 and RAY_ADDRESS")
    if args.capture_full_update and (args.replay_path is None or args.target != "frozen"):
        raise ValueError("Full-update capture is only for a frozen-teacher correctness replay")
    model = shlex.quote(f"{args.model_dir}/{args.model_name}")
    initial = shlex.quote(args.initial_checkpoint) if args.initial_checkpoint else model
    checkpoint = (
        f"--hf-checkpoint {model} --load {initial} --opd-teacher-load {model} "
        "--megatron-to-hf-mode bridge --finetune --no-load-optim --no-load-rng "
        "--start-rollout-id 0 "
    )
    if args.save_checkpoints:
        checkpoint += f"--save {shlex.quote(f'{args.output_dir}/{args.run_id}/checkpoints')} "
    if args.save_checkpoints or args.evaluation_queue is not None:
        snapshot_dir = "hf" if args.save_checkpoints else "eval-snapshots"
        checkpoint += (
            f"--save-interval {args.snapshot_interval} "
            f"--save-hf {shlex.quote(f'{args.output_dir}/{args.run_id}/{snapshot_dir}/step_{{rollout_id}}')} "
        )
    if args.evaluation_queue is not None:
        checkpoint += (
            "--custom-megatron-post-save-hook-path miles.utils.opsd_study.enqueue_evaluation "
            f"--opsd-eval-queue {shlex.quote(args.evaluation_queue)} "
        )
        if args.retain_final_snapshot:
            checkpoint += "--opsd-retain-final-eval-snapshot "
    rollout = (
        f"--prompt-data {shlex.quote(f'{args.data_dir}/{args.dataset_name}')} --input-key problem --metadata-key metadata "
        "--custom-generate-function-path miles.rollout.generate_hub.opsd.generate "
        f"--num-rollout {args.num_rollout} --rollout-batch-size 4 --n-samples-per-prompt 1 "
        f"--rollout-max-response-len {args.rollout_max_response_len} "
        "--rollout-temperature 1.0 --rollout-top-p 1.0 --rollout-top-k -1 "
        f"--rollout-seed {args.rollout_seed} "
        f"--save-debug-rollout-data {shlex.quote(f'{args.output_dir}/{args.run_id}/rollouts/{{rollout_id}}.pt')} "
    )
    if args.replay_path is not None:
        if args.num_rollout != 1:
            raise ValueError("Capacity replay permits one update only; study updates require fresh rollouts")
        rollout += f"--load-debug-rollout-data {shlex.quote(args.replay_path)} --debug-train-only "
        if args.capture_full_update:
            rollout += "--custom-megatron-before-train-step-hook-path tools.opsd.verify_full_update.capture_gradients "
    algorithm = (
        "--loss-type opsd_loss --disable-compute-advantages-and-returns "
        "--opsd-beta 0 --opsd-temperature 1.0 --opsd-token-clip 0 --opsd-reduction sample_mean "
        f"--opsd-context {args.context} --opsd-target {args.target} "
        f"--opsd-task {args.task} "
        f"--opsd-target-cache-gib {args.target_cache_gib} "
        f"--opsd-target-microbatch-gib {args.target_microbatch_gib_per_sample * args.micro_batch_size} "
        "--lora-rank 0 "
    )
    if args.thinking:
        algorithm += "--opsd-thinking "
    if args.alpha_schedule == "per_update":
        algorithm += (
            "--opsd-alpha-schedule per_update "
            f"--opsd-alpha-values {','.join(repr(value) for value in args.alpha_values)} "
            f"--opsd-aggregate-staging-gib {args.model.alpha_staging_gib} "
        )
    elif args.alpha_schedule is not None:
        algorithm += (
            f"--opsd-alpha-schedule {args.alpha_schedule} --opsd-alpha-max {args.alpha_max} "
            f"--opsd-alpha-kl-budget {args.alpha_kl_budget} --opsd-alpha-window {args.alpha_window} "
            + ("--opsd-alpha-eos-anchor " if args.alpha_eos_anchor else "")
            # Phase lengths only place the evaluations at the phase-study steps; no phases are trained.
            + f"--opsd-cyclic-pi-updates {args.cyclic_pi_updates} --opsd-cyclic-opd-updates {args.cyclic_opd_updates} "
            f"--opsd-aggregate-staging-gib {args.model.alpha_staging_gib} "
        )
    if args.eval_schedule != "phase":
        algorithm += f"--opsd-eval-schedule {args.eval_schedule} "
    if args.teacher_ema_decay is not None:
        algorithm += f"--opsd-teacher-ema-decay {args.teacher_ema_decay} "
    if args.ema_source is not None:
        algorithm += f"--opsd-ema-source {shlex.quote(args.ema_source)} "
    if args.cyclic_teacher_policy is not None:
        algorithm += (
            f"--opsd-cyclic-teacher-policy {args.cyclic_teacher_policy} "
            f"--opsd-cyclic-pi-updates {args.cyclic_pi_updates} "
            f"--opsd-cyclic-opd-updates {args.cyclic_opd_updates} "
            f"--opsd-cyclic-optimizer-policy {args.cyclic_optimizer_policy} "
            f"--opsd-cyclic-lr-schedule {args.cyclic_lr_schedule} "
        )
        if args.cyclic_pi_token_clip is not None:
            algorithm += f"--opsd-cyclic-pi-token-clip {args.cyclic_pi_token_clip} "
        if args.cyclic_opd_context != "none":
            algorithm += f"--opsd-cyclic-opd-context {args.cyclic_opd_context} "
        if args.cyclic_opd_divergence != "forward":
            algorithm += f"--opsd-cyclic-opd-divergence {args.cyclic_opd_divergence} "
    lr_schedule = "--lr-decay-style constant "
    if args.cyclic_lr_schedule == "global_linear":
        # Megatron advances after each update: N-1 intervals put the floor on update N.
        lr_schedule = f"--lr-decay-style linear --min-lr 5e-7 --lr-decay-iters {args.num_rollout - 1} "
    optimizer = (
        f"--optimizer adam --lr 5e-6 {lr_schedule}--weight-decay 0 "
        "--adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 --clip-grad 0.1 "
    )
    parallel = (
        "--tensor-model-parallel-size 2 --pipeline-model-parallel-size 1 --context-parallel-size 1 "
        f"--global-batch-size 4 --micro-batch-size {args.micro_batch_size} --seq-length {args.seq_length} "
        "--actor-num-nodes 1 --actor-num-gpus-per-node 2 --num-gpus-per-node 2 --colocate --train-backend megatron "
    )
    deterministic = "--sglang-enable-deterministic-inference " if args.model.deterministic_rollout else ""
    inference = (
        "--rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.4 "
        f"{deterministic}--sglang-sampling-backend pytorch "
        "--sglang-cuda-graph-max-bs-decode 4 --sglang-max-running-requests 4 "
        f"{args.model.sglang_args}"
    )
    misc = (
        f"--seed {args.seed} --attention-dropout 0 --hidden-dropout 0 "
        "--accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 "
    )
    if args.stop_after_rollout is not None:
        misc += f"--debug-exit-after-rollout {args.stop_after_rollout} "
    args.create_backend().execute_train(
        train_args=(
            checkpoint
            + rollout
            + algorithm
            + optimizer
            + parallel
            + inference
            + misc
            + U.get_default_wandb_args(__file__, run_id=args.run_id, opsd_profile=True)
        ).strip(),
        megatron_model_type=args.model.megatron_model_type,
        megatron_path=args.megatron_path,
        num_gpus_per_node=2,
        job_lifetime="launcher",
    )


@U.dataclass_cli
def main(args: ScriptArgs):
    execute(args)


if __name__ == "__main__":
    typer.run(main)
