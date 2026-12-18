"""CRISP on Miles: on-policy self-distillation toward a conciseness-instructed SGLang teacher.

The student samples from the unchanged question on the rollout engines. By default (``--train-mode lora``)
the student trains a LoRA adapter and the rollout engines themselves serve as the teacher: they score the
student's tokens after the conciseness-instructed prompt using their frozen base weights, and every
``--teacher-update-interval`` updates the saved adapter (``iter_N/adapter``) is loaded into the engines as
the refreshed teacher (no extra teacher GPU needed; radix cache is disabled on the scoring engines). Under
``--train-mode full`` or when ``--teacher-model-name`` names a different teacher model, a second SGLang
server on ``--teacher-gpu`` scores the student's tokens with ``--disable-radix-cache``. Training minimizes
KL(student || teacher) over the teacher's top ``--teacher-top-k`` tokens plus one bucket for the rest of
the vocabulary.

Two variants share this recipe:
  --teacher-model-name: a stronger teacher with the student's tokenizer (for example
      Qwen3-14B for a Qwen3-8B student). It cannot load student checkpoints, so it
      needs --no-refresh-teacher.
  --grpo-group-size G: G responses per prompt, graded against the row's label, and a
      GRPO policy loss added to --kl-coef times the reverse KL. The reward needs
      finished responses: raise --response-length (and --sequence-length,
      --max-tokens-per-gpu) and pass --recompute.
  --kl-pass-rate-weight: with --grpo-group-size, weight each response's reverse KL by its prompt
      group's pass rate, so prompts the student cannot solve are not compressed.

Defaults follow workspace/execution-configs/qwen3-8b-opsd-length-prune.json where
they carry over. This is a new Miles implementation, not a validated paper
reproduction: the paper sums the KL over the full vocabulary.

Mixed data (--harbor-tasks-dir): rows with metadata.domain == "terminal" are worked
live, as multi-turn agent episodes in a sandbox, by Harbor running inside the
rollout workers (examples/experimental/harbor). The teacher scores the whole
episode. This needs Harbor and the sandbox credentials of that example, and
--sequence-length / --max-tokens-per-gpu of at least --max-seq-len.

Requires local HF checkpoints and JSONL rows from tools/opsd/prepare_crisp.py.
No downloads are started by this recipe. Ray takes GPUs 0..--num-gpus-per-node-1;
the teacher server needs a GPU beyond them.

Args:
  --model-dir / --model-name / --megatron-model-type: Student checkpoint and its Megatron definition.
  --converted-checkpoint: Start from <model>_torch_dist (tools/convert_hf_to_torch_dist.py) instead of
      loading the HF checkpoint through Megatron-Bridge; needed for the Qwen3.5 line.
  --data-dir / --dataset-name / --output-dir: Input rows and output root.
  --num-rollout: Updates; one rollout of --global-batch-size responses each.
  --teacher-update-interval: Updates between HF exports of the student.
  --refresh-teacher / --no-refresh-teacher: Load each export into the teacher, or keep the teacher fixed.
  --teacher-top-k: Teacher tokens kept per position; 0 switches to sampled-token Miles OPD.
  --train-mode: Train a LoRA adapter (lora, default) or all parameters (full).
  --lora-rank / --lora-alpha / --lora-dropout / --target-modules: LoRA adapter configuration.
  --checkpoint-service / --save-upload-uri: Enable Miles' manifest checkpoint service and optional background
      S3/GCS upload (``s3://bucket/prefix``) of committed LoRA checkpoints (requires ``--train-mode lora`` when
      refreshing the teacher).
  --lora-adapter-path / --load-download-dir: Resume a LoRA run from a local checkpoint service root, adapter
      directory, or remote ``s3://`` prefix.
  --teacher-gpu / --teacher-port / --teacher-mem-fraction: External teacher server placement (used for --train-mode full or --teacher-model-name).
  --tensor-parallel-size / --num-gpus-per-node: Training and rollout layout.
  --recompute / --no-recompute: Recompute activations in the backward pass (long sequences).
  --calculate-per-token-loss / --no-calculate-per-token-loss: Weight every response token equally instead of
      averaging within each response first (avoids short-trace gradient bias).
  --harbor-tasks-dir: One Harbor task directory per metadata.instance_id; enables live episodes.
  --harbor-env-type / --tito-model / --max-seq-len / --session-server-workers / --agent-timeout: Episode settings.
  --extra-args: Further train.py flags, for example the CPU-offloaded optimizer a 27B student needs.
  --teacher-extra-args: Further sglang.launch_server flags for the teacher server.

Raw token tapes and checkpoints land under --output-dir/--run-id; keep these private.

Example:
  python scripts/run_crisp.py --model-dir /root/models --data-dir /root/datasets --num-rollout 2
"""

import json
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import typer

import miles.utils.external_utils.command_utils as U


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = field(default_factory=U.create_run_id)
    model_dir: str = "/root/models"
    model_name: str = "Qwen3-8B"
    megatron_model_type: str = "qwen3-8B"
    converted_checkpoint: bool = False
    teacher_model_name: str = ""
    data_dir: str = "/root/datasets"
    dataset_name: str = "crisp-concise.jsonl"
    num_gpus_per_node: int = 4
    tensor_parallel_size: int = 2
    train_mode: Literal["lora", "full"] = "lora"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: str = "all-linear"
    lora_base_cpu_backup: bool = True
    checkpoint_service: bool = False
    save_upload_uri: str = ""
    save_upload_allow_user_credentials: bool = False
    keep_recent_checkpoints: int | None = None
    lora_adapter_path: str = ""
    load_download_dir: str = ""
    teacher_gpu: int = 7
    teacher_port: int = 13141
    teacher_mem_fraction: float = 0.6
    teacher_top_k: int = 128
    num_rollout: int = 2
    teacher_update_interval: int = 50
    refresh_teacher: bool = True
    grpo_group_size: int = 0
    kl_coef: float = 1.0
    kl_pass_rate_weight: bool = False
    calculate_per_token_loss: bool = True
    late_anchor_start: int = 0
    late_anchor_end: int = 0
    global_batch_size: int = 32
    # One full-length sequence per microbatch: two (20480 tokens) ran an 8B TP2 rank out of a 178 GiB GPU.
    max_tokens_per_gpu: int = 10240
    response_length: int = 8192
    sequence_length: int = 10240
    recompute: bool = False
    extra_args: str = ""
    teacher_extra_args: str = ""
    harbor_tasks_dir: str = ""
    harbor_env_type: str = "agentenv"
    harbor_env_kwargs: str = ""
    agent_model_name: str = "model"
    agent_timeout: int = 900
    tito_model: str = "qwen3"
    max_seq_len: int = 32768
    session_server_workers: int = 8
    lr: float | None = None
    sglang_mem_fraction: float = 0.4
    seed: int = 1234
    rollout_seed: int = 42
    megatron_path: str = "/root/Megatron-LM"

    def __post_init__(self):
        if self.num_gpus_per_node % self.tensor_parallel_size:
            raise ValueError("The GPU count must be divisible by the tensor-parallel size")
        if self.train_mode == "lora" and self.lora_rank < 1:
            raise ValueError("LoRA training requires a positive --lora-rank")
        if self.uses_external_teacher and self.teacher_gpu < self.num_gpus_per_node:
            raise ValueError("The teacher GPU must lie beyond the GPUs Ray takes for training and rollout")
        if self.teacher_update_interval < 1:
            raise ValueError("The teacher update interval must be positive; use --no-refresh-teacher to freeze it")
        if self.refresh_teacher and self.teacher_model_name not in ("", self.model_name):
            raise ValueError("A different teacher model cannot load student checkpoints; pass --no-refresh-teacher")
        if self.grpo_group_size and (not self.teacher_top_k or self.global_batch_size % self.grpo_group_size):
            raise ValueError("GRPO + CRISP needs the top-k teacher signal and a batch of whole prompt groups")
        if self.kl_pass_rate_weight and not self.grpo_group_size:
            raise ValueError("--kl-pass-rate-weight needs graded prompt groups (--grpo-group-size)")
        if self.uses_checkpoint_service and (not self.is_lora) and self.refresh_teacher:
            raise ValueError(
                "Checkpoint service cannot run full-parameter --refresh-teacher (post-save hook); use --train-mode lora"
            )
        if self.lora_adapter_path and not self.is_lora:
            raise ValueError("--lora-adapter-path requires --train-mode lora")

    @property
    def is_lora(self) -> bool:
        return self.train_mode == "lora"

    @property
    def uses_checkpoint_service(self) -> bool:
        return (
            self.checkpoint_service
            or bool(self.save_upload_uri)
            or bool(self.load_download_dir)
            or "://" in self.lora_adapter_path
        )

    @property
    def uses_external_teacher(self) -> bool:
        return (not self.is_lora) or self.teacher_model_name not in ("", self.model_name)

    @property
    def resolved_lr(self) -> float:
        if self.lr is not None:
            return self.lr
        return 1e-5 if self.is_lora else 1e-6

    @property
    def checkpoint_dir(self) -> str:
        return f"{self.run_dir}/checkpoints"

    @property
    def model_path(self) -> str:
        return f"{self.model_dir}/{self.model_name}"

    @property
    def teacher_model_path(self) -> str:
        return f"{self.model_dir}/{self.teacher_model_name or self.model_name}"

    @property
    def run_dir(self) -> str:
        return f"{self.output_dir}/{self.run_id}"

    @property
    def teacher_url(self) -> str:
        return f"http://127.0.0.1:{self.teacher_port}"

    @property
    def harbor_trials_dir(self) -> str:
        return f"{self.run_dir}/harbor_trials"


def _start_teacher(args: ScriptArgs, backend) -> None:
    """Runs after the launcher preamble, which kills every SGLang process on the node."""
    # Disable radix cache on scoring teachers: prefix-cache hits shift SGLang input_top_logprobs vs cold prefill.
    backend.exec_command_cpu(
        f"mkdir -p {shlex.quote(args.run_dir)} && "
        f"CUDA_VISIBLE_DEVICES={args.teacher_gpu} nohup python3 -m sglang.launch_server "
        f"--model-path {shlex.quote(args.teacher_model_path)} --host 127.0.0.1 --port {args.teacher_port} "
        f"--mem-fraction-static {args.teacher_mem_fraction} --disable-radix-cache {args.teacher_extra_args} "
        f"> {shlex.quote(f'{args.run_dir}/teacher.log')} 2>&1 & "
        f"timeout 1800 bash -c 'until curl -sf {args.teacher_url}/health_generate > /dev/null; do sleep 5; done'"
    )


def _algorithm_args(args: ScriptArgs) -> str:
    topk_loss = "miles.backends.training_utils.loss.hub.crisp_topk"
    per_token = "--calculate-per-token-loss " if args.calculate_per_token_loss else ""
    late_anchor = (
        f"--crisp-late-anchor-start {args.late_anchor_start} --crisp-late-anchor-end {args.late_anchor_end} "
        if args.late_anchor_start > 0
        else ""
    )
    if args.grpo_group_size:
        return (
            f"--loss-type custom_loss --custom-loss-function-path {topk_loss}.crisp_grpo_loss_function "
            f"--advantage-estimator grpo --entropy-coef 0.0 --rm-type dual_path_math --label-key label "
            f"{per_token}{late_anchor}--opd-log-prob-top-k {args.teacher_top_k} --opd-kl-coef {args.kl_coef!r} "
            + ("--crisp-kl-pass-rate-weight " if args.kl_pass_rate_weight else "")
        )
    if args.teacher_top_k:
        return (
            _topk_loss_args(top_k=args.teacher_top_k, calculate_per_token_loss=args.calculate_per_token_loss)
            + late_anchor
        )
    return (
        # Zero task reward: the only signal is the sampled-token reverse KL to the teacher.
        "--loss-type policy_loss --advantage-estimator grpo --entropy-coef 0.0 "
        f"{per_token}--use-opd --opd-type sglang --opd-kl-coef 1.0 --opd-log-prob-top-k 0 "
    )


def _rollout_args(
    *, data_path: str, num_rollout: int, num_prompts: int, group_size: int, response_length: int, rollout_seed: int,
    run_dir: str,
) -> str:
    """The CRISP rollout block; shared with the LoRA launchers that take --crisp-data."""
    return (
        f"--prompt-data {shlex.quote(data_path)} --input-key problem --metadata-key metadata "
        "--custom-generate-function-path miles.rollout.crisp.generate "
        f"--rollout-shuffle --num-rollout {num_rollout} "
        f"--rollout-batch-size {num_prompts} --n-samples-per-prompt {group_size} "
        f"--rollout-max-response-len {response_length} "
        "--rollout-temperature 1.0 --rollout-top-p 1.0 --rollout-top-k -1 "
        f"--rollout-seed {rollout_seed} "
        f"--save-debug-rollout-data {shlex.quote(f'{run_dir}/rollouts/{{rollout_id}}.pt')} "
    )


def _teacher_args(*, teacher_url: str | None) -> str:
    """Teacher scoring; without a teacher server the rollout engines score (their base weights under LoRA)."""
    server = f"--rm-url {teacher_url}/generate " if teacher_url else ""
    return (
        "--custom-rm-path miles.rollout.crisp.reward_func "
        "--custom-reward-post-process-path miles.rollout.crisp.post_process_rewards " + server
    )


def _topk_loss_args(*, top_k: int, calculate_per_token_loss: bool = True) -> str:
    per_token = "--calculate-per-token-loss " if calculate_per_token_loss else ""
    return (
        "--loss-type custom_loss --custom-loss-function-path "
        "miles.backends.training_utils.loss.hub.crisp_topk.crisp_topk_loss_function "
        f"--disable-compute-advantages-and-returns {per_token}--opd-log-prob-top-k {top_k} "
    )


def _episode_args(args: ScriptArgs) -> tuple[str, dict[str, str]]:
    """Flags and worker environment for live episodes: the wiring of the in-process Harbor example."""
    # The example is not a package; it is imported only when episodes are requested, and its preflight then
    # checks Harbor, the sandbox CLI and credentials on this host.
    example_dir = U.repo_base_dir / "examples/experimental/harbor"
    sys.path.insert(0, str(example_dir))
    from harbor_agent_function import task_dir_errors
    from launch_common import agentic_pythonpath_dirs, harbor_env_vars

    # Only the terminal rows of a mixed file name a task directory.
    with open(f"{args.data_dir}/{args.dataset_name}") as rows:
        metadata = [json.loads(row)["metadata"] for row in rows if row.strip()]
    instance_ids = dict.fromkeys(row["instance_id"] for row in metadata if row.get("domain") == "terminal")
    if errors := task_dir_errors(Path(args.harbor_tasks_dir), instance_ids):
        raise ValueError(f"{len(errors)} terminal row(s) have no usable Harbor task directory:\n  " + "\n  ".join(errors))
    flags = (
        "--custom-agent-function-path harbor_agent_function.run "
        f"--tito-model {args.tito_model} --use-session-server --session-server-workers {args.session_server_workers} "
        f"--max-seq-len {args.max_seq_len} "
        "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_no_aborted "
    )
    pythonpath = ":".join([args.megatron_path, *agentic_pythonpath_dirs(), str(U.repo_base_dir)])
    return flags, {"PYTHONPATH": pythonpath, **harbor_env_vars(args)}


def execute(args: ScriptArgs):
    model = shlex.quote(args.model_path)
    group_size = args.grpo_group_size or 1
    if args.is_lora:
        if args.converted_checkpoint:
            source = f"--hf-checkpoint {model} --ref-load {shlex.quote(args.model_path + '_torch_dist')} "
        else:
            source = f"--hf-checkpoint {model} --megatron-to-hf-mode bridge "
        save_dir = shlex.quote(args.checkpoint_dir)
        checkpoint = f"{source}--save {save_dir} --save-interval {args.teacher_update_interval} "
        if args.uses_checkpoint_service:
            checkpoint += "--custom-checkpointer-path miles.utils.checkpoint_service.plugin.create_checkpointer "
            if args.save_upload_uri:
                checkpoint += f"--save-upload-uri {shlex.quote(args.save_upload_uri)} "
            if args.save_upload_allow_user_credentials:
                checkpoint += "--save-upload-allow-user-credentials "
        if args.keep_recent_checkpoints is not None:
            checkpoint += f"--keep-recent-checkpoints {args.keep_recent_checkpoints} "
        if args.lora_adapter_path:
            checkpoint += f"--lora-adapter-path {shlex.quote(args.lora_adapter_path)} "
        if args.load_download_dir:
            checkpoint += f"--load-download-dir {shlex.quote(args.load_download_dir)} "
        lora = (
            f"--lora-rank {args.lora_rank} --lora-alpha {args.lora_alpha} --lora-dropout {args.lora_dropout} "
            f'--target-modules "{args.target_modules}" --no-gradient-accumulation-fusion '
            + ("--lora-base-cpu-backup " if args.lora_base_cpu_backup else "")
        )
    else:
        if args.converted_checkpoint:
            # Architectures Megatron-Bridge cannot map (the Qwen3.5 line) start from a converted checkpoint.
            source = f"--hf-checkpoint {model} --ref-load {shlex.quote(args.model_path + '_torch_dist')} "
        else:
            source = f"--hf-checkpoint {model} --load {model} --megatron-to-hf-mode bridge "
        checkpoint = (
            f"{source}--finetune --no-load-optim --no-load-rng "
            f"--save-interval {args.teacher_update_interval} "
            f"--save-hf {shlex.quote(f'{args.run_dir}/hf/step_{{rollout_id}}')} "
        )
        if args.refresh_teacher:
            checkpoint += (
                "--custom-megatron-post-save-hook-path miles.rollout.crisp.refresh_teacher "
                f"--crisp-teacher-url {args.teacher_url} "
            )
        lora = ""
    rollout = _rollout_args(
        data_path=f"{args.data_dir}/{args.dataset_name}", num_rollout=args.num_rollout,
        num_prompts=args.global_batch_size // group_size, group_size=group_size,
        response_length=args.response_length, rollout_seed=args.rollout_seed, run_dir=args.run_dir,
    )
    if args.uses_external_teacher:
        teacher = _teacher_args(teacher_url=args.teacher_url)
    else:
        teacher = _teacher_args(teacher_url=None)
        if args.refresh_teacher:
            teacher += f"--crisp-teacher-adapter-dir {shlex.quote(args.checkpoint_dir)} "
    optimizer = (
        f"--optimizer adam --lr {args.resolved_lr!r} --lr-decay-style constant --weight-decay 0.01 "
        "--adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 --clip-grad 1.0 "
    )
    parallel = (
        f"--tensor-model-parallel-size {args.tensor_parallel_size} --pipeline-model-parallel-size 1 --context-parallel-size 1 "
        f"--global-batch-size {args.global_batch_size} "
        f"--use-dynamic-batch-size --max-tokens-per-gpu {args.max_tokens_per_gpu} --seq-length {args.sequence_length} "
        f"--actor-num-nodes {args.num_nodes} --actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} --colocate --train-backend megatron "
    )
    if args.recompute:
        parallel += "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
    inference = f"--rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static {args.sglang_mem_fraction} "
    if args.is_lora:
        inference += f"--sglang-lora-backend triton --sglang-max-lora-rank {args.lora_rank} "
    if not args.uses_external_teacher:
        # Rollout engines double as the scoring teacher; disable radix cache so teacher input_top_logprobs stay exact.
        inference += "--sglang-disable-radix-cache "
    misc = (
        f"--seed {args.seed} --attention-dropout 0 --hidden-dropout 0 "
        "--accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 "
    )
    episodes, episode_env = _episode_args(args) if args.harbor_tasks_dir else ("", None)
    backend = args.create_backend()
    backend.execute_train(
        train_args=(
            checkpoint
            + lora
            + rollout
            + episodes
            + teacher
            + _algorithm_args(args)
            + optimizer
            + parallel
            + inference
            + misc
            + U.get_default_wandb_args(__file__, run_id=args.run_id, opsd_profile=True)
            + f" {args.extra_args}"
        ).strip(),
        megatron_model_type=args.megatron_model_type,
        megatron_path=args.megatron_path,
        num_gpus_per_node=args.num_gpus_per_node,
        job_lifetime="launcher",
        before_ray_job_submit=(lambda: _start_teacher(args, backend)) if args.uses_external_teacher else None,
        extra_env_vars=episode_env,
    )


@U.dataclass_cli
def main(args: ScriptArgs):
    execute(args)


if __name__ == "__main__":
    typer.run(main)
