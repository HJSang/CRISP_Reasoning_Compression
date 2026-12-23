"""Qwen3-8B baselines for CRISP on Miles, using the same training prompts and loader conventions as run_crisp.py.

  --mode sft : off-policy context distillation (SFT on concise teacher samples under the student prompt).
  --mode dler: DLER-style GRPO (over-length responses earn 0, zero-variance groups dropped, clip-high 0.28, no KL).

Defaults to LoRA (--train-mode lora, rank 16, alpha 32, lr 1e-5; pass --train-mode full for full-parameter runs).
Under LoRA, adapters are written to <output-dir>/<run-id>/checkpoints/iter_N/adapter (merge with
tools/opsd/merge_lora.py before 30K/64K evaluation).
"""

import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import typer

import miles.utils.external_utils.command_utils as U

_HERE = str(Path(__file__).resolve().parent)


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    mode: str = "sft"
    train_mode: Literal["lora", "full"] = "lora"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: str = "all-linear"
    run_id: str = "q8b-baseline"
    model_path: str = "/root/models/Qwen3-8B"
    data_path: str = ""
    num_rollout: int = 2
    lr: float | None = None
    seed: int = 1234
    rollout_seed: int = 42
    megatron_path: str = "/root/Megatron-LM"

    @property
    def is_lora(self) -> bool:
        return self.train_mode == "lora"

    @property
    def resolved_lr(self) -> float:
        if self.lr is not None:
            return self.lr
        return 1e-5 if self.is_lora else 1e-6


def execute(args: ScriptArgs):
    assert args.mode in ("sft", "dler"), args.mode
    run_dir = f"{args.output_dir}/{args.run_id}"
    model = shlex.quote(args.model_path)
    if args.is_lora:
        ckpt_args = (
            f"--hf-checkpoint {model} --megatron-to-hf-mode bridge "
            f"--save {shlex.quote(run_dir + '/checkpoints')} --save-interval {args.num_rollout} "
        )
        lora_args = (
            f"--lora-rank {args.lora_rank} --lora-alpha {args.lora_alpha} --lora-dropout {args.lora_dropout} "
            f'--target-modules "{args.target_modules}" --no-gradient-accumulation-fusion '
            + ("--lora-base-cpu-backup " if args.mode == "dler" else "")
        )
    else:
        ckpt_args = (
            f"--hf-checkpoint {model} --load {model} --megatron-to-hf-mode bridge --finetune --no-load-optim --no-load-rng "
            f"--save-interval {args.num_rollout} --save-hf {shlex.quote(run_dir + '/hf/step_{rollout_id}')} "
        )
        lora_args = ""
    common = (
        ckpt_args
        + lora_args
        + f"--prompt-data {shlex.quote(args.data_path)} --rollout-shuffle --num-rollout {args.num_rollout} "
        f"--optimizer adam --lr {args.resolved_lr!r} --lr-decay-style constant --adam-beta1 0.9 --clip-grad 1.0 "
        "--tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 1 --context-parallel-size 1 "
        "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
        "--use-dynamic-batch-size --max-tokens-per-gpu 10240 --seq-length 10240 "
        "--actor-num-nodes 1 --actor-num-gpus-per-node 4 --num-gpus-per-node 4 --train-backend megatron "
        f"--seed {args.seed} --rollout-seed {args.rollout_seed} --attention-dropout 0 --hidden-dropout 0 "
        "--accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 "
    )
    if args.mode == "sft":
        # distill_qwen masks = chat-template prompt + the raw sampled text + <|im_end|>: the tokens CRISP's student sees.
        mode_args = (
            "--rollout-function-path miles.rollout.sft_rollout.generate_rollout --input-key messages "
            "--loss-mask-type distill_qwen --rollout-batch-size 32 --global-batch-size 32 "
            "--loss-type sft_loss --calculate-per-token-loss --disable-compute-advantages-and-returns --debug-train-only "
            "--weight-decay 0.01 --adam-beta2 0.999 "
        )
    else:
        lora_sglang = (
            f"--sglang-lora-backend triton --sglang-max-lora-rank {args.lora_rank} " if args.is_lora else ""
        )
        mode_args = (
            "--input-key problem --label-key label --apply-chat-template --custom-rm-path dler_rm.reward "
            "--rollout-batch-size 32 --n-samples-per-prompt 8 --global-batch-size 256 "
            "--rollout-max-response-len 4096 --rollout-temperature 1.0 "
            "--dynamic-sampling-filter-path miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std "
            "--over-sampling-batch-size 48 "
            "--advantage-estimator grpo --eps-clip 0.2 --eps-clip-high 0.28 --entropy-coef 0 "
            "--calculate-per-token-loss "
            "--weight-decay 0.1 --adam-beta2 0.98 "
            f"--colocate --rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.5 {lora_sglang}"
            f"--save-debug-rollout-data {shlex.quote(run_dir + '/rollouts/{rollout_id}.pt')} "
        )
    args.create_backend().execute_train(
        train_args=(common + mode_args + U.get_default_wandb_args(__file__, run_id=args.run_id, opsd_profile=True)).strip(),
        megatron_model_type="qwen3-8B",
        megatron_path=args.megatron_path,
        num_gpus_per_node=4,
        job_lifetime="launcher",
        # expandable_segments breaks the colocated rollout's memory saver, so only the SFT run (no engine) uses it.
        extra_env_vars={"PYTHONPATH": f"{args.megatron_path}:{U.repo_base_dir}:{_HERE}"}
        | ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"} if args.mode == "sft" else {}),
    )


@U.dataclass_cli
def main(args: ScriptArgs):
    execute(args)


if __name__ == "__main__":
    typer.run(main)
