"""Controlled Multi-Turn CRISP launcher on Miles (LoRA + ReTool v2 Python sandbox).

Supports three teacher-prompt placement strategies via ``--placement``:
  - ``sys``:   conciseness instruction inside the leading system message (1 teacher pass).
  - ``every``: instruction inserted before every assistant turn, kept in history (1 teacher pass).
  - ``last``:  ephemeral instruction inserted right before turn ``i`` only, keeping history clean and
               student-matched (one concurrent teacher pass per assistant turn).

By default (``--reasoning-only``) the KL loss masks to ``<think>...</think>`` tokens only. Pass
``--no-reasoning-only`` to score all assistant tokens.

Requires a local HF model under ``--model-dir/--model-name`` and a tool-calling JSONL dataset at
``--prompt-data`` (with list-of-dict ``prompt`` messages so ``multi_turn.generate`` injects tool specs).
"""

import shlex
from dataclasses import dataclass, field
from typing import Literal

import typer

import miles.utils.external_utils.command_utils as U


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = field(default_factory=U.create_run_id)
    placement: Literal["sys", "every", "last"] = "last"
    reasoning_only: bool = True
    model_dir: str = "/root/models"
    model_name: str = "Qwen3-8B"
    megatron_model_type: str = "qwen3-8B"
    prompt_data: str = "/root/datasets/dapo-math-17k/dapo-math-17k.jsonl"
    num_gpus_per_node: int = 4
    tensor_parallel_size: int = 2
    sglang_tp_size: int = 1
    sglang_mem_fraction: float = 0.45
    sglang_max_running_requests: int = 32
    sglang_chunked_prefill_size: int = 0
    lora_rank: int = 16
    lora_alpha: int = 32
    teacher_top_k: int = 128
    num_rollout: int = 100
    teacher_update_interval: int = 50
    global_batch_size: int = 32
    generate_max_turns: int = 12
    response_length: int = 16384
    sequence_length: int = 18432
    max_tokens_per_gpu: int = 18432
    lr: float = 5e-6
    recompute: bool = True
    disable_radix_cache: bool = True
    seed: int = 1234
    rollout_seed: int = 42
    megatron_path: str = "/root/Megatron-LM"
    extra_args: str = ""

    @property
    def model_path(self) -> str:
        return f"{self.model_dir}/{self.model_name}"

    @property
    def run_dir(self) -> str:
        return f"{self.output_dir}/{self.run_id}"

    @property
    def checkpoint_dir(self) -> str:
        return f"{self.run_dir}/checkpoints"


def execute(args: ScriptArgs):
    model = shlex.quote(args.model_path)
    save_dir = shlex.quote(args.checkpoint_dir)
    ro_flag = "--crisp-mt-reasoning-only " if args.reasoning_only else "--no-crisp-mt-reasoning-only "
    radix_flag = "--sglang-disable-radix-cache " if args.disable_radix_cache else ""
    chunk_flag = (
        f"--sglang-chunked-prefill-size {args.sglang_chunked_prefill_size} "
        if args.sglang_chunked_prefill_size > 0
        else ""
    )
    recompute_flag = (
        "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
        if args.recompute
        else ""
    )

    train_args = (
        f"--hf-checkpoint {model} --megatron-to-hf-mode bridge "
        f"--save {save_dir} --save-interval {args.teacher_update_interval} "
        f"--lora-rank {args.lora_rank} --lora-alpha {args.lora_alpha} --lora-dropout 0.0 "
        '--target-modules "all-linear" --no-gradient-accumulation-fusion --lora-base-cpu-backup '
        f"--prompt-data {shlex.quote(args.prompt_data)} --input-key prompt --label-key label "
        # Keep sample.prompt as list[dict] so multi_turn.generate injects tools=tool_specs via apply_chat_template.
        "--rollout-shuffle "
        "--custom-generate-function-path miles.rollout.crisp_multiturn.generate "
        f"--crisp-mt-placement {args.placement} {ro_flag}"
        "--generate-tool-specs-path examples.retool_v2.tool_sandbox.tool_specs "
        "--generate-execute-tool-function-path examples.retool_v2.tool_sandbox.execute_tool "
        "--generate-tool-call-parser qwen "
        f"--generate-max-turns {args.generate_max_turns} --log-multi-turn "
        f"--num-rollout {args.num_rollout} --rollout-batch-size {args.global_batch_size} --n-samples-per-prompt 1 "
        f"--rollout-max-response-len {args.response_length} "
        "--rollout-temperature 1.0 --rollout-top-p 1.0 --rollout-top-k -1 "
        f"--rollout-seed {args.rollout_seed} "
        f"--save-debug-rollout-data {shlex.quote(f'{args.run_dir}/rollouts/{{rollout_id}}.pt')} "
        "--custom-rm-path miles.rollout.crisp_multiturn.reward_func "
        "--custom-reward-post-process-path miles.rollout.crisp_multiturn.post_process_rewards "
        f"--crisp-teacher-adapter-dir {save_dir} "
        "--loss-type custom_loss --custom-loss-function-path "
        "miles.backends.training_utils.loss.hub.crisp_topk.crisp_topk_loss_function "
        f"--disable-compute-advantages-and-returns --calculate-per-token-loss --opd-log-prob-top-k {args.teacher_top_k} "
        f"--optimizer adam --lr {args.lr!r} --lr-decay-style constant --weight-decay 0.01 "
        "--adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 --clip-grad 1.0 "
        f"--tensor-model-parallel-size {args.tensor_parallel_size} --pipeline-model-parallel-size 1 --context-parallel-size 1 "
        f"--global-batch-size {args.global_batch_size} "
        f"--use-dynamic-batch-size --max-tokens-per-gpu {args.max_tokens_per_gpu} "
        f"--seq-length {args.sequence_length} --max-seq-len {args.sequence_length} "
        f"--actor-num-nodes {args.num_nodes} --actor-num-gpus-per-node {args.num_gpus_per_node} "
        f"--num-gpus-per-node {args.num_gpus_per_node} --colocate --train-backend megatron "
        f"{recompute_flag}"
        f"--rollout-num-gpus-per-engine {args.sglang_tp_size} --sglang-tp-size {args.sglang_tp_size} "
        f"--sglang-mem-fraction-static {args.sglang_mem_fraction} "
        f"--sglang-max-running-requests {args.sglang_max_running_requests} {chunk_flag}{radix_flag}"
        f"--sglang-lora-backend triton --sglang-max-lora-rank {args.lora_rank} "
        f"--seed {args.seed} --attention-dropout 0 --hidden-dropout 0 "
        "--accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 "
        f"{args.extra_args}"
    ).strip()

    backend = args.create_backend()
    backend.execute_train(
        train_args=train_args,
        megatron_model_type=args.megatron_model_type,
        megatron_path=args.megatron_path,
        num_gpus_per_node=args.num_gpus_per_node,
        job_lifetime="launcher",
        extra_env_vars={"PYTHONPATH": f"{args.megatron_path}:{U.repo_base_dir}"},
    )


@U.dataclass_cli
def main(args: ScriptArgs):
    execute(args)


if __name__ == "__main__":
    typer.run(main)
