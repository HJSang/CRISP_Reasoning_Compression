"""Restricted W&B payloads for the public CRISP / OPSD experiments (``--wandb-opsd-profile``).

Only explicitly named recipe fields and numeric metrics cross this boundary: no launch arguments, host
metadata, code, console output or raw responses. Authentication stays in the SDK's environment/netrc lookup,
never in run config.
"""

import json
import math
import re
from numbers import Real
from pathlib import Path
from typing import Any

import wandb

CONFIG_FIELDS = (
    "seed", "rollout_seed", "num_rollout", "global_batch_size", "micro_batch_size",
    "lr", "min_lr", "weight_decay", "adam_beta1", "adam_beta2", "adam_eps", "clip_grad", "lora_rank",
    "rollout_max_response_len", "rollout_temperature", "rollout_top_p", "rollout_top_k",
    "opd_log_prob_top_k", "opd_kl_coef", "n_samples_per_prompt",
)  # fmt: skip
METRIC_FIELDS = {
    "train/step", "train/opsd_reverse_kl", "train/grad_norm", "train/pg_loss", "train/loss",
    "train/lr-pg_0", "train/lr-pg_1", "rollout/step", "rollout/response_lengths",
    "rollout/truncated", "rollout/raw_reward", "rollout/rewards", "rollout/entropy",
    "perf/actor_train_time", "perf/actor_train_tok_per_s", "perf/train_time",
    "perf/step_time", "perf/save_model_time", "perf/train_wait_time",
    "perf/update_weights_time", "perf/rollout_time", "perf/tokens_per_gpu_per_sec",
    "perf/effective_tokens_per_gpu_per_sec", "perf/longest_sample_tokens_per_sec",
}  # fmt: skip
_MODELS = r"qwen3-(?:0p6b|4b|8b|14b)|qwen3p5-(?:4b|9b)|qwen3p8-27b|inkling2-mini|glm5p3-flash|deepseek-v4p1-flash"
_TEACHERS = r"qwen3-(?:8b|14b|32b)"


def run_name(group: str, *, seed: int) -> str:
    """Describe the recipe from a validated neutral run ID: no arbitrary group names or local paths reach W&B.

    The ID reads model, instruction variant, teacher signal, an optional different teacher model, an optional
    GRPO group size, the teacher refresh interval (0 = never refreshed), the seed and the attempt.
    """
    match = re.fullmatch(
        rf"crisp-({_MODELS})-(v1|v2|v1mix|v2mix)-(sampled|top[0-9]+)"
        rf"(?:-t({_TEACHERS}))?(?:-grpo([0-9]+))?-tu([0-9]+)-s([0-9]+)-r([0-9]+)",
        group,
    )
    if match is None or int(match[7]) != seed:
        raise ValueError("CRISP run name disagrees with its recipe")
    model, variant, signal, teacher, grpo, interval, _, attempt = match.groups()
    refresh = "frozen teacher" if interval == "0" else f"teacher refresh every {interval}"
    return (
        f"CRISP {model} | concise-instruction teacher {variant}{f' ({teacher})' if teacher else ''}"
        f" | SGLang teacher {signal} reverse KL{f' + GRPO x{grpo}' if grpo else ''}"
        f" | {refresh} | seed {seed} | attempt {attempt}"
    )


def settings(*, primary: bool, mode: str = "shared") -> wandb.Settings:
    # Explicit values override SDK/environment defaults that could reveal the host.
    return wandb.Settings(
        mode=mode, init_timeout=300, console="off", capture_loggers={}, silent=True,
        disable_code=True, disable_git=True, disable_job_creation=True,
        x_disable_meta=True, x_disable_stats=True, x_disable_machine_info=True, x_save_requirements=False,
        host="worker", program="opsd", program_abspath="opsd", program_relpath="opsd",
        x_label="primary" if primary else "metrics", x_primary=primary,
        x_update_finish_state=primary,
    )  # fmt: skip


def _number(value) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError("OPSD tracking only accepts numeric scalar metrics")
    if not math.isfinite(value):
        raise ValueError("OPSD tracking received a non-finite metric")
    return float(value)


def config(values: dict[str, Any]) -> dict[str, float]:
    """The approved numeric recipe fields out of the flat argument values."""
    return {key: _number(values[key]) for key in CONFIG_FIELDS if values.get(key) is not None}


def metrics(values: dict) -> dict:
    return {key: _number(value) for key, value in values.items() if key in METRIC_FIELDS}


def save_run_link(directory: Path, run) -> None:
    """The local run directory is private; never upload this operational record."""
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "wandb-link.tmp"
    temporary.write_text(json.dumps({"run_id": run.id, "url": run.url}))
    temporary.replace(directory / "wandb-link.json")
