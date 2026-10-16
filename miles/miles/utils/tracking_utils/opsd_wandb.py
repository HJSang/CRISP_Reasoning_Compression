"""Restricted W&B payloads for the public OPSD study.

Only explicitly named recipe fields and numeric metrics cross this boundary.
Authentication stays in the SDK's environment/netrc lookup, never in run config.
"""

import json
import math
import os
import re
from numbers import Real
from pathlib import Path

import wandb


CONFIG_FIELDS = (
    "seed", "rollout_seed", "num_rollout", "global_batch_size", "micro_batch_size",
    "lr", "min_lr", "lr_decay_iters", "weight_decay", "adam_beta1", "adam_beta2", "adam_eps", "clip_grad",
    "opsd_beta", "opsd_temperature", "opsd_token_clip", "lora_rank",
    "rollout_max_response_len", "rollout_temperature", "rollout_top_p", "rollout_top_k", "opsd_teacher_ema_decay",
    "opsd_cyclic_pi_updates", "opsd_cyclic_opd_updates", "opsd_cyclic_pi_token_clip",
    "opsd_alpha_max", "opsd_alpha_kl_budget", "opsd_alpha_window",
)
CONFIG_CHOICES = {
    "opsd_context": {"none", "answer", "worked", "unrelated", "empty"},
    "opsd_target": {"frozen", "current", "transported"},
    "opsd_reduction": {"sample_mean", "token_mean"},
    "opsd_task": {"math", "code"},
    "opsd_cyclic_teacher_policy": {"fixed_original", "cycle_refresh"},
    "opsd_cyclic_optimizer_policy": {"reset_each_phase", "carry"},
    "opsd_cyclic_lr_schedule": {"constant", "global_linear"},
    "opsd_cyclic_opd_context": {"none", "worked"},
    "opsd_cyclic_opd_divergence": {"forward", "reverse"},
    "opsd_thinking": {True, False},
    "opsd_alpha_schedule": {"kl_budget", "per_update"},
    "opsd_eval_schedule": {"phase", "cycle_ends"},
    "opsd_alpha_eos_anchor": {True, False},
}
METRIC_FIELDS = {
    "train/step", "train/opsd_loss", "train/opsd_valid_tokens", "train/grad_norm",
    "train/lr-pg_0", "train/lr-pg_1", "rollout/step", "rollout/response_lengths",
    "rollout/truncated", "rollout/raw_reward", "rollout/rewards", "rollout/entropy",
    "perf/actor_train_time", "perf/actor_train_tok_per_s", "perf/train_time",
    "perf/step_time", "perf/save_model_time", "perf/train_wait_time",
    "perf/update_weights_time", "perf/rollout_time", "perf/tokens_per_gpu_per_sec",
    "perf/effective_tokens_per_gpu_per_sec", "perf/longest_sample_tokens_per_sec",
    "train/ema_updates", "train/ema_local_student_distance", "train/ema_local_original_distance",
    "train/cyclic_cycle", "train/cyclic_pi_phase", "train/cyclic_optimizer_reset",
    "train/cyclic_teacher_source_update", "train/cyclic_teacher_refreshed", "train/cyclic_completed_updates",
    "train/cyclic_optimizer_updates", "train/cyclic_applied_lr", "train/cyclic_next_lr",
    "train/opsd_unclipped_loss", "train/opsd_token_clip", "train/cyclic_token_clip",
    "train/opsd_forward_kl", "train/opsd_reverse_kl",
    "train/alpha_epsilon", "train/alpha_mean", "train/alpha_p10", "train/alpha_p50", "train/alpha_p90",
    "train/alpha_below_max_share", "train/alpha_kl_target_reference", "train/alpha_kl_privileged_reference",
    "train/alpha_eos_target_prob", "train/alpha_eos_privileged_prob", "train/alpha_eos_target_prob_final",
    "train/alpha_eos_privileged_prob_final", "train/alpha_train_accuracy", "train/alpha_next_epsilon",
    "train/alpha_teacher_source_update", "train/alpha_window_end", "train/alpha_window_accuracy",
    "train/alpha_annealed", "train/alpha_refreshed", "train/alpha_value",
}
EVAL_FIELDS = (
    "avg_at_8", "completions", "cap_hit_fraction", "parse_failure_fraction",
    "grader_timeouts", "unexpected_thinking_delimiters",
)
EVAL_DATASETS = {"AIME 2024": "AIME_2024", "AIME 2025": "AIME_2025", "AMC23": "AMC23", "HumanEval+": "HumanEval_plus"}
VALIDATION_DATASETS = {"Math validation": "Math_validation"}


def run_name(
    *, target: str, context: str, seed: int, group: str, task: str = "math", ema_decay: float | None = None,
    cyclic_teacher_policy: str | None = None, cyclic_pi_updates: int | None = None,
    cyclic_opd_updates: int | None = None, planned_updates: int | None = None,
    cyclic_optimizer_policy: str = "reset_each_phase", cyclic_lr_schedule: str = "constant",
    pi_token_clip: float | None = None, cyclic_opd_context: str = "none",
    thinking: bool = False, rollout_max_response_len: int | None = None,
    alpha_schedule: str | None = None, alpha_kl_budget: float | None = None, alpha_eos_anchor: bool = False,
    alpha_values: list[float] | None = None, opd_divergence: str = "forward",
) -> str:
    """Describe the recipe without exposing arbitrary group names or local paths."""
    square = [1.0 if update % 11 < 9 else 0.0 for update in range(88)]
    mechanism = re.fullmatch(
        r"mechanism-tests-v1-qwen3-4b-(square|fixedteacher|pionly|square-revkl-opd)-u88-s(13[789])-r1", group)
    if group.startswith("mechanism-tests-"):
        # Each mechanism test changes one factor of the square dose arm: seed, fixed teacher, PI-only alpha or
        # reverse-KL OPD updates.
        arm, run_seed = mechanism.groups() if mechanism else (None, None)
        expected = {"square": (square, "cycle_refresh", {138, 139}), "fixedteacher": (square, "fixed_original", {137}),
                    "pionly": ([1.0] * 88, "cycle_refresh", {137}),
                    "square-revkl-opd": (square, "cycle_refresh", {137})}.get(arm)
        if (expected is None or alpha_schedule != "per_update"
                or opd_divergence != ("reverse" if arm == "square-revkl-opd" else "forward") or list(alpha_values or []) != expected[0]
                or cyclic_teacher_policy != expected[1] or seed not in expected[2] or int(run_seed) != seed
                or planned_updates != 88 or target != "frozen" or context != "worked" or task != "math"
                or (cyclic_pi_updates, cyclic_opd_updates) != (9, 2) or cyclic_optimizer_policy != "reset_each_phase"
                or cyclic_lr_schedule != "constant" or pi_token_clip is not None or thinking or ema_decay is not None):
            raise ValueError("Mechanism-test run name disagrees with its reviewed recipe")
        label = {"square": "square α (PI9/OPD2)", "fixedteacher": "square α, fixed original teacher",
                 "pionly": "PI-only α=1 on all updates, Σα=88",
                 "square-revkl-opd": "square α, reverse-KL OPD updates"}[arm]
        return (f"Qwen3-4B | math | mechanism test: {label} | refresh layout every 11 | Adam reset at 9/2 positions"
                f" | constant LR | seed {seed} | non-thinking | attempt 1")
    if opd_divergence != "forward":
        raise ValueError("Only the reverse-KL mechanism test may change the OPD divergence")
    dose = re.fullmatch(r"dose-schedule-v1-qwen3-4b-(square|constant|shuffled|block)-u88-s137-r1", group)
    if alpha_schedule == "per_update" or group.startswith("dose-schedule-"):
        arm = dose.group(1) if dose else None
        values = list(alpha_values or [])
        expected = {"square": values == square, "constant": values == [9 / 11] * 88,
                    "block": values == [1.0] * 72 + [0.0] * 16,
                    "shuffled": sorted(values) == sorted(square) and values not in (square, [1.0] * 72 + [0.0] * 16)}
        if (arm is None or alpha_schedule != "per_update" or not expected[arm] or abs(sum(values) - 72) > 1e-6
                or seed != 137 or planned_updates != 88 or target != "frozen" or context != "worked" or task != "math"
                or cyclic_teacher_policy != "cycle_refresh" or (cyclic_pi_updates, cyclic_opd_updates) != (9, 2)
                or cyclic_optimizer_policy != "reset_each_phase" or cyclic_lr_schedule != "constant"
                or pi_token_clip is not None or thinking or ema_decay is not None):
            raise ValueError("Dose-vs-schedule run name disagrees with its reviewed recipe")
        return (f"Qwen3-4B | math | dose-vs-schedule: {arm}, Σα=72 | refresh every 11 | Adam reset at 9/2 positions"
                " | constant LR | seed 137 | non-thinking | attempt 1")
    alpha = re.fullmatch(r"mathalpha-v1-(qwen3-8b|gemma3-4b-text)-klbudget(p95)?-eos-gated-u88-s137-r1", group)
    if alpha_schedule is not None or group.startswith("mathalpha-"):
        if (alpha is None or alpha_schedule != "kl_budget" or not alpha_eos_anchor or alpha_kl_budget is None
                or not alpha_kl_budget > 0 or seed != 137 or planned_updates != 88 or target != "frozen"
                or context != "worked" or task != "math" or ema_decay is not None or cyclic_teacher_policy is not None
                or pi_token_clip is not None or thinking):
            raise ValueError("Alpha run name disagrees with its reviewed recipe")
        label = {"qwen3-8b": "Qwen3-8B", "gemma3-4b-text": "Gemma3-4B-text"}[alpha.group(1)]
        # The default budget is the calibration median; the p95 variant names its tail budget.
        budget = f"ε0=p95 {alpha_kl_budget:.3g}" if alpha.group(2) else f"epsilon0 {alpha_kl_budget:.3g}"
        return (f"{label} | math | KL-budgeted alpha, eos-anchored, gated refresh | {budget}"
                " | 88 updates | constant LR | seed 137 | non-thinking | attempt 1")
    if group.startswith("mathphases-"):
        phase = re.fullmatch(
            r"mathphases(-ready)?-v1-(qwen3-4b|qwen3-8b|gemma3-4b-text)(-pass0p2c16k|-piclip1e7(?:-pionly|-think)?)?"
            r"-(refresh|fixed)-pi(3|5|7|9)-opd(8|6|4|2)-u(22|88)-reset-constant-s137-r1",
            group,
        )
        if phase is None:
            raise ValueError("Phase study requires a recognized neutral run identifier")
        readiness, model, variant, teacher, pi, opd, horizon = phase.groups()
        filtered, clipped = variant == "-pass0p2c16k", (variant or "").startswith("-piclip1e7")
        pi_only = variant == "-piclip1e7-pionly"
        # The thinking arm renders thinking prefixes, samples 8192-token rollouts and keeps the refresh teacher.
        think = variant == "-piclip1e7-think"
        allowed_thinking = (
            (thinking and rollout_max_response_len == 8192 and teacher == "refresh") if think else not thinking
        )
        # Only the clipped Qwen3-8B follow-ups vary the teacher (fixed original) or replace OPD slots by PI.
        expected_teacher = "fixed_original" if teacher == "fixed" else "cycle_refresh"
        allowed_variant = (cyclic_opd_context == ("worked" if pi_only else "none")
                           and (teacher == "refresh" or (clipped and not pi_only)))
        expected_horizon = 22 if readiness else 88
        allowed_ready = (model, int(pi), int(opd)) in {("qwen3-4b", 3, 8), ("qwen3-8b", 9, 2)}
        # Gemma joins the phase study as one PI9/OPD2 scientific arm only.
        allowed_gemma = model != "gemma3-4b-text" or (not readiness and (int(pi), int(opd)) == (9, 2))
        # The difficulty-filtered set (original Gemma pass rate > 0.2 at a 16k cap) exists for Gemma only.
        allowed_gemma = allowed_gemma and (not filtered or model == "gemma3-4b-text")
        # The PI-only point-wise clip arm is the Qwen3-8B PI9/OPD2 scientific run at clip 1e-7.
        allowed_clip = (pi_token_clip == 1e-7 and model == "qwen3-8b" and not readiness and allowed_variant
                        and (int(pi), int(opd)) == (9, 2)) if clipped else pi_token_clip is None and allowed_variant
        counts = (cyclic_pi_updates, cyclic_opd_updates, planned_updates, seed)
        if (any(type(value) is not int for value in counts)
                or counts != (int(pi), int(opd), expected_horizon, 137) or int(pi) + int(opd) != 11
                or int(horizon) != expected_horizon or (readiness and not allowed_ready)
                or not allowed_gemma or not allowed_clip or not allowed_thinking
                or target != "frozen" or context != "worked" or task != "math" or ema_decay is not None
                or cyclic_teacher_policy != expected_teacher or cyclic_optimizer_policy != "reset_each_phase"
                or cyclic_lr_schedule != "constant"):
            raise ValueError("Phase run name disagrees with its finite reviewed recipe")
        label = {"qwen3-4b": "Qwen3-4B", "qwen3-8b": "Qwen3-8B", "gemma3-4b-text": "Gemma3-4B-text"}[model]
        data = " | difficulty-filtered p>0.2" if filtered else ""
        clip = " | PI-only pointwise clip 1e-7" if clipped else ""
        teacher_label = "fixed original teacher" if teacher == "fixed" else "cycle-refreshed teacher"
        mode = "thinking-mode, rollout 8k, eval 30k" if think else "non-thinking"
        schedule = f"PI{pi} → PI{opd} (OPD slots replaced by clipped PI)" if pi_only else f"PI{pi} → OPD{opd}"
        return (f"{label} | math{data} | {teacher_label} | {schedule} × {expected_horizon // 11}"
                f" | fresh Adam per phase | constant LR{clip} | seed 137 | {mode} | attempt 1"
                + (" | phase readiness" if readiness else " | phase study"))
    cyclic = re.fullmatch(
        r"mathcycles-qwen3-(4b|8b)-(fixed|refresh)(?:-(reset|carry)-(constant|linear)(-ready)?)?-s([0-9]+)-r([0-9]+)", group
    )
    if cyclic_teacher_policy is not None or group.startswith("mathcycles-"):
        if cyclic is None:
            raise ValueError("Cyclic study requires a recognized neutral run identifier")
        size, policy, optimizer, schedule, readiness, run_seed, attempt = cyclic.groups()
        expected_optimizer = {None: "reset_each_phase", "reset": "reset_each_phase", "carry": "carry"}[optimizer]
        expected_schedule = {None: "constant", "constant": "constant", "linear": "global_linear"}[schedule]
        expected_policy = {"fixed": "fixed_original", "refresh": "cycle_refresh"}[policy]
        if (int(run_seed) != seed or target != "frozen" or context != "worked" or task != "math"
                or ema_decay is not None or cyclic_teacher_policy != expected_policy
                or cyclic_optimizer_policy != expected_optimizer or cyclic_lr_schedule != expected_schedule):
            raise ValueError("Cyclic run name disagrees with the recipe or teacher policy")
        counts = (cyclic_pi_updates, cyclic_opd_updates, planned_updates)
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in counts):
            raise ValueError("Cyclic run name requires positive integer phase and total updates")
        cycle_updates = cyclic_pi_updates + cyclic_opd_updates
        if planned_updates % cycle_updates:
            raise ValueError("Cyclic run name requires complete PI/OPD cycles")
        teacher = "fixed original teacher" if policy == "fixed" else "cycle-refreshed teacher"
        optimizer_label = "fresh Adam per phase" if expected_optimizer == "reset_each_phase" else "carried Adam"
        schedule_label = "constant LR" if expected_schedule == "constant" else "global linear LR 5e-6 → 5e-7"
        return (f"Qwen3-{size.upper()} | math | {teacher} | PI{cyclic_pi_updates} → OPD{cyclic_opd_updates}"
                f" × {planned_updates // cycle_updates} | {optimizer_label} | {schedule_label} | seed {seed}"
                f" | non-thinking | attempt {int(attempt)}" + (" | readiness" if readiness else ""))
    cell = re.fullmatch(r"generality-qwen3-(1p7b|8b)-(math|code)-(frozen|ema)-(warmup|pi|opd)-s([0-9]+)-r([0-9]+)", group)
    if cell:
        size, task_name, policy, phase, run_seed, attempt = cell.groups()
        expected_ema = policy == "ema" and phase != "opd"
        if int(run_seed) != seed or target != "frozen" or task_name != task:
            raise ValueError("Generality run name disagrees with the recipe")
        if context != ("none" if phase == "opd" else "worked") or expected_ema != (ema_decay is not None):
            raise ValueError("Generality run name disagrees with the teacher policy")
        model = {"1p7b": "Qwen3-1.7B", "8b": "Qwen3-8B"}[size]
        warmup = "EMA PI7" if policy == "ema" else "frozen PI7"
        label = warmup if phase == "warmup" else warmup + (" → original OPD4" if phase == "opd" else " → continued PI4")
        return f"{model} | {task} | {label} | seed {seed} | non-thinking | attempt {int(attempt)}"
    replicate = re.fullmatch(r"replication-s([0-9]+)-(warmup|opd|pi)", group)
    if replicate:
        if int(replicate[1]) != seed or target != "frozen":
            raise ValueError("Replication name disagrees with the seed or teacher")
        phase = replicate[2]
        expected_context = "none" if phase == "opd" else "worked"
        if context != expected_context:
            raise ValueError("Replication name disagrees with the PI context")
        label = {"warmup": "PI warm-up 7", "opd": "PI7 → original-teacher OPD4", "pi": "PI7 → continued PI4"}[phase]
        return f"Qwen3-4B | {label} | replicate {seed} | non-thinking"
    teacher = "EMA teacher" if ema_decay is not None else "current teacher" if target == "current" else "frozen teacher"
    information = {
        "none": "no PI", "answer": "answer PI", "worked": "worked-solution PI",
        "unrelated": "unrelated PI", "empty": "empty PI wrapper",
    }[context]
    target_label = {"frozen": "direct target", "current": "direct target", "transported": "transported target"}[target]
    parts = [teacher, information, target_label]
    # Only the known neutral study identifier contributes block/attempt metadata.
    branch = re.fullmatch(r"B(?:01|10|11|S)(?:-r(?P<attempt>[0-9]+))?-block-(?P<block>[0-9]+)", group)
    if branch:
        parts.append(f"block {int(branch['block']):02d}")
    elif re.fullmatch(r"B-warmup-u[0-9]+", group):
        parts.append("warm-up")
    parts.append(f"seed {seed}")
    if branch and branch["attempt"] is not None:
        parts.append(f"attempt {int(branch['attempt']):02d}")
    return " | ".join(parts)


def settings(*, primary: bool, mode: str = "shared") -> wandb.Settings:
    # Explicit values override SDK/environment defaults that could reveal the host.
    return wandb.Settings(
        mode=mode, init_timeout=300, console="off", capture_loggers={}, silent=True,
        disable_code=True, disable_git=True, disable_job_creation=True,
        x_disable_meta=True, x_disable_stats=True, x_disable_machine_info=True, x_save_requirements=False,
        host="worker", program="opsd", program_abspath="opsd", program_relpath="opsd",
        x_label="primary" if primary else "metrics", x_primary=primary,
        x_update_finish_state=primary,
    )


def _number(value) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError("OPSD tracking only accepts numeric scalar metrics")
    if not math.isfinite(value):
        raise ValueError("OPSD tracking received a non-finite metric")
    return float(value)


def config(args) -> dict:
    output = {key: _number(getattr(args, key)) for key in CONFIG_FIELDS if getattr(args, key, None) is not None}
    for key, choices in CONFIG_CHOICES.items():
        value = getattr(args, key, None)
        if value is not None:
            if value not in choices:
                raise ValueError(f"Unsupported OPSD tracking field: {key}")
            output[key] = value
    return output


def metrics(values: dict) -> dict:
    return {key: _number(value) for key, value in values.items() if key in METRIC_FIELDS}


def save_run_link(directory: Path, run) -> None:
    """The local run directory is private; never upload this operational record."""
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "wandb-link.tmp"
    temporary.write_text(json.dumps({"run_id": run.id, "url": run.url}))
    temporary.replace(directory / "wandb-link.json")


def evaluation_metrics(record: dict, *, completed_updates: int, suite: str = "benchmark") -> dict:
    if suite not in {"benchmark", "validation"}:
        raise ValueError("Unexpected OPSD evaluation suite")
    prefix = "eval" if suite == "benchmark" else "validation"
    datasets = EVAL_DATASETS if suite == "benchmark" else VALIDATION_DATASETS
    output = {f"{prefix}/step": completed_updates}
    for key in ("completions", "responses_per_second", "output_tokens_per_second", "mean_response_tokens"):
        output[f"{prefix}/{key}"] = _number(record[key])
    for dataset, values in record["metrics"].items():
        if dataset not in datasets:
            raise ValueError("Unexpected dataset in OPSD evaluation tracking")
        for key in EVAL_FIELDS:
            output[f"{prefix}/{datasets[dataset]}/{key}"] = _number(values[key])
        for key in ("pass_at_8", "test_failure_fraction"):
            if key in values:
                output[f"{prefix}/{datasets[dataset]}/{key}"] = _number(values[key])
    return output


def log_evaluation(identity: dict, record: dict, *, completed_updates: int, suite: str = "benchmark") -> None:
    payload = evaluation_metrics(record, completed_updates=completed_updates, suite=suite)
    # The queue can inherit the trainer's SDK service through their common parent.
    # A shared hosted run still needs a separate local service in each process.
    os.environ.pop("WANDB_SERVICE", None)
    # A secondary writer must not finish the still-running trainer's shared run.
    with wandb.init(
        entity=identity["entity"], project=identity["project"], id=identity["run_id"],
        resume="allow", settings=settings(primary=False), config={},
    ) as run:
        run.log(payload)
