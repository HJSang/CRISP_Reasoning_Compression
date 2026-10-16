"""Update-indexed PI/OPD phases; model and optimizer state remain owned by the actor."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CyclicStep:
    cycle: int
    context: str
    phase_start: bool
    optimizer_reset: bool
    cycle_end: bool
    teacher_source_update: int

    def metrics(self) -> dict[str, int]:
        return {
            "train/cyclic_cycle": self.cycle,
            "train/cyclic_pi_phase": int(self.context == "worked"),
            "train/cyclic_optimizer_reset": int(self.optimizer_reset),
            "train/cyclic_teacher_source_update": self.teacher_source_update,
        }


def cyclic_step(args, rollout_id: int) -> CyclicStep:
    """Zero-based rollout IDs identify the student before its next optimizer update."""
    if not isinstance(rollout_id, int) or not 0 <= rollout_id < args.num_rollout:
        raise ValueError("Cyclic OPSD requires an in-range rollout ID")
    pi, opd = args.opsd_cyclic_pi_updates, args.opsd_cyclic_opd_updates
    cycle, offset = divmod(rollout_id, pi + opd)
    # "worked" OPD slots continue the PI phase: one context, so the only phase start is the cycle start.
    opd_context = getattr(args, "opsd_cyclic_opd_context", "none")
    phase_start = offset == 0 or (offset == pi and opd_context == "none")
    return CyclicStep(
        cycle=cycle + 1,
        context="worked" if offset < pi else opd_context,
        phase_start=phase_start,
        optimizer_reset=phase_start and args.opsd_cyclic_optimizer_policy == "reset_each_phase",
        cycle_end=offset == pi + opd - 1,
        teacher_source_update=cycle * (pi + opd) if args.opsd_cyclic_teacher_policy == "cycle_refresh" else 0,
    )


def rollout_context(args, step: CyclicStep) -> str:
    """Teacher prefix context for this update's rollouts.

    Per-update alpha targets need the worked-PI teacher distribution on every update, so the phase
    layout then only places the optimizer resets and teacher refreshes, not the rollout context.
    """
    return "worked" if getattr(args, "opsd_alpha_schedule", None) == "per_update" else step.context


def cyclic_token_clip(args, rollout_id: int) -> float | None:
    """Point-wise vocabulary clip for this update: the PI-only clip on worked-PI steps, else None."""
    clip = getattr(args, "opsd_cyclic_pi_token_clip", None)
    if clip is None:
        return None
    return clip if cyclic_step(args, rollout_id).context == "worked" else None


def cyclic_divergence_beta(args, rollout_id: int) -> float:
    """OPSD beta for this update: reverse KL (beta 1) on OPD updates (per-update alpha 0) when requested."""
    if getattr(args, "opsd_cyclic_opd_divergence", "forward") == "forward":
        return args.opsd_beta
    return 1.0 if args.opsd_alpha_values[rollout_id] == 0 else args.opsd_beta


def cyclic_optimizer_updates(args, completed_updates: int) -> int:
    """Successful updates since the last reset; carry includes every completed phase."""
    if completed_updates == 0 or args.opsd_cyclic_optimizer_policy == "carry":
        return completed_updates
    offset = (completed_updates - 1) % (args.opsd_cyclic_pi_updates + args.opsd_cyclic_opd_updates)
    if offset < args.opsd_cyclic_pi_updates or getattr(args, "opsd_cyclic_opd_context", "none") == "worked":
        return offset + 1
    return offset - args.opsd_cyclic_pi_updates + 1


def cyclic_learning_rate(args, completed_updates: int) -> float:
    """LR for the next update; the last planned update uses the linear decay floor."""
    if args.opsd_cyclic_lr_schedule == "constant":
        return args.lr
    fraction = min(completed_updates / (args.num_rollout - 1), 1.0)
    return args.min_lr + (args.lr - args.min_lr) * (1.0 - fraction)


def cycle_end_evaluation_suites(completed_updates: int, *, planned_updates: int, cycle: int) -> tuple[str, ...]:
    """Reduced schedule: validation at step 0 and every cycle end; benchmarks at 0, the midpoint and the end."""
    if not 0 <= completed_updates <= planned_updates:
        raise ValueError("Cyclic evaluation update lies outside the planned run")
    suites = ["validation"] if completed_updates % cycle == 0 else []
    if completed_updates in {0, planned_updates // 2, planned_updates}:
        suites.append("benchmark")
    return tuple(suites)


def scheduled_evaluation_suites(args, completed_updates: int) -> tuple[str, ...]:
    """Evaluation suites for a phase-scheduled run (cyclic or alpha), from the run's evaluation schedule."""
    pi, opd = args.opsd_cyclic_pi_updates, args.opsd_cyclic_opd_updates
    if getattr(args, "opsd_eval_schedule", "phase") == "cycle_ends":
        return cycle_end_evaluation_suites(completed_updates, planned_updates=args.num_rollout, cycle=pi + opd)
    return cyclic_evaluation_suites(completed_updates, planned_updates=args.num_rollout, pi_updates=pi, opd_updates=opd)


def cyclic_evaluation_suites(
    completed_updates: int, *, planned_updates: int, pi_updates: int = 7, opd_updates: int = 4
) -> tuple[str, ...]:
    """Validation follows phase endpoints; benchmark cadence uses the planned horizon."""
    if not 0 <= completed_updates <= planned_updates:
        raise ValueError("Cyclic evaluation update lies outside the planned run")
    suites = []
    if completed_updates % (pi_updates + opd_updates) in (0, pi_updates):
        suites.append("validation")
    benchmark_steps = {0, *((k * planned_updates + 9) // 10 for k in range(1, 11))}
    if completed_updates in benchmark_steps:
        suites.append("benchmark")
    return tuple(suites)
