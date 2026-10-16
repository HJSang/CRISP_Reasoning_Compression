"""Outcome-gated annealing and anchor refresh for the KL-budgeted alpha schedule (pure, CPU-testable).

Every ``window`` completed updates the window's mean train accuracy is compared with the previous
window: without improvement the KL budget halves (floor epsilon0 / 16). The teacher is refreshed to the
current student only when the window's accuracy exceeds the accuracy recorded at the last refresh,
which starts as the first window's accuracy.
"""

from dataclasses import dataclass, replace

from miles.rollout.rm_hub.math_utils import extract_boxed_answer, grade_answer_mathd, grade_answer_sympy

EPSILON_FLOOR_DIVISOR = 16


@dataclass(frozen=True)
class AlphaScheduleState:
    epsilon0: float
    epsilon: float
    window: int
    completed_updates: int = 0
    window_accuracies: tuple[float, ...] = ()
    previous_window_accuracy: float | None = None
    refresh_accuracy: float | None = None
    teacher_source_update: int = 0


@dataclass(frozen=True)
class WindowDecision:
    window_accuracy: float
    annealed: bool
    refreshed: bool


def initial_state(*, epsilon0: float, window: int) -> AlphaScheduleState:
    if not epsilon0 > 0 or window < 1:
        raise ValueError("The alpha schedule needs a positive KL budget and window")
    return AlphaScheduleState(epsilon0=epsilon0, epsilon=epsilon0, window=window)


def advance(state: AlphaScheduleState, *, train_accuracy: float) -> tuple[AlphaScheduleState, WindowDecision | None]:
    """Record one completed update; at a window boundary decide annealing and refresh."""
    completed = state.completed_updates + 1
    accuracies = (*state.window_accuracies, train_accuracy)
    if completed % state.window:
        return replace(state, completed_updates=completed, window_accuracies=accuracies), None
    accuracy = sum(accuracies) / len(accuracies)
    annealed = state.previous_window_accuracy is not None and accuracy <= state.previous_window_accuracy
    refreshed = state.refresh_accuracy is not None and accuracy > state.refresh_accuracy
    epsilon = max(state.epsilon / 2, state.epsilon0 / EPSILON_FLOOR_DIVISOR) if annealed else state.epsilon
    refresh_accuracy = accuracy if state.refresh_accuracy is None or refreshed else state.refresh_accuracy
    new_state = replace(
        state, completed_updates=completed, window_accuracies=(), previous_window_accuracy=accuracy,
        refresh_accuracy=refresh_accuracy, epsilon=epsilon,
        teacher_source_update=completed if refreshed else state.teacher_source_update,
    )
    return new_state, WindowDecision(window_accuracy=accuracy, annealed=annealed, refreshed=refreshed)


def grade_math_response(text: str, gold: str) -> bool:
    """The study evaluator's non-AIME rule: the last boxed answer, mathd or sympy equivalence."""
    answer = extract_boxed_answer(text)
    if "\\boxed" in gold:
        gold = extract_boxed_answer(gold)
    if answer is None or gold is None:
        return False
    return bool(grade_answer_mathd(answer, gold) or grade_answer_sympy(answer, gold))
