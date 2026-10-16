"""KL-budgeted alpha targets, stop-token anchoring, and outcome-gated annealing/refresh on CPU."""

import json
import shlex
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.training_utils.loss.hub.opsd_alpha import (
    anchor_stop_tokens, interpolate, kl_divergence, solve_alpha,
)
from miles.utils.opsd_alpha import advance, grade_math_response, initial_state


def _pair(rows=64, vocab=40, seed=0, scale=3.0):
    generator = torch.Generator().manual_seed(seed)
    log_zero = torch.randn(rows, vocab, generator=generator, dtype=torch.float64).mul(scale).log_softmax(-1)
    log_plus = torch.randn(rows, vocab, generator=generator, dtype=torch.float64).mul(scale).log_softmax(-1)
    return log_plus, log_zero


def test_kl_to_the_anchor_is_nondecreasing_along_the_interpolation_path():
    log_plus, log_zero = _pair()
    grid = torch.linspace(0, 1.5, 61, dtype=torch.float64)
    kls = torch.stack([kl_divergence(interpolate(log_zero, log_plus - log_zero, torch.full((64,), a.item(),
                       dtype=torch.float64)), log_zero) for a in grid])
    assert torch.all(kls[1:] >= kls[:-1] - 1e-12)
    assert torch.allclose(kls[0], torch.zeros(64, dtype=torch.float64))


@pytest.mark.parametrize("epsilon", [1e-3, 5e-2, 0.3])
def test_solver_returns_the_largest_feasible_alpha(epsilon):
    log_plus, log_zero = _pair(seed=1)
    alpha, log_target, kl = solve_alpha(log_plus, log_zero, epsilon=epsilon, alpha_max=1.0, iterations=30)
    delta = log_plus - log_zero
    assert torch.all(kl <= epsilon + 1e-9)
    assert torch.allclose(log_target.exp().sum(-1), torch.ones(64, dtype=torch.float64))
    full = kl_divergence(log_plus, log_zero) <= epsilon
    assert torch.equal(alpha == 1.0, full)
    larger = (alpha + 1e-6).clamp(max=1.0)
    above = kl_divergence(interpolate(log_zero, delta, larger), log_zero)
    assert torch.all((above > epsilon) | full)


def test_ten_bisection_steps_are_within_alpha_max_over_1024_of_the_exact_solution():
    log_plus, log_zero = _pair(seed=2)
    coarse, _, _ = solve_alpha(log_plus, log_zero, epsilon=0.05, alpha_max=1.0, iterations=10)
    exact, _, _ = solve_alpha(log_plus, log_zero, epsilon=0.05, alpha_max=1.0, iterations=40)
    assert torch.all((exact - coarse).abs() <= 1 / 1024 + 1e-12) and torch.all(coarse <= exact + 1e-12)


def test_stop_tokens_take_the_anchor_probability_and_the_rest_keeps_its_proportions():
    log_plus, log_zero = _pair(seed=3)
    _, log_target, _ = solve_alpha(log_plus, log_zero, epsilon=0.1, alpha_max=1.0)
    stops = torch.tensor([2, 7])
    anchored, before = anchor_stop_tokens(log_target, log_zero, stops)
    assert torch.allclose(anchored.exp().sum(-1), torch.ones(64, dtype=torch.float64))
    assert torch.allclose(anchored[:, stops], log_zero[:, stops])
    assert torch.allclose(before, log_target[:, stops].exp().sum(-1))
    rest = torch.ones(40, dtype=torch.bool)
    rest[stops] = False
    ratio = (anchored[:, rest] - log_target[:, rest]).exp()
    assert torch.allclose(ratio, ratio[:, :1].expand_as(ratio))
    unchanged, _ = anchor_stop_tokens(log_target, log_zero, torch.tensor([], dtype=torch.long))
    assert torch.allclose(unchanged, log_target)


def test_annealing_halves_on_non_improvement_with_a_floor_and_refresh_needs_a_new_best():
    state = initial_state(epsilon0=0.08, window=2)
    decisions = []
    for accuracy in (0.5, 0.5, 0.75, 0.75, 0.5, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 1.0, 1.0):
        state, decision = advance(state, train_accuracy=accuracy)
        if decision is not None:
            decisions.append((decision.window_accuracy, decision.annealed, decision.refreshed, state.epsilon,
                              state.teacher_source_update))
    assert decisions == [
        (0.5, False, False, 0.08, 0),     # first window: records the refresh reference only
        (0.75, False, True, 0.08, 4),     # improved: keep epsilon, refresh above the reference
        (0.5, True, False, 0.04, 4),      # worse: anneal, no refresh
        (0.25, True, False, 0.02, 4),
        (0.25, True, False, 0.01, 4),     # equal counts as not improved
        (0.25, True, False, 0.005, 4),    # floor epsilon0 / 16
        (1.0, False, True, 0.005, 14),
    ]


def test_grader_matches_the_evaluator_rule():
    assert grade_math_response("so \\boxed{\\frac{1}{2}}", "0.5")
    assert grade_math_response("x \\boxed{3} then \\boxed{4}", "\\boxed{4}")
    assert not grade_math_response("no box 4", "4")


def _alpha_actor(monkeypatch, *, epsilon=0.05, anchor=True):
    from miles.backends.training_utils import parallel

    monkeypatch.setattr(parallel, "_parallel_state", Namespace(tp=Namespace(rank=0, size=1, group=None)))
    copies = []
    return SimpleNamespace(
        args=Namespace(opsd_alpha_schedule="kl_budget", opsd_alpha_max=1.0, opsd_alpha_eos_anchor=anchor),
        opsd_alpha_state=initial_state(epsilon0=epsilon, window=2), opsd_alpha_stop_ids=(1, 39),
        opsd_alpha_step_stats=None,
        weights_backuper=SimpleNamespace(copy=lambda **kw: copies.append(kw)), copies=copies,
    )


def test_actor_targets_are_anchored_budgeted_distributions_with_step_statistics(monkeypatch):
    from miles.backends.megatron_utils.opsd_alpha import alpha_targets
    from miles.backends.training_utils.loss.hub.opsd import OPSDTarget

    actor = _alpha_actor(monkeypatch)
    log_plus, log_zero = (x.float() for x in _pair(rows=300, seed=4))
    privileged = [OPSDTarget(5, 0, tuple(range(300)), 1.0, 40, 0, log_plus)]
    reference = [OPSDTarget(5, 0, tuple(range(300)), 1.0, 40, 0, log_zero)]
    (target,) = alpha_targets(actor, privileged, reference, device="cpu", rollout_id=0)
    assert torch.allclose(target.log_probs.exp().sum(-1), torch.ones(300), atol=1e-5)
    assert torch.allclose(target.log_probs[:, [1, 39]], log_zero[:, [1, 39]])
    stats = actor.opsd_alpha_step_stats
    assert stats["train/alpha_epsilon"] == 0.05 and 0 <= stats["train/alpha_p10"] <= stats["train/alpha_p90"] <= 1
    assert stats["train/alpha_kl_target_reference"] <= 0.05 + 1e-5
    assert stats["train/alpha_eos_target_prob"] == pytest.approx(log_zero[:, [1, 39]].exp().sum(-1).mean().item(), rel=1e-4)
    with pytest.raises(ValueError, match="aligned"):
        alpha_targets(actor, privileged, [OPSDTarget(6, 0, tuple(range(300)), 1.0, 40, 0, log_zero)], device="cpu",
                      rollout_id=0)


def test_actor_step_refreshes_the_teacher_only_on_a_gated_window(monkeypatch):
    from miles.backends.megatron_utils.opsd_alpha import complete_alpha_step

    actor = _alpha_actor(monkeypatch)
    rewards = [[0, 1, 0, 1], [0, 1, 0, 1], [1, 1, 1, 1], [1, 1, 1, 0]]
    metrics = [complete_alpha_step(actor, rollout_id=i, rollout_data={"raw_reward": r}) for i, r in enumerate(rewards)]
    assert [m["train/alpha_train_accuracy"] for m in metrics] == [0.5, 0.5, 1.0, 0.75]
    assert [m.get("train/alpha_refreshed") for m in metrics] == [None, 0, None, 1]
    assert actor.copies == [{"src_tag": "actor", "dst_tag": "teacher"}]
    with pytest.raises(ValueError, match="binary"):
        complete_alpha_step(actor, rollout_id=4, rollout_data={"raw_reward": [0.5]})


def test_alpha_arguments_reject_phases_clipping_and_missing_budgets(tmp_path):
    from tests.fast.opsd.test_opsd_arguments import _cyclic_args
    from miles.utils.opsd_arguments import validate_opsd_args

    def alpha_args(**changes):
        args = _cyclic_args(tmp_path)
        args.__dict__.update({"opsd_cyclic_teacher_policy": None, "opsd_alpha_schedule": "kl_budget",
                              "opsd_alpha_kl_budget": 0.02, "opsd_alpha_eos_anchor": True} | changes)
        return args

    validate_opsd_args(alpha_args())
    for changes in ({"opsd_alpha_kl_budget": None}, {"opsd_alpha_kl_budget": 0.0}, {"opsd_token_clip": 0.05},
                    {"opsd_cyclic_teacher_policy": "cycle_refresh"}, {"opsd_context": "answer"}, {"opsd_alpha_window": 0}):
        with pytest.raises(ValueError):
            validate_opsd_args(alpha_args(**changes))


def test_launcher_adds_alpha_flags_and_phase_evaluation_positions_only_for_alpha_runs(monkeypatch):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs, execute

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("RAY_ADDRESS", "http://127.0.0.1:8265")
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    calls = []
    monkeypatch.setattr(ScriptArgs, "create_backend", lambda _: SimpleNamespace(execute_train=lambda **kw: calls.append(kw)))
    base = dict(model_name="Qwen3-8B", run_id="cell", num_rollout=88, evaluation_queue="/queue")
    execute(ScriptArgs(**base | {"num_rollout": 64}))
    execute(ScriptArgs(**base, alpha_schedule="kl_budget", alpha_kl_budget=0.02, cyclic_pi_updates=9, cyclic_opd_updates=2))
    plain, alpha = (shlex.split(call["train_args"]) for call in calls)
    assert not any(token.startswith("--opsd-alpha") for token in plain) and "--opsd-cyclic-teacher-policy" not in alpha
    valued = ("--opsd-alpha-schedule", "--opsd-alpha-max", "--opsd-alpha-kl-budget", "--opsd-alpha-window",
              "--opsd-cyclic-pi-updates", "--opsd-cyclic-opd-updates", "--opsd-aggregate-staging-gib")
    assert {flag: alpha[alpha.index(flag) + 1] for flag in valued} == {
        "--opsd-alpha-schedule": "kl_budget", "--opsd-alpha-max": "1.0", "--opsd-alpha-kl-budget": "0.02",
        "--opsd-alpha-window": "11", "--opsd-cyclic-pi-updates": "9", "--opsd-cyclic-opd-updates": "2",
        "--opsd-aggregate-staging-gib": "24"}
    assert "--opsd-alpha-eos-anchor" in alpha
    for changes in ({"alpha_kl_budget": None}, {"context": "answer"}, {"cyclic_teacher_policy": "cycle_refresh"}):
        with pytest.raises(ValueError):
            ScriptArgs(**base, **({"alpha_schedule": "kl_budget", "alpha_kl_budget": 0.02} | changes))


def test_alpha_runs_evaluate_at_the_phase_study_positions(tmp_path):
    from miles.utils.opsd_study import enqueue_evaluation

    queue = tmp_path / "queue"
    queue.mkdir()
    (queue / "heartbeat.json").write_text("{}")
    args = Namespace(opsd_eval_queue=queue, num_rollout=88, save=None, opsd_alpha_schedule="kl_budget",
                     opsd_cyclic_pi_updates=9, opsd_cyclic_opd_updates=2)
    for rollout_id in (9, 7):  # update 10 has no evaluation; update 8 neither
        enqueue_evaluation(args, rollout_id, None, tmp_path / "missing")
    checkpoint = tmp_path / "run" / "eval-snapshots" / "step_8"
    checkpoint.mkdir(parents=True)
    for name, content in ((".complete", ""), ("config.json", "{}")):
        (checkpoint / name).write_text(content)
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    enqueue_evaluation(args, 8, None, checkpoint)
    (job,) = [json.loads(p.read_text()) for p in (queue / "pending").glob("*.json")]
    assert job["completed_updates"] == 9 and job["evaluation_suites"] == ["validation", "benchmark"]


def test_alpha_run_name_requires_the_reviewed_recipe():
    from miles.utils.tracking_utils.opsd_wandb import run_name

    args = dict(target="frozen", context="worked", seed=137, task="math", planned_updates=88,
                group="mathalpha-v1-qwen3-8b-klbudget-eos-gated-u88-s137-r1",
                alpha_schedule="kl_budget", alpha_kl_budget=0.0123, alpha_eos_anchor=True)
    assert run_name(**args) == ("Qwen3-8B | math | KL-budgeted alpha, eos-anchored, gated refresh | epsilon0 0.0123"
                                " | 88 updates | constant LR | seed 137 | non-thinking | attempt 1")
    for changes in ({"alpha_eos_anchor": False}, {"alpha_schedule": None}, {"seed": 138},
                    {"cyclic_teacher_policy": "cycle_refresh"}, {"group": "mathalpha-v1-qwen3-4b-klbudget-eos-gated-u88-s137-r1"}):
        with pytest.raises(ValueError):
            run_name(**(args | changes))


def test_tail_budget_alpha_run_is_named_by_its_quantile():
    from miles.utils.tracking_utils.opsd_wandb import run_name

    args = dict(target="frozen", context="worked", seed=137, task="math", planned_updates=88,
                group="mathalpha-v1-qwen3-8b-klbudgetp95-eos-gated-u88-s137-r1",
                alpha_schedule="kl_budget", alpha_kl_budget=0.16854551434516907, alpha_eos_anchor=True)
    assert "KL-budgeted alpha, eos-anchored, gated refresh | ε0=p95 0.169 | 88 updates" in run_name(**args)
