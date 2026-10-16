"""Reverse-KL OPD updates (--opsd-cyclic-opd-divergence reverse) on the per-update alpha layout, on CPU."""

import dataclasses
from argparse import Namespace

import pytest
import torch

from miles.backends.training_utils.loss.hub.opsd import opsd_loss_function, reference_loss
from miles.backends.training_utils.loss.hub.opsd_math import OPSDLossConfig, opsd_per_token_loss
from miles.utils.opsd_cyclic import cyclic_divergence_beta
from tests.fast.opsd.test_opsd_contract import _loss_fixture

SQUARE = [1.0 if update % 11 < 9 else 0.0 for update in range(88)]


def _args(divergence=None):
    args = Namespace(opsd_beta=0, opsd_temperature=1, opsd_token_clip=0, vocab_size=5, opsd_reduction="sample_mean",
                     opsd_cyclic_teacher_policy="cycle_refresh", num_rollout=88, opsd_cyclic_pi_updates=9,
                     opsd_cyclic_opd_updates=2, opsd_cyclic_optimizer_policy="reset_each_phase",
                     opsd_alpha_schedule="per_update", opsd_alpha_values=SQUARE)
    if divergence is not None:
        args.opsd_cyclic_opd_divergence = divergence
    return args


def _fixture(monkeypatch, rollout_id):
    from miles.backends.training_utils import parallel

    monkeypatch.setattr(parallel, "_parallel_state", Namespace(tp=Namespace(rank=0, size=1, group=None)))
    logits, batch, _ = _loss_fixture()
    targets = [dataclasses.replace(target, rollout_id=rollout_id) for target in batch["opsd_targets"]]
    return logits, batch | {"opsd_targets": targets, "opsd_rollout_ids": [rollout_id] * len(targets)}


def _direct(logits, batch, *, reverse):
    """Sample-mean full-vocabulary KL computed directly from the fixture's response rows (positions 1, 2 | 7)."""
    student = logits[0, [1, 2, 7], :5].log_softmax(-1)
    teacher = torch.cat([target.log_probs for target in batch["opsd_targets"]])
    if reverse:
        per_token = (student.exp() * (student - teacher)).sum(-1)
    else:
        per_token = (teacher.exp() * (teacher - student)).sum(-1)
    return (per_token[:2].mean() + per_token[2:].mean()) / 2


def test_reverse_kl_matches_a_direct_computation_in_value_and_gradient():
    torch.manual_seed(0)
    logits = torch.randn(6, 11, dtype=torch.float64, requires_grad=True)
    teacher = torch.randn(6, 11, dtype=torch.float64).log_softmax(-1)
    got = opsd_per_token_loss(logits, teacher, vocab_size=11, config=OPSDLossConfig(beta=1.0, temperature=1, token_clip=None))
    student = logits.log_softmax(-1)
    expected = (student.exp() * (student - teacher)).sum(-1)
    torch.testing.assert_close(got, expected)
    weights = torch.rand(6, dtype=torch.float64)
    torch.testing.assert_close(torch.autograd.grad((got * weights).sum(), logits)[0],
                               torch.autograd.grad((expected * weights).sum(), logits)[0])
    forward = opsd_per_token_loss(logits, teacher, vocab_size=11, config=OPSDLossConfig(beta=0, temperature=1, token_clip=None))
    assert not torch.allclose(got, forward)


@pytest.mark.parametrize("rollout_id", [0, 9, 10, 11])
def test_default_forward_path_is_unchanged_and_logs_no_extra_metrics(monkeypatch, rollout_id):
    logits, batch = _fixture(monkeypatch, rollout_id)
    baseline, _, baseline_log = opsd_loss_function(_args(), batch, logits)
    forward, _, forward_log = opsd_loss_function(_args("forward"), batch, logits)
    assert torch.equal(baseline, forward) and torch.equal(baseline_log["values"], forward_log["values"])
    assert forward_log["keys"] == ["opsd_loss", "opsd_valid_tokens"]
    torch.testing.assert_close(forward, _direct(logits, batch, reverse=False))


@pytest.mark.parametrize("rollout_id", [0, 8, 9, 10, 11, 20, 21, 87])
def test_reverse_applies_exactly_on_alpha_zero_updates_and_logs_both_directions(monkeypatch, rollout_id):
    logits, batch = _fixture(monkeypatch, rollout_id)
    opd = SQUARE[rollout_id] == 0
    assert cyclic_divergence_beta(_args("reverse"), rollout_id) == (1.0 if opd else 0)
    loss, _, log = opsd_loss_function(_args("reverse"), batch, logits)
    torch.testing.assert_close(loss, _direct(logits, batch, reverse=opd))
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0],
                               torch.autograd.grad(_direct(logits, batch, reverse=opd), logits)[0])
    assert log["keys"] == ["opsd_loss", "opsd_valid_tokens", "opsd_forward_kl", "opsd_reverse_kl"]
    samples = log["values"][0]
    torch.testing.assert_close(log["values"][3] / samples, _direct(logits, batch, reverse=False).detach())
    torch.testing.assert_close(log["values"][4] / samples, _direct(logits, batch, reverse=True).detach())
    assert not torch.isclose(log["values"][3], log["values"][4])


def test_reverse_divergence_requires_per_update_alpha_and_unclipped_forward_pi(tmp_path):
    from miles.utils.opsd_arguments import validate_opsd_args
    from tests.fast.opsd.test_opsd_arguments import _cyclic_args

    def args(**changes):
        base = _cyclic_args(tmp_path)
        base.__dict__.update({"opsd_cyclic_pi_updates": 9, "opsd_cyclic_opd_updates": 2, "opsd_alpha_schedule": "per_update",
                              "opsd_alpha_values": SQUARE, "opsd_eval_schedule": "cycle_ends",
                              "opsd_cyclic_opd_divergence": "reverse"} | changes)
        return base

    validate_opsd_args(args())
    validate_opsd_args(args(opsd_cyclic_opd_divergence="forward"))
    for changes in ({"opsd_alpha_schedule": None, "opsd_alpha_values": None}, {"opsd_beta": 0.5}, {"opsd_token_clip": 0.05}):
        with pytest.raises(ValueError):
            validate_opsd_args(args(**changes))


def test_launcher_adds_the_flag_only_for_reverse(monkeypatch):
    from tests.fast.opsd.test_opsd_dose_schedule import _launch

    _, forward = _launch(monkeypatch, alpha_schedule="per_update", alpha_preset="square", eval_schedule="cycle_ends")
    _, default = _launch(monkeypatch, alpha_schedule="per_update", alpha_preset="square", eval_schedule="cycle_ends",
                         cyclic_opd_divergence="forward")
    _, reverse = _launch(monkeypatch, alpha_schedule="per_update", alpha_preset="square", eval_schedule="cycle_ends",
                         cyclic_opd_divergence="reverse")
    assert default == forward and "--opsd-cyclic-opd-divergence" not in forward
    index = reverse.index("--opsd-cyclic-opd-divergence")
    assert reverse[index + 1] == "reverse" and reverse[:index] + reverse[index + 2:] == forward
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs

    with pytest.raises(ValueError):
        ScriptArgs(model_name="Qwen3-4B", num_rollout=88, evaluation_queue="/queue", cyclic_teacher_policy="cycle_refresh",
                   cyclic_pi_updates=9, cyclic_opd_updates=2, cyclic_opd_divergence="reverse")


def test_only_the_reverse_kl_mechanism_name_accepts_reverse_opd():
    from miles.utils.tracking_utils.opsd_wandb import run_name

    naming = dict(target="frozen", context="worked", seed=137, task="math", planned_updates=88,
                  cyclic_teacher_policy="cycle_refresh", cyclic_pi_updates=9, cyclic_opd_updates=2,
                  group="mechanism-tests-v1-qwen3-4b-square-revkl-opd-u88-s137-r1", alpha_schedule="per_update",
                  alpha_values=SQUARE, opd_divergence="reverse")
    assert "reverse-KL OPD" in run_name(**naming)
    with pytest.raises(ValueError):
        run_name(**(naming | {"opd_divergence": "forward"}))
    for group in ("mechanism-tests-v1-qwen3-4b-square-u88-s138-r1", "dose-schedule-v1-qwen3-4b-square-u88-s137-r1"):
        with pytest.raises(ValueError):
            run_name(**(naming | {"group": group, "seed": 138 if "s138" in group else 137}))
