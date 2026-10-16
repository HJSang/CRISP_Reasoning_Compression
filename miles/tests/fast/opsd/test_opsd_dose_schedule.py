"""Per-update alpha (dose-vs-schedule) on the cyclic refresh/Adam layout, on CPU."""

import json
import shlex
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.training_utils.data.opsd import teacher_batch
from miles.backends.training_utils.loss.hub.opsd import OPSDTarget
from miles.utils.opsd_cyclic import cycle_end_evaluation_suites, cyclic_step, rollout_context

STUDENT, WORKED, RESPONSE = [11, 12, 13], [11, 21, 22, 23, 12, 13], [31, 32, 33, 34]


def _scorer(data, rollout_id=0):
    """A deterministic stand-in for the teacher prepass: distributions depend only on each token sequence."""
    targets = []
    for tokens, response, index in zip(data["tokens"], data["response_lengths"], data["sample_indices"], strict=True):
        generator = torch.Generator().manual_seed(int(sum((i + 1) * int(t) for i, t in enumerate(tokens))))
        log_probs = torch.randn(response, 9, generator=generator).log_softmax(-1)
        targets.append(OPSDTarget(int(index), rollout_id, tuple(tokens[-response:].tolist()), 1.0, 9, 0, log_probs))
    return targets


def _rollout(teacher_prefix):
    tokens = torch.tensor(STUDENT + RESPONSE)
    return {"tokens": [tokens], "total_lengths": [len(tokens)], "response_lengths": [len(RESPONSE)],
            "loss_masks": [torch.ones(len(RESPONSE))], "sample_indices": [0], "teacher_prompt_ids": [teacher_prefix]}


def _batch(rollout):
    return teacher_batch(rollout, seq_length=64, local_vocab_width=9, cache_bytes=10**9, microbatch_bytes=10**9,
                         micro_batch_size=1)


def _actor(monkeypatch, values):
    from miles.backends.training_utils import parallel

    monkeypatch.setattr(parallel, "_parallel_state", Namespace(tp=Namespace(rank=0, size=1, group=None)))
    return SimpleNamespace(args=Namespace(opsd_alpha_schedule="per_update", opsd_alpha_values=values),
                           opsd_alpha_step_stats=None)


def test_square_arm_reproduces_the_9_2_pi_and_opd_targets_exactly(monkeypatch):
    from miles.backends.megatron_utils.opsd_alpha import alpha_targets

    square = [1.0 if update % 11 < 9 else 0.0 for update in range(88)]
    actor = _actor(monkeypatch, square)
    # Per-update path: every update scores the worked-PI prefix (q+) and the exact student sequence (q0).
    rollout = _rollout(WORKED)
    privileged, reference = _scorer(_batch(rollout)), _scorer({k: rollout[k] for k in _batch(rollout)})
    for rollout_id, existing_prefix in ((0, WORKED), (8, WORKED), (9, STUDENT), (10, STUDENT)):
        (target,) = alpha_targets(actor, privileged, reference, device="cpu", rollout_id=rollout_id)
        (existing,) = _scorer(_batch(_rollout(existing_prefix)))  # the 9/2 phase target for that update
        assert torch.equal(target.log_probs, existing.log_probs)
        expected_kl = actor.opsd_alpha_step_stats["train/alpha_kl_privileged_reference"] * square[rollout_id]
        assert actor.opsd_alpha_step_stats["train/alpha_kl_target_reference"] == pytest.approx(expected_kl)


def test_constant_arm_interpolates_normalized_targets_with_a_smaller_kl(monkeypatch):
    from miles.backends.megatron_utils.opsd_alpha import alpha_targets

    actor = _actor(monkeypatch, [9 / 11] * 88)
    rollout = _rollout(WORKED)
    privileged, reference = _scorer(_batch(rollout)), _scorer({k: rollout[k] for k in _batch(rollout)})
    (target,) = alpha_targets(actor, privileged, reference, device="cpu", rollout_id=5)
    log_plus, log_zero = privileged[0].log_probs, reference[0].log_probs
    torch.testing.assert_close(target.log_probs, (log_zero + 9 / 11 * (log_plus - log_zero)).log_softmax(-1))
    stats = actor.opsd_alpha_step_stats
    assert stats["train/alpha_value"] == 9 / 11
    assert 0 < stats["train/alpha_kl_target_reference"] < stats["train/alpha_kl_privileged_reference"]


def test_per_update_rollouts_use_the_worked_prefix_but_keep_the_9_2_resets(monkeypatch):
    from tests.fast.opsd.test_opsd_cyclic import _actor as cyclic_actor
    from tests.fast.opsd.test_opsd_cyclic import _mock_reset, _rollout as cyclic_rollout

    from miles.backends.megatron_utils.opsd_cyclic import begin_cyclic_step, complete_cyclic_step

    resets = _mock_reset(monkeypatch)
    actor = cyclic_actor()
    actor.args.opsd_cyclic_pi_updates, actor.args.opsd_cyclic_opd_updates = 9, 2
    actor.args.opsd_alpha_schedule = "per_update"
    for rollout_id in range(11):
        assert rollout_context(actor.args, cyclic_step(actor.args, rollout_id)) == "worked"
        begin_cyclic_step(actor, cyclic_rollout("worked"), rollout_id=rollout_id, num_optimizer_steps=1)
        actor.opt_param_scheduler.num_steps += 4
        complete_cyclic_step(actor, rollout_id=rollout_id)
    assert len(resets) == 2  # updates 1 and 10, exactly where 9/2 resets Adam
    with pytest.raises(ValueError, match="scheduled PI/OPD phase"):
        begin_cyclic_step(actor, cyclic_rollout("none"), rollout_id=11, num_optimizer_steps=1)


def test_cycle_end_schedule_evaluates_validation_at_cycle_ends_and_benchmarks_at_0_44_88():
    schedule = {step: suites for step in range(89) if (suites := cycle_end_evaluation_suites(step, planned_updates=88, cycle=11))}
    assert sorted(step for step, suites in schedule.items() if "validation" in suites) == list(range(0, 89, 11))
    assert sorted(step for step, suites in schedule.items() if "benchmark" in suites) == [0, 44, 88]


def _launch(monkeypatch, **changes):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs, execute

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("RAY_ADDRESS", "http://127.0.0.1:8265")
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    calls = []
    monkeypatch.setattr(ScriptArgs, "create_backend", lambda _: SimpleNamespace(execute_train=lambda **kw: calls.append(kw)))
    args = ScriptArgs(**dict(model_name="Qwen3-4B", run_id="cell", num_rollout=88, evaluation_queue="/queue",
                             cyclic_teacher_policy="cycle_refresh", cyclic_pi_updates=9, cyclic_opd_updates=2) | changes)
    execute(args)
    return args, shlex.split(calls[0]["train_args"])


@pytest.mark.parametrize("preset", ["square", "constant", "shuffled", "block"])
def test_every_preset_carries_the_same_dose_and_only_adds_its_flags(monkeypatch, preset):
    _, plain = _launch(monkeypatch)
    args, argv = _launch(monkeypatch, alpha_schedule="per_update", alpha_preset=preset, eval_schedule="cycle_ends")
    values = [float(v) for v in argv[argv.index("--opsd-alpha-values") + 1].split(",")]
    assert values == args.alpha_values and len(values) == 88 and sum(values) == pytest.approx(72)
    extra = ["--opsd-alpha-schedule", "per_update", "--opsd-alpha-values", argv[argv.index("--opsd-alpha-values") + 1],
             "--opsd-aggregate-staging-gib", "24", "--opsd-eval-schedule", "cycle_ends"]
    start = argv.index("--opsd-alpha-schedule")
    assert argv[start:start + len(extra)] == extra and argv[:start] + argv[start + len(extra):] == plain
    square = [1.0 if update % 11 < 9 else 0.0 for update in range(88)]
    assert {"square": values == square, "constant": set(values) == {9 / 11}, "block": values == [1.0] * 72 + [0.0] * 16,
            "shuffled": sorted(values) == sorted(square) and values != square}[preset]


def test_shuffled_order_is_seeded_and_presets_require_the_cyclic_layout(monkeypatch):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs

    first, _ = _launch(monkeypatch, alpha_schedule="per_update", alpha_preset="shuffled")
    again, _ = _launch(monkeypatch, alpha_schedule="per_update", alpha_preset="shuffled")
    other, _ = _launch(monkeypatch, alpha_schedule="per_update", alpha_preset="shuffled", alpha_shuffle_seed=7)
    assert first.alpha_values == again.alpha_values != other.alpha_values
    for changes in ({"cyclic_teacher_policy": None}, {"alpha_preset": "ramp"}, {"alpha_kl_budget": 0.1}):
        with pytest.raises(ValueError):
            ScriptArgs(**dict(model_name="Qwen3-4B", num_rollout=88, evaluation_queue="/queue", alpha_schedule="per_update",
                              alpha_preset="square", cyclic_teacher_policy="cycle_refresh", cyclic_pi_updates=9,
                              cyclic_opd_updates=2) | changes)


def test_per_update_arguments_require_a_full_valid_alpha_list(tmp_path):
    from tests.fast.opsd.test_opsd_arguments import _cyclic_args
    from miles.utils.opsd_arguments import validate_opsd_args

    def args(**changes):
        base = _cyclic_args(tmp_path)
        base.__dict__.update({"opsd_cyclic_pi_updates": 9, "opsd_cyclic_opd_updates": 2, "opsd_alpha_schedule": "per_update",
                              "opsd_alpha_values": [1.0] * 72 + [0.0] * 16, "opsd_eval_schedule": "cycle_ends"} | changes)
        return base

    validate_opsd_args(args())
    for changes in ({"opsd_alpha_values": [1.0] * 87}, {"opsd_alpha_values": [1.5] * 88}, {"opsd_alpha_eos_anchor": True},
                    {"opsd_alpha_kl_budget": 0.1}, {"opsd_cyclic_pi_token_clip": 1e-7}):
        with pytest.raises(ValueError):
            validate_opsd_args(args(**changes))
    with pytest.raises(ValueError, match="per_update"):
        validate_opsd_args(args(opsd_alpha_schedule=None))


@pytest.mark.parametrize("preset", ["square", "constant", "shuffled", "block"])
def test_dose_arm_names_must_match_their_alpha_lists(monkeypatch, preset):
    from miles.utils.tracking_utils.opsd_wandb import run_name

    args, _ = _launch(monkeypatch, alpha_schedule="per_update", alpha_preset=preset)
    naming = dict(target="frozen", context="worked", seed=137, task="math", planned_updates=88,
                  cyclic_teacher_policy="cycle_refresh", cyclic_pi_updates=9, cyclic_opd_updates=2,
                  group=f"dose-schedule-v1-qwen3-4b-{preset}-u88-s137-r1", alpha_schedule="per_update",
                  alpha_values=args.alpha_values)
    assert run_name(**naming).startswith(f"Qwen3-4B | math | dose-vs-schedule: {preset}, Σα=72")
    other = "block" if preset != "block" else "square"
    with pytest.raises(ValueError):
        run_name(**(naming | {"group": f"dose-schedule-v1-qwen3-4b-{other}-u88-s137-r1"}))


def test_pi_only_preset_keeps_the_layout_and_sets_alpha_one_everywhere(monkeypatch):
    _, square_argv = _launch(monkeypatch, alpha_schedule="per_update", alpha_preset="square", eval_schedule="cycle_ends")
    args, argv = _launch(monkeypatch, alpha_schedule="per_update", alpha_preset="pi_only", eval_schedule="cycle_ends")
    assert args.alpha_values == [1.0] * 88
    index = argv.index("--opsd-alpha-values") + 1
    assert [float(v) for v in argv[index].split(",")] == [1.0] * 88
    assert argv[:index] + argv[index + 1:] == square_argv[:index] + square_argv[index + 1:]


@pytest.mark.parametrize(("arm", "seed", "policy", "preset"), [
    ("square", 138, "cycle_refresh", "square"), ("square", 139, "cycle_refresh", "square"),
    ("fixedteacher", 137, "fixed_original", "square"), ("pionly", 137, "cycle_refresh", "pi_only"),
])
def test_mechanism_test_names_must_match_their_single_changed_factor(monkeypatch, arm, seed, policy, preset):
    from miles.utils.tracking_utils.opsd_wandb import run_name

    args, _ = _launch(monkeypatch, alpha_schedule="per_update", alpha_preset=preset, cyclic_teacher_policy=policy)
    naming = dict(target="frozen", context="worked", seed=seed, task="math", planned_updates=88,
                  cyclic_teacher_policy=policy, cyclic_pi_updates=9, cyclic_opd_updates=2,
                  group=f"mechanism-tests-v1-qwen3-4b-{arm}-u88-s{seed}-r1", alpha_schedule="per_update",
                  alpha_values=args.alpha_values)
    assert run_name(**naming).startswith("Qwen3-4B | math | mechanism test: ")
    other_policy = "fixed_original" if policy == "cycle_refresh" else "cycle_refresh"
    for changes in ({"seed": 140}, {"cyclic_teacher_policy": other_policy}, {"alpha_values": [9 / 11] * 88},
                    {"group": f"mechanism-tests-v1-qwen3-4b-{arm}-u88-s136-r1"}):
        with pytest.raises(ValueError):
            run_name(**(naming | changes))
    if arm == "square":
        with pytest.raises(ValueError):
            run_name(**(naming | {"seed": 137, "group": "mechanism-tests-v1-qwen3-4b-square-u88-s137-r1"}))


def test_scheduled_suites_drive_the_study_queue(tmp_path):
    from miles.utils.opsd_study import enqueue_evaluation

    queue = tmp_path / "queue"
    queue.mkdir()
    (queue / "heartbeat.json").write_text("{}")
    args = Namespace(opsd_eval_queue=queue, num_rollout=88, save=None, opsd_cyclic_teacher_policy="cycle_refresh",
                     opsd_cyclic_pi_updates=9, opsd_cyclic_opd_updates=2, opsd_eval_schedule="cycle_ends")
    enqueue_evaluation(args, 8, None, tmp_path / "missing")  # update 9 is not evaluated on the reduced schedule
    checkpoint = tmp_path / "run" / "eval-snapshots" / "step_43"
    checkpoint.mkdir(parents=True)
    for name, content in ((".complete", ""), ("config.json", "{}")):
        (checkpoint / name).write_text(content)
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    enqueue_evaluation(args, 43, None, checkpoint)
    (job,) = [json.loads(p.read_text()) for p in (queue / "pending").glob("*.json")]
    assert job["completed_updates"] == 44 and job["evaluation_suites"] == ["validation", "benchmark"]
