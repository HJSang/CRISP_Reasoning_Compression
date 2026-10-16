"""Pairing and evaluation coverage for the fixed versus refreshed teacher screen."""

import json
import shlex
from argparse import Namespace
from types import SimpleNamespace

import pytest

from miles.utils.opsd_study import enqueue_evaluation
from tools.opsd.math_cyclic_protocol import MathCycleCell, evaluation_schedule, optimizer_ablation_cells, screen_cells, screen_counts


def test_balanced_cells_share_only_an_identical_model_baseline():
    cells = screen_cells()
    assert len({cell.run_id() for cell in cells}) == 4
    for model in {cell.model_name for cell in cells}:
        pair = [cell for cell in cells if cell.model_name == model]
        assert {cell.teacher_policy for cell in pair} == {"fixed_original", "cycle_refresh"}
        assert len({cell.baseline_worker for cell in pair}) == 1
        assert pair[0].baseline_worker in {cell.worker for cell in pair}


def test_every_phase_endpoint_and_percentage_milestone_is_reserved():
    schedule = evaluation_schedule()
    assert [s for s, kinds in schedule.items() if "benchmark" in kinds] == [
        0, 9, 18, 27, 36, 44, 53, 62, 71, 80, 88,
    ]
    assert [s for s, kinds in schedule.items() if "validation" in kinds] == [
        0, 7, 11, 18, 22, 29, 33, 40, 44, 51, 55, 62, 66, 73, 77, 84, 88,
    ]
    assert schedule[18] == ("validation", "benchmark")
    counts = screen_counts()
    assert counts["validation_evaluations"] == 66
    assert counts["benchmark_evaluations"] == 42
    assert counts["total_responses"] == 101184
    with pytest.raises(ValueError, match="complete cycles"):
        evaluation_schedule(updates=89)


def test_overlapping_suites_share_one_immutable_export_and_cannot_be_dropped(tmp_path):
    queue = tmp_path / "queue"
    queue.mkdir()
    (queue / "heartbeat.json").write_text("{}")
    checkpoint = tmp_path / "run" / "eval-snapshots" / "step_17"
    checkpoint.mkdir(parents=True)
    (checkpoint / ".complete").touch()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").write_bytes(b"immutable")
    args = Namespace(
        opsd_eval_queue=queue, num_rollout=88, save=None,
        opsd_cyclic_teacher_policy="fixed_original", opsd_cyclic_pi_updates=7, opsd_cyclic_opd_updates=4,
    )
    enqueue_evaluation(args, 17, None, checkpoint)
    job_path = queue / "pending/run-step-0018.json"
    job = json.loads(job_path.read_text())
    assert job["evaluation_suites"] == ["validation", "benchmark"]
    job["evaluation_suites"] = ["benchmark"]
    job_path.write_text(json.dumps(job))
    with pytest.raises(ValueError, match="required suites"):
        enqueue_evaluation(args, 17, None, checkpoint)


def test_launcher_expresses_cycle_policy_without_recovery_saves(monkeypatch):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs, execute

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("RAY_ADDRESS", "http://127.0.0.1:8265")
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    calls = []
    monkeypatch.setattr(ScriptArgs, "create_backend", lambda _: SimpleNamespace(execute_train=lambda **kw: calls.append(kw)))
    execute(ScriptArgs(num_rollout=88, evaluation_queue="/queue", cyclic_teacher_policy="cycle_refresh"))
    argv = shlex.split(calls[0]["train_args"])
    assert argv[argv.index("--opsd-cyclic-teacher-policy") + 1] == "cycle_refresh"
    assert argv[argv.index("--opsd-cyclic-pi-updates") + 1] == "7"
    assert argv[argv.index("--opsd-cyclic-opd-updates") + 1] == "4"
    assert "--save" not in argv and "--no-load-optim" in argv
    assert argv[argv.index("--micro-batch-size") + 1] == "1"


@pytest.mark.parametrize("changes", [
    {"num_rollout": 87}, {"teacher_ema_decay": 0.9}, {"save_checkpoints": True},
    {"snapshot_interval": 7}, {"micro_batch_size": 2}, {"task": "code"},
])
def test_launcher_rejects_incompatible_cycle_contract(changes):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs

    config = dict(num_rollout=88, evaluation_queue="/queue", cyclic_teacher_policy="fixed_original")
    with pytest.raises(ValueError):
        ScriptArgs(**(config | changes))


@pytest.mark.parametrize("model", ["Qwen3-4B", "Qwen3-8B"])
def test_optimizer_cells_hold_teacher_model_and_baseline_fixed_with_distinct_recipe_ids(model):
    cells = optimizer_ablation_cells(model)
    assert {(cell.optimizer_policy, cell.lr_schedule) for cell in cells} == {
        ("reset_each_phase", "constant"), ("carry", "constant"),
        ("reset_each_phase", "global_linear"), ("carry", "global_linear"),
    }
    assert {cell.model_name for cell in cells} == {model}
    assert {cell.teacher_policy for cell in cells} == {"fixed_original"}
    assert {cell.baseline_worker for cell in cells} == {"worker-a"}
    assert len({cell.run_id() for cell in cells}) == 4
    assert not {cell.run_id() for cell in cells} & {cell.run_id() for cell in screen_cells()}
    ready = MathCycleCell("worker-a", model, "cycle_refresh", "worker-a", "carry", "global_linear", "readiness")
    assert "-refresh-carry-linear-ready-s137-r1" in ready.run_id()


@pytest.mark.parametrize("policy", ["reset_each_phase", "carry"])
@pytest.mark.parametrize("schedule", ["constant", "global_linear"])
@pytest.mark.parametrize("updates,phase", [(88, (7, 4)), (4, (1, 1))])
def test_launcher_explicitly_wires_optimizer_history_and_applied_lr_endpoints(monkeypatch, policy, schedule, updates, phase):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs, execute

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("RAY_ADDRESS", "http://127.0.0.1:8265")
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    calls = []
    monkeypatch.setattr(ScriptArgs, "create_backend", lambda _: SimpleNamespace(execute_train=lambda **kw: calls.append(kw)))
    execute(ScriptArgs(num_rollout=updates, evaluation_queue="/queue", cyclic_teacher_policy="fixed_original",
                       cyclic_pi_updates=phase[0], cyclic_opd_updates=phase[1],
                       cyclic_optimizer_policy=policy, cyclic_lr_schedule=schedule))
    argv = shlex.split(calls[0]["train_args"])
    assert argv[argv.index("--opsd-cyclic-optimizer-policy") + 1] == policy
    assert argv[argv.index("--opsd-cyclic-lr-schedule") + 1] == schedule
    assert argv[argv.index("--lr") + 1] == "5e-6"
    assert "--save" not in argv and "--no-load-optim" in argv
    if schedule == "global_linear":
        assert argv[argv.index("--lr-decay-style") + 1] == "linear"
        assert int(argv[argv.index("--lr-decay-iters") + 1]) == updates - 1
        assert argv[argv.index("--min-lr") + 1] == "5e-7"
    else:
        assert argv[argv.index("--lr-decay-style") + 1] == "constant"
        assert "--lr-decay-iters" not in argv


@pytest.mark.parametrize("changes", [{"cyclic_optimizer_policy": "carry"}, {"cyclic_lr_schedule": "global_linear"}])
def test_launcher_rejects_cyclic_recipe_without_a_cyclic_run(changes):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs

    with pytest.raises(ValueError, match="require a cyclic teacher"):
        ScriptArgs(**changes)


def _cyclic_launch(monkeypatch, model_name):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs, execute

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("RAY_ADDRESS", "http://127.0.0.1:8265")
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    calls = []
    monkeypatch.setattr(ScriptArgs, "create_backend", lambda _: SimpleNamespace(execute_train=lambda **kw: calls.append(kw)))
    execute(ScriptArgs(model_name=model_name, run_id="cell", num_rollout=88, evaluation_queue="/queue",
                       cyclic_teacher_policy="cycle_refresh", cyclic_pi_updates=9, cyclic_opd_updates=2))
    return calls[0]


def test_qwen_models_keep_their_megatron_model_types():
    from scripts.run_qwen3_4b_opsd_study import _MODELS

    for name in ("Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"):
        assert _MODELS[name].megatron_model_type == name.replace("Qwen", "qwen")


def test_gemma_cyclic_recipe_changes_only_model_identity_target_budget_and_determinism(monkeypatch):
    qwen, gemma = (_cyclic_launch(monkeypatch, name) for name in ("Qwen3-4B", "gemma-3-4b-text"))
    assert (qwen["megatron_model_type"], gemma["megatron_model_type"]) == ("qwen3-4B", "gemma-3-4b-it")
    assert "--sglang-enable-deterministic-inference" in shlex.split(qwen["train_args"])
    expected = qwen["train_args"].replace("/Qwen3-4B", "/gemma-3-4b-text").replace(
        "--opsd-target-cache-gib 8 --opsd-target-microbatch-gib 2", "--opsd-target-cache-gib 9 --opsd-target-microbatch-gib 3"
    ).replace("--sglang-enable-deterministic-inference ", "")
    assert gemma["train_args"] == expected != qwen["train_args"]
    assert {key: value for key, value in gemma.items() if key not in {"train_args", "megatron_model_type"}} == {
        key: value for key, value in qwen.items() if key not in {"train_args", "megatron_model_type"}
    }


@pytest.mark.parametrize("config", [
    dict(model_name="gemma-3-4b-text", task="code"),
    dict(model_name="Qwen3-1.7B", num_rollout=88, evaluation_queue="/queue", cyclic_teacher_policy="cycle_refresh"),
])
def test_launcher_rejects_unvalidated_model_task_pairs(config):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs

    with pytest.raises(ValueError):
        ScriptArgs(**config)


def test_pi_only_clip_adds_exactly_one_flag_to_the_qwen_8b_cyclic_argv(monkeypatch):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs, execute

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("RAY_ADDRESS", "http://127.0.0.1:8265")
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    calls = []
    monkeypatch.setattr(ScriptArgs, "create_backend", lambda _: SimpleNamespace(execute_train=lambda **kw: calls.append(kw)))
    config = dict(model_name="Qwen3-8B", run_id="cell", num_rollout=88, evaluation_queue="/queue",
                  cyclic_teacher_policy="cycle_refresh", cyclic_pi_updates=9, cyclic_opd_updates=2)
    execute(ScriptArgs(**config))
    execute(ScriptArgs(**config, cyclic_pi_token_clip=1e-7))
    plain, clipped = (shlex.split(call["train_args"]) for call in calls)
    assert "--opsd-cyclic-pi-token-clip" not in plain
    index = clipped.index("--opsd-cyclic-pi-token-clip")
    assert float(clipped[index + 1]) == 1e-7 and clipped[:index] + clipped[index + 2:] == plain
    with pytest.raises(ValueError, match="require a cyclic teacher"):
        ScriptArgs(cyclic_pi_token_clip=1e-7)



def test_pi_only_and_fixed_teacher_follow_ups_add_only_their_flags(monkeypatch):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs, execute

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("RAY_ADDRESS", "http://127.0.0.1:8265")
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    calls = []
    monkeypatch.setattr(ScriptArgs, "create_backend", lambda _: SimpleNamespace(execute_train=lambda **kw: calls.append(kw)))
    config = dict(model_name="Qwen3-8B", run_id="cell", num_rollout=88, evaluation_queue="/queue", cyclic_pi_updates=9,
                  cyclic_opd_updates=2, cyclic_pi_token_clip=1e-7, cyclic_teacher_policy="cycle_refresh")
    execute(ScriptArgs(**config))
    execute(ScriptArgs(**config | {"cyclic_opd_context": "worked"}))
    execute(ScriptArgs(**config | {"cyclic_teacher_policy": "fixed_original"}))
    clipped, pi_only, fixed = (shlex.split(call["train_args"]) for call in calls)
    flag = pi_only.index("--opsd-cyclic-opd-context")
    assert pi_only[flag + 1] == "worked" and pi_only[:flag] + pi_only[flag + 2:] == clipped
    index = clipped.index("--opsd-cyclic-teacher-policy")
    assert fixed == clipped[:index + 1] + ["fixed_original"] + clipped[index + 2:]
    with pytest.raises(ValueError):
        ScriptArgs(cyclic_opd_context="worked")
    with pytest.raises(ValueError):
        ScriptArgs(**config | {"cyclic_opd_context": "answer"})


def test_thinking_arm_changes_only_its_flags_lengths_and_scaled_target_budgets(monkeypatch):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs, execute

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("RAY_ADDRESS", "http://127.0.0.1:8265")
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    calls = []
    monkeypatch.setattr(ScriptArgs, "create_backend", lambda _: SimpleNamespace(execute_train=lambda **kw: calls.append(kw)))
    config = dict(model_name="Qwen3-8B", run_id="cell", num_rollout=88, evaluation_queue="/queue", cyclic_pi_updates=9,
                  cyclic_opd_updates=2, cyclic_pi_token_clip=1e-7, cyclic_teacher_policy="cycle_refresh")
    execute(ScriptArgs(**config))
    execute(ScriptArgs(**config | dict(thinking=True, rollout_max_response_len=8192, seq_length=10240)))
    plain, think = (shlex.split(call["train_args"]) for call in calls)
    flag = think.index("--opsd-thinking")
    think = think[:flag] + think[flag + 1:]
    changes = {plain[i]: (plain[i + 1], think[i + 1]) for i in range(len(plain) - 1) if plain[i + 1] != think[i + 1]}
    assert len(plain) == len(think) and changes == {
        "--rollout-max-response-len": ("4096", "8192"), "--opsd-target-cache-gib": ("8", "16"),
        "--opsd-target-microbatch-gib": ("2", "4"), "--seq-length": ("8192", "10240"),
    }
    with pytest.raises(ValueError, match="room for the prompt"):
        ScriptArgs(**config | dict(rollout_max_response_len=8192))
