"""Checkpoint cadence, queue failure handling and metric invariance."""

import json
import shlex
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from tests.fast.opsd.test_opsd_contract import _loss_fixture

from miles.backends.training_utils.loss.hub.opsd import opsd_loss_function
from miles.utils.opsd_checkpoint import checkpoint_digest
from miles.utils.opsd_study import enqueue_evaluation, evaluation_steps, retire_evaluation_snapshot


@pytest.mark.parametrize("missing", ["MILES_SCRIPT_EXTERNAL_RAY", "RAY_ADDRESS"])
def test_study_launcher_requires_explicit_cluster_before_any_commands(monkeypatch, missing):
    from scripts.run_qwen3_4b_opsd_study import execute

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("RAY_ADDRESS", "http://127.0.0.1:8265")
    monkeypatch.delenv(missing)
    with pytest.raises(ValueError, match="isolated Ray cluster"):
        execute(None)


def test_percentage_cadence_deduplicates_and_includes_final_once():
    assert evaluation_steps(4) == (1, 2, 3, 4)
    assert evaluation_steps(64) == (7, 13, 20, 26, 32, 39, 45, 52, 58, 64)
    assert evaluation_steps(1) == (1,)
    with pytest.raises(ValueError):
        evaluation_steps(0)


@pytest.mark.parametrize("recovery", [False, True])
def test_study_launcher_separates_temporary_eval_from_recovery_saves(monkeypatch, recovery):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs, execute

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("RAY_ADDRESS", "http://127.0.0.1:8265")
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    calls = []
    backend = SimpleNamespace(execute_train=lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(ScriptArgs, "create_backend", lambda _: backend)
    execute(ScriptArgs(evaluation_queue="/queue", save_checkpoints=recovery, run_id="branch"))
    argv = shlex.split(calls[0]["train_args"])
    assert ("--save" in argv) is recovery
    assert argv[argv.index("--save-interval") + 1] == "1"
    assert "--custom-megatron-post-save-hook-path" in argv
    directory = "hf" if recovery else "eval-snapshots"
    assert argv[argv.index("--save-hf") + 1].endswith(f"/branch/{directory}/step_{{rollout_id}}")


@pytest.mark.parametrize("stop", [0, 8])
def test_study_early_stop_must_fit_planned_updates(stop):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs

    with pytest.raises(ValueError, match="Early stopping"):
        ScriptArgs(num_rollout=7, stop_after_rollout=stop)


@pytest.mark.parametrize("stop", [5, 7])
def test_early_final_checkpoint_is_evaluated_and_drained(tmp_path, monkeypatch, stop):
    import miles.utils.opsd_study as study

    queue = tmp_path / "queue"
    queue.mkdir()
    (queue / "heartbeat.json").write_text("{}")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / ".complete").touch()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").write_bytes(b"immutable-model")
    args = Namespace(
        opsd_eval_queue=queue, num_rollout=64, save=str(tmp_path / "run/checkpoints"),
        debug_exit_after_rollout=stop, start_rollout_id=0,
    )
    completed = []

    def finish_pending(_):
        pending = list((queue / "pending").glob("*.json"))
        assert len(pending) == 1
        job = pending[0]
        completed.append(json.loads(job.read_text())["completed_updates"])
        job.replace(queue / "done" / job.name)

    monkeypatch.setattr(study.time, "sleep", finish_pending)
    enqueue_evaluation(args, stop - 1, checkpoint, checkpoint)
    assert completed == [stop]
    assert not list((queue / "pending").glob("*.json"))


def test_queue_uses_completed_updates_and_refuses_changed_checkpoint(tmp_path):
    queue = tmp_path / "queue"
    queue.mkdir()
    (queue / "heartbeat.json").write_text("{}")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / ".complete").touch()
    (checkpoint / "config.json").write_text('{"model_type":"qwen3"}')
    weights = checkpoint / "model.safetensors"
    weights.write_bytes(b"immutable-test-model")
    args = Namespace(
        opsd_eval_queue=queue, num_rollout=64, save=str(tmp_path / "run/checkpoints"),
        use_wandb=True, wandb_opsd_profile=True, wandb_team="team", wandb_project="opsd", wandb_run_id="test-run",
    )
    enqueue_evaluation(args, 5, checkpoint, None)
    assert not (queue / "pending").exists()
    with pytest.raises(RuntimeError, match="--save-hf"):
        enqueue_evaluation(args, 6, checkpoint, None)
    enqueue_evaluation(args, 6, checkpoint, checkpoint)
    job = queue / "pending/run-step-0007.json"
    assert json.loads(job.read_text())["completed_updates"] == 7
    assert json.loads(job.read_text())["checkpoint_kind"] == "full_model"
    assert json.loads(job.read_text())["wandb"] == {"entity": "team", "project": "opsd", "run_id": "test-run"}
    enqueue_evaluation(args, 6, checkpoint, checkpoint)
    assert len(list((queue / "pending").glob("*.json"))) == 1
    weights.write_bytes(b"modified-model")
    with pytest.raises(ValueError, match="collides"):
        enqueue_evaluation(args, 6, checkpoint, checkpoint)
    (queue / "failed/bad.json").write_text("{}")
    with pytest.raises(RuntimeError, match="Evaluation failed"):
        enqueue_evaluation(args, 6, checkpoint, checkpoint)


def test_full_checkpoint_identity_covers_metadata_and_rejects_partial_exports(tmp_path):
    with pytest.raises(ValueError, match="completion marker"):
        checkpoint_digest(tmp_path)

    (tmp_path / ".complete").touch()
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    original = checkpoint_digest(tmp_path)
    (tmp_path / "tokenizer_config.json").write_text('{"chat_template":"new-template"}')
    assert checkpoint_digest(tmp_path) != original
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map":{"weight":"missing.safetensors"}}')
    with pytest.raises(ValueError, match="missing an indexed shard"):
        checkpoint_digest(tmp_path)


def test_temporary_snapshot_queue_keeps_identity_and_deletes_only_consumed_export(tmp_path):
    queue = tmp_path / "queue"
    queue.mkdir()
    (queue / "heartbeat.json").write_text("{}")
    checkpoint = tmp_path / "run" / "eval-snapshots" / "step_6"
    checkpoint.mkdir(parents=True)
    (checkpoint / ".complete").touch()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").write_bytes(b"snapshot")
    args = Namespace(opsd_eval_queue=queue, num_rollout=64, save=None)
    enqueue_evaluation(args, 6, None, checkpoint)
    job = json.loads((queue / "pending/run-step-0007.json").read_text())
    assert job["temporary_snapshot"] is True
    assert job["checkpoint_sha256"] == checkpoint_digest(checkpoint)
    with pytest.raises(ValueError, match="outside"):
        retire_evaluation_snapshot(job | {"checkpoint": str(tmp_path / "source")})
    retire_evaluation_snapshot(job | {"temporary_snapshot": False})
    assert checkpoint.exists()
    retire_evaluation_snapshot(job)
    assert not checkpoint.exists()


def test_logged_loss_matches_sample_mean_not_inverse_microbatch(monkeypatch):
    from miles.backends.training_utils import parallel

    monkeypatch.setattr(parallel, "_parallel_state", Namespace(tp=Namespace(rank=0, size=1, group=None)))
    logits, batch, _ = _loss_fixture()
    args = Namespace(opsd_beta=0, opsd_temperature=1, opsd_token_clip=0, vocab_size=5, opsd_reduction="sample_mean")
    loss, _, log = opsd_loss_function(args, batch, logits)
    torch.testing.assert_close(log["values"][1] / 2, loss)
    assert log["values"][0] == 2


def test_full_update_capture_cannot_run_on_live_study(monkeypatch):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs, execute

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("RAY_ADDRESS", "http://127.0.0.1:8265")
    with pytest.raises(ValueError, match="correctness replay"):
        execute(ScriptArgs(capture_full_update=True))


def test_paired_warmup_retains_only_final_source(tmp_path, monkeypatch):
    import miles.utils.opsd_study as study

    queue = tmp_path / 'queue'
    queue.mkdir()
    (queue / 'heartbeat.json').write_text('{}')
    checkpoint = tmp_path / 'warm' / 'eval-snapshots' / 'step_6'
    checkpoint.mkdir(parents=True)
    (checkpoint / '.complete').touch()
    (checkpoint / 'config.json').write_text('{}')
    (checkpoint / 'model.safetensors').write_bytes(b'warm-source')
    args = Namespace(opsd_eval_queue=queue, num_rollout=7, save=None, opsd_retain_final_eval_snapshot=True)

    def finish(_):
        for job in (queue / 'pending').glob('*.json'):
            record = json.loads(job.read_text())
            assert record['temporary_snapshot'] is False
            retire_evaluation_snapshot(record)
            job.replace(queue / 'done' / job.name)

    monkeypatch.setattr(study.time, 'sleep', finish)
    enqueue_evaluation(args, 6, None, checkpoint)
    assert checkpoint.exists()


def test_replication_warmup_exports_only_final_and_resets_adam(monkeypatch):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs, execute

    monkeypatch.setenv('MILES_SCRIPT_EXTERNAL_RAY', '1')
    monkeypatch.setenv('RAY_ADDRESS', 'http://127.0.0.1:8265')
    monkeypatch.delenv('WANDB_PROJECT', raising=False)
    calls = []
    monkeypatch.setattr(ScriptArgs, 'create_backend', lambda _: SimpleNamespace(execute_train=lambda **kw: calls.append(kw)))
    execute(ScriptArgs(num_rollout=7, snapshot_interval=7, retain_final_snapshot=True,
                       evaluation_queue='/queue', seed=29, rollout_seed=29))
    argv = shlex.split(calls[0]['train_args'])
    assert argv[argv.index('--num-rollout') + 1] == '7'
    assert argv[argv.index('--save-interval') + 1] == '7'
    assert '--opsd-retain-final-eval-snapshot' in argv
    assert '--no-load-optim' in argv and '--no-load-rng' in argv and '--save' not in argv
    assert argv[argv.index('--seed') + 1] == argv[argv.index('--rollout-seed') + 1] == '29'


def _clip_args(pi_updates, clip):
    return Namespace(opsd_beta=0, opsd_temperature=1, opsd_token_clip=0, vocab_size=5, opsd_reduction="sample_mean",
                     opsd_cyclic_pi_token_clip=clip, opsd_cyclic_teacher_policy="cycle_refresh", num_rollout=88,
                     opsd_cyclic_pi_updates=pi_updates, opsd_cyclic_opd_updates=2,
                     opsd_cyclic_optimizer_policy="reset_each_phase")


@pytest.mark.parametrize("pi_updates,clipped", [(9, True), (2, False)])
def test_pi_only_clip_applies_on_worked_pi_rollouts_and_reports_the_unclipped_loss(monkeypatch, pi_updates, clipped):
    from miles.backends.training_utils import parallel
    from miles.backends.training_utils.loss.hub.opsd import reference_loss
    from miles.backends.training_utils.loss.hub.opsd_math import OPSDLossConfig

    monkeypatch.setattr(parallel, "_parallel_state", Namespace(tp=Namespace(rank=0, size=1, group=None)))
    logits, batch, _ = _loss_fixture()  # rollout 3: PI with 9 PI updates per cycle, OPD with 2
    loss, _, log = opsd_loss_function(_clip_args(pi_updates, 1e-2), batch, logits)
    expected_clip = 1e-2 if clipped else None
    expected, _ = reference_loss(logits, batch, config=OPSDLossConfig(temperature=1, token_clip=expected_clip),
                                 vocab_size=5, reduction="sample_mean")
    unclipped, _ = reference_loss(logits, batch, config=OPSDLossConfig(temperature=1, token_clip=None),
                                  vocab_size=5, reduction="sample_mean")
    torch.testing.assert_close(loss, expected)
    assert log["keys"] == ["opsd_loss", "opsd_valid_tokens", "opsd_unclipped_loss", "opsd_token_clip"]
    torch.testing.assert_close(log["values"][3] / 2, unclipped.detach())
    assert log["values"][4].item() / 2 == pytest.approx(1e-2 if clipped else 0.0)
    assert (loss < unclipped).item() is clipped


def test_static_recipes_log_only_the_original_metrics(monkeypatch):
    from miles.backends.training_utils import parallel

    monkeypatch.setattr(parallel, "_parallel_state", Namespace(tp=Namespace(rank=0, size=1, group=None)))
    logits, batch, _ = _loss_fixture()
    _, _, log = opsd_loss_function(_clip_args(9, None), batch, logits)
    assert log["keys"] == ["opsd_loss", "opsd_valid_tokens"] and len(log["values"]) == 3


def test_pi_only_clip_rejects_a_static_clip(monkeypatch):
    from miles.backends.training_utils import parallel

    monkeypatch.setattr(parallel, "_parallel_state", Namespace(tp=Namespace(rank=0, size=1, group=None)))
    logits, batch, _ = _loss_fixture()
    args = _clip_args(9, 1e-7)
    args.opsd_token_clip = 0.05
    with pytest.raises(ValueError, match="static"):
        opsd_loss_function(args, batch, logits)
