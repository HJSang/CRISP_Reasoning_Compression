"""The Olmo-3 study recipe is the Qwen3-4B recipe with only the model identity and SGLang model override changed."""

import json
import shlex
from types import SimpleNamespace

import pytest

SQUARE = dict(
    run_id="cell", num_rollout=88, evaluation_queue="/queue", cyclic_teacher_policy="cycle_refresh",
    cyclic_pi_updates=9, cyclic_opd_updates=2, alpha_schedule="per_update", alpha_preset="square",
)


def _launch(monkeypatch, **config):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs, execute

    monkeypatch.setenv("MILES_SCRIPT_EXTERNAL_RAY", "1")
    monkeypatch.setenv("RAY_ADDRESS", "http://127.0.0.1:8265")
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    calls = []
    monkeypatch.setattr(ScriptArgs, "create_backend", lambda _: SimpleNamespace(execute_train=lambda **kw: calls.append(kw)))
    execute(ScriptArgs(**config))
    return calls[0]


def test_square_arm_differs_from_qwen_only_in_model_identity_and_sglang_override(monkeypatch):
    qwen = _launch(monkeypatch, model_name="Qwen3-4B", **SQUARE)
    olmo = _launch(monkeypatch, model_name="Olmo-3-7B-Instruct", **SQUARE)
    assert olmo["megatron_model_type"] == "olmo-3-7b-instruct"
    argv = shlex.split(olmo["train_args"])
    override = argv[argv.index("--sglang-json-model-override-args") + 1]
    assert json.loads(override) == {"architectures": ["Olmo2ForCausalLM"]}
    assert "--sglang-enable-deterministic-inference" in argv and "--megatron-to-hf-mode" in argv
    expected = qwen["train_args"].replace("/Qwen3-4B", "/Olmo-3-7B-Instruct").replace(
        "--sglang-max-running-requests 4 ",
        "--sglang-max-running-requests 4 --sglang-json-model-override-args "
        "'{\"architectures\": [\"Olmo2ForCausalLM\"]}' ",
    )
    assert olmo["train_args"] == expected
    assert {k: v for k, v in olmo.items() if k not in {"train_args", "megatron_model_type"}} == {
        k: v for k, v in qwen.items() if k not in {"train_args", "megatron_model_type"}
    }


@pytest.mark.parametrize("config", [dict(thinking=True), dict(task="code")])
def test_olmo3_rejects_thinking_and_unvalidated_tasks(config):
    from scripts.run_qwen3_4b_opsd_study import ScriptArgs

    with pytest.raises(ValueError):
        ScriptArgs(model_name="Olmo-3-7B-Instruct", **config)
