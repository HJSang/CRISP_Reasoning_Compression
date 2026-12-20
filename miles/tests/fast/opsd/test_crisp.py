"""CRISP recipe: conciseness-instructed teacher prefix, SGLang teacher scoring and refresh, top-k loss, data conversion."""

import asyncio
import json
from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from miles.backends.training_utils.loss.hub.crisp_topk import topk_reverse_kl
from miles.rollout import crisp
from miles.rollout.crisp import encode_conversation, reasoning_mask
from miles.utils.args.custom_function import _compute_config_class
from miles.utils.tracking_utils import opsd_wandb
from miles.utils.types import Sample


def _tokenizer():
    def template(messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking
        return f"<user>{messages[0]['content']}<assistant>"

    # an empty name_or_path is a checkpoint without a DeepSeek config, so the tokenizer's own template renders
    return SimpleNamespace(
        apply_chat_template=template, encode=lambda text, *, add_special_tokens: list(text.encode()), name_or_path=""
    )


def test_prompts_are_templated_verbatim_in_thinking_mode():
    assert bytes(encode_conversation(_tokenizer(), "What is 2+2?")).decode() == "<user>What is 2+2?<assistant>"


def test_logged_conversations_render_with_their_tools_and_mask_the_loss_to_the_reasoning_span():
    calls = []

    def template(messages, *, tokenize, add_generation_prompt, enable_thinking, tools=None):
        calls.append((len(messages), tools))
        return "|".join(message["content"] for message in messages)

    tokenizer = SimpleNamespace(
        apply_chat_template=template, encode=lambda text, *, add_special_tokens: list(text.encode()), name_or_path=""
    )
    history = [{"role": "system", "content": "S"}, {"role": "user", "content": "fix the bug"}]
    teacher = [{"role": "system", "content": "S brief"}, {"role": "user", "content": "fix the bug"}]
    tools = [{"type": "function"}]
    assert bytes(encode_conversation(tokenizer, history, tools)).decode() == "S|fix the bug"
    assert bytes(encode_conversation(tokenizer, teacher, tools)).decode() == "S brief|fix the bug"
    assert calls == [(2, [{"type": "function"}]), (2, [{"type": "function"}])]
    assert reasoning_mask([5, 6, 9, 7, 8], close_id=9) == [1, 1, 1, 0, 0]
    assert reasoning_mask([5, 6, 7], close_id=9) == [1, 1, 1]  # Truncated while still thinking.


def test_next_turn_sampling_keeps_the_history_and_gives_only_the_teacher_the_instruction():
    pytest.importorskip("datasets")
    pytest.importorskip("transformers")
    import random

    from tools.opsd.prepare_crisp_mix import AGENT_INSTRUCTION, next_turn_sample

    messages = [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "Fix the failing test."},
        {"role": "assistant", "content": "Look first.", "name": None,
         "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": "{\"cmd\": \"ls\"}"}}]},
        {"role": "tool", "content": "a.py", "tool_call_id": "1"},
        {"role": "assistant", "content": "Done."},
    ]
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda rendered, *, tools, tokenize, add_generation_prompt: "".join(
            message["content"] for message in rendered),
        encode=lambda text, *, add_special_tokens: list(text),
    )
    sample = next_turn_sample(messages, [{"type": "function"}], domain="swe", rng=random.Random(0), tokenizer=tokenizer,
                              max_prompt_tokens=10_000)
    prompt, teacher = sample["problem"], sample["metadata"]["teacher_prompt"]
    assert prompt[-1]["role"] in ("user", "tool") and len(prompt) in (2, 4)  # Ends just before an assistant turn.
    assert teacher[0]["content"] == "You are an agent.\n\n" + AGENT_INSTRUCTION and teacher[1:] == prompt[1:]
    assert prompt[0]["content"] == "You are an agent." and sample["metadata"]["reasoning_only"]
    if len(prompt) == 4:
        assert prompt[2]["tool_calls"][0]["function"]["arguments"] == {"cmd": "ls"} and "name" not in prompt[2]
    # A budget below the teacher prompt drops the trajectory instead of truncating its history.
    assert next_turn_sample(messages, None, domain="swe", rng=random.Random(0), tokenizer=tokenizer,
                            max_prompt_tokens=10) is None


def _args(**overrides):
    defaults = dict(rm_url="http://teacher:1/generate", use_opd=False, opd_log_prob_top_k=2,
                    opd_top_k_strategy="only-student", reward_key=None, rm_type=None, custom_rm_path="crisp",
                    advantage_estimator="grpo", rewards_normalization=True, grpo_std_normalization=True,
                    n_samples_per_prompt=1, sglang_router_request_timeout_secs=None, length_penalty_coeff=0.0,
                    opd_teacher_urls=None, crisp_teacher_url="http://teacher:1", crisp_teacher_adapter_dir="",
                    crisp_kl_pass_rate_weight=False)
    return Namespace(**(defaults | overrides))


def _teacher_reply(payload):
    # SGLang's first input position is a placeholder; then one entry per input token: [log-prob, id, text].
    positions = range(1, len(payload["input_ids"]))
    return {"meta_info": {
        "input_token_logprobs": [[None, 0, None]] + [[-0.1 * i, i, None] for i in positions],
        "input_top_logprobs": [None] + [[[-0.5, 10 + i, None], [-1.5, 20 + i, None]] for i in positions],
    }}


@pytest.fixture
def teacher_requests(monkeypatch):
    requests = []

    async def post_json(url, payload, timeout_secs=None):
        requests.append((url, payload))
        return _teacher_reply(payload)

    monkeypatch.setattr(crisp.opd, "_post_json", post_json)
    return requests


def test_teacher_returns_its_top_k_for_the_student_response_after_the_teacher_prefix(teacher_requests):
    sample = Sample(group_index=0, index=0, tokens=[1, 2, 7, 8], response_length=2, metadata={crisp._TEACHER_PROMPT_IDS: [1, 5, 5, 2]})
    sample.reward = asyncio.run(crisp.reward_func(_args(), sample))
    (url, payload), = teacher_requests
    assert (url, payload["input_ids"], payload["top_logprobs_num"]) == ("http://teacher:1/generate", [1, 5, 5, 2, 7, 8], 2)
    assert sample.tokens == [1, 2, 7, 8]  # The student sequence still trains.
    assert crisp.post_process_rewards(_args(), [sample]) == ([0.0], [0.0])
    assert sample.teacher_topk_token_ids.tolist() == [[14, 24], [15, 25]]
    assert sample.teacher_topk_log_probs.tolist() == [[-0.5, -1.5], [-0.5, -1.5]]
    assert (sample.teacher_topk_token_ids.dtype, sample.teacher_topk_log_probs.dtype) == (np.int32, np.float32)
    assert sample.reward == 0.0


def test_grpo_mode_grades_each_response_and_normalizes_rewards_within_the_prompt_group(teacher_requests, monkeypatch):
    graded_with = []

    async def rule_based(args, sample):
        graded_with.append(args.custom_rm_path)
        return {"score": 1.0 if sample.response == "right" else -1.0}

    monkeypatch.setattr(crisp, "async_rm", rule_based)
    args = _args(rm_type="dapo")
    samples = [Sample(group_index=0, index=i, tokens=[1, 2, 7, 8], response_length=2, metadata={crisp._TEACHER_PROMPT_IDS: [1, 5]},
                      response=response) for i, response in enumerate(["right", "wrong"])]
    for sample in samples:
        sample.reward = asyncio.run(crisp.reward_func(args, sample))
    assert graded_with == [None, None]  # The grader call cannot resolve back to this reward function.
    raw, normalized = crisp.post_process_rewards(args, samples)
    assert raw == [1.0, -1.0]
    assert [round(float(value), 3) for value in normalized] == [0.707, -0.707]  # (r - mean) / std within the group
    assert samples[0].teacher_topk_token_ids.shape == (2, 2)


def test_pass_rate_weight_gives_each_response_its_prompt_groups_pass_rate(teacher_requests, monkeypatch):
    async def rule_based(args, sample):
        return {"score": 1.0 if sample.response == "right" else -1.0}

    monkeypatch.setattr(crisp, "async_rm", rule_based)
    args = _args(rm_type="dapo", crisp_kl_pass_rate_weight=True, n_samples_per_prompt=2)
    responses = [(0, "right"), (0, "wrong"), (1, "wrong"), (1, "wrong")]
    samples = [Sample(group_index=g, index=i, tokens=[1, 2, 7, 8], response_length=2, metadata={crisp._TEACHER_PROMPT_IDS: [1, 5]},
                      response=r) for i, (g, r) in enumerate(responses)]
    for sample in samples:
        sample.reward = asyncio.run(crisp.reward_func(args, sample))
    crisp.post_process_rewards(args, samples)
    assert [s.crisp_kl_weight.tolist() for s in samples] == [[0.5], [0.5], [0.0], [0.0]]
    with pytest.raises(ValueError, match="needs graded responses"):
        crisp.post_process_rewards(_args(crisp_kl_pass_rate_weight=True), [samples[0]])


def test_post_process_hook_config_carries_the_pass_rate_flag():
    # each hook is called with only its own flags; a flag declared only on reward_func silently read as off
    config_class = _compute_config_class(crisp.post_process_rewards, path="miles.rollout.crisp.post_process_rewards")
    assert "crisp_kl_pass_rate_weight" in config_class.model_fields


def test_topk_loss_scales_each_responses_reverse_kl_by_its_weight(monkeypatch):
    from miles.backends.training_utils.loss.hub import crisp_topk

    kl = [torch.tensor([1.0, 3.0]), torch.tensor([2.0])]

    class Layout:  # two responses; the reduction is the sum of per-response token means
        def map_logit_rows(self, logits, fn, side=None):
            return {"reverse_kl": torch.cat(kl)}

        def rows_at_positions(self, side):
            return torch.cat([side(i, torch.arange(len(k))) for i, k in enumerate(kl)])

        def sum_of_sample_mean(self, rows):
            return sum(part.mean() for part in rows.split([len(k) for k in kl]))

    monkeypatch.setattr(crisp_topk, "response_layout", lambda *_: Layout())
    monkeypatch.setattr(crisp_topk, "get_parallel_state", lambda: SimpleNamespace(tp=SimpleNamespace(rank=0, size=1)))
    batch = {"teacher_topk_token_ids": None, "teacher_topk_log_probs": None}
    loss, log = crisp_topk.crisp_topk_loss_function(Namespace(), batch, torch.zeros(3, 4), None)
    assert loss.item() == 4.0 and set(log) == {"opsd_reverse_kl"}
    batch["crisp_kl_weights"] = [np.array([0.5], dtype=np.float32), np.array([0.0], dtype=np.float32)]
    loss, log = crisp_topk.crisp_topk_loss_function(Namespace(), batch, torch.zeros(3, 4), None)
    assert loss.item() == 1.0 and log["opsd_reverse_kl"].item() == 4.0  # 0.5 * mean(1, 3) + 0 * 2


def test_grpo_loss_adds_the_weighted_reverse_kl_to_the_policy_loss(monkeypatch):
    from miles.backends.training_utils.loss.hub import crisp_topk

    monkeypatch.setattr(crisp_topk, "policy_loss_function", lambda *_: (torch.tensor(2.0), {"pg_loss": torch.tensor(2.0)}))
    monkeypatch.setattr(crisp_topk, "crisp_topk_loss_function",
                        lambda *_: (torch.tensor(0.5), {"opsd_reverse_kl": torch.tensor(0.5)}))
    loss, log = crisp_topk.crisp_grpo_loss_function(Namespace(opd_kl_coef=4.0), {}, None, None)
    assert loss.item() == 4.0 and set(log) == {"pg_loss", "opsd_reverse_kl"}


def _launch(monkeypatch, **config):
    from scripts.run_crisp import ScriptArgs, execute

    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    calls = []
    backend = SimpleNamespace(execute_train=lambda **kw: calls.append(kw), exec_command_cpu=calls.append)
    monkeypatch.setattr(ScriptArgs, "create_backend", lambda _: backend)
    execute(ScriptArgs(run_id="cell", **config))
    if calls[0]["before_ray_job_submit"] is not None:
        calls[0]["before_ray_job_submit"]()
    return calls[0]["train_args"], (calls[1] if len(calls) > 1 else None)


def test_launcher_defaults_to_lora_with_engine_teacher_and_supports_full_mode(monkeypatch):
    from scripts.run_crisp import ScriptArgs

    with pytest.raises(ValueError, match="positive --lora-rank"):
        ScriptArgs(lora_rank=0)
    lora_args, teacher_command = _launch(monkeypatch)
    assert teacher_command is None  # rollout engines themselves score as the teacher under LoRA
    for expected in (
        "--lora-rank 16 --lora-alpha 32 --lora-dropout 0.0 ",
        '--target-modules "all-linear" --no-gradient-accumulation-fusion --lora-base-cpu-backup ',
        "--save /root/shared_data/cell/checkpoints --save-interval 50 ",
        "--crisp-teacher-adapter-dir /root/shared_data/cell/checkpoints ",
        "--sglang-lora-backend triton --sglang-max-lora-rank 16 --sglang-disable-radix-cache ",
        "--lr 5e-06 ",
        "--calculate-per-token-loss ",
    ):
        assert expected in lora_args
    for absent in ("--rm-url", "--save-hf", "refresh_teacher"):
        assert absent not in lora_args

    frozen_lora, frozen_teacher = _launch(monkeypatch, refresh_teacher=False)
    assert frozen_teacher is None and "--crisp-teacher-adapter-dir" not in frozen_lora

    full_args, full_teacher = _launch(monkeypatch, train_mode="full")
    assert full_teacher is not None and "--disable-radix-cache " in full_teacher
    assert "--lr 1e-06 " in full_args and "--lora-rank" not in full_args
    assert "refresh_teacher --crisp-teacher-url http://127.0.0.1:13141 " in full_args


def test_launcher_serves_a_stronger_teacher_only_without_refresh(monkeypatch):
    from scripts.run_crisp import ScriptArgs

    with pytest.raises(ValueError, match="cannot load student checkpoints"):
        ScriptArgs(teacher_model_name="Qwen3-14B")
    train_args, teacher_command = _launch(monkeypatch, teacher_model_name="Qwen3-14B", refresh_teacher=False)
    assert teacher_command is not None
    assert "--model-path /root/models/Qwen3-14B " in teacher_command
    assert "--disable-radix-cache " in teacher_command
    assert "--hf-checkpoint /root/models/Qwen3-8B " in train_args and "--lora-rank 16 " in train_args
    assert "--rm-url http://127.0.0.1:13141/generate " in train_args and "refresh_teacher" not in train_args


def test_launcher_grpo_recipe_groups_prompts_grades_them_and_keeps_the_teacher_signal(monkeypatch):
    from scripts.run_crisp import ScriptArgs

    with pytest.raises(ValueError, match="whole prompt groups"):
        ScriptArgs(grpo_group_size=5)
    train_args, teacher_command = _launch(monkeypatch, grpo_group_size=4, recompute=True, response_length=16384,
                                          sequence_length=18432, max_tokens_per_gpu=18432)
    assert teacher_command is None
    assert "--sglang-disable-radix-cache " in train_args
    for expected in ("--rollout-batch-size 8 --n-samples-per-prompt 4 ", "crisp_grpo_loss_function ",
                     "--rm-type dual_path_math --label-key label ", "--calculate-per-token-loss ",
                     "--opd-log-prob-top-k 128 --opd-kl-coef 1.0 ", "--lora-rank 16 ",
                     "--recompute-granularity full ", "--rollout-max-response-len 16384 "):
        assert expected in train_args
    assert "--disable-compute-advantages-and-returns" not in train_args
    assert "--crisp-kl-pass-rate-weight" not in train_args
    with pytest.raises(ValueError, match="needs graded prompt groups"):
        ScriptArgs(kl_pass_rate_weight=True)
    weighted, _ = _launch(monkeypatch, grpo_group_size=4, kl_pass_rate_weight=True)
    assert "--opd-kl-coef 1.0 --crisp-kl-pass-rate-weight " in weighted
    plain, plain_teacher = _launch(monkeypatch)
    assert plain_teacher is None
    assert "--sglang-disable-radix-cache " in plain
    assert "--calculate-per-token-loss " in plain
    assert "--disable-compute-advantages-and-returns" in plain and "--rm-type" not in plain
    assert "--crisp-teacher-adapter-dir /root/shared_data/cell/checkpoints " in plain
    assert "--custom-generate-function-path miles.rollout.crisp.generate " in plain
    per_sample, _ = _launch(monkeypatch, calculate_per_token_loss=False)
    assert "--calculate-per-token-loss" not in per_sample


def test_sampled_token_mode_stores_teacher_log_probs_through_miles_opd(teacher_requests):
    args = _args(use_opd=True, opd_log_prob_top_k=0)
    sample = Sample(tokens=[1, 2, 7, 8], response_length=2, metadata={crisp._TEACHER_PROMPT_IDS: [1, 5, 5, 2]})
    sample.reward = asyncio.run(crisp.reward_func(args, sample))
    assert teacher_requests[0][1]["input_ids"] == [1, 5, 5, 2, 7, 8]
    crisp.post_process_rewards(args, [sample])
    assert sample.teacher_log_probs.tolist() == pytest.approx([-0.4, -0.5])


@pytest.mark.parametrize("sample,args,match", [
    (Sample(tokens=[1, 7], response_length=1), _args(), "teacher prefix"),
    (Sample(tokens=[1, 7], response_length=1, metadata={crisp._TEACHER_PROMPT_IDS: [1, 5]}), _args(opd_log_prob_top_k=0), "positive"),
    (Sample(tokens=[1, 7], response_length=1, metadata={crisp._TEACHER_PROMPT_IDS: [1, 5]}), _args(use_opd=True), "sampled-token only"),
])
def test_scoring_rejects_inconsistent_recipes(sample, args, match):
    with pytest.raises(ValueError, match=match):
        asyncio.run(crisp.reward_func(args, sample))


def _full_reverse_kl(logits, teacher_logits):
    log_p, log_q = logits.log_softmax(-1), teacher_logits.log_softmax(-1)
    return (log_p.exp() * (log_p - log_q)).sum(-1)


def test_top_k_loss_is_the_exact_reverse_kl_once_k_covers_the_vocabulary():
    torch.manual_seed(0)
    logits = torch.randn(5, 11, dtype=torch.float64, requires_grad=True)
    teacher = torch.randn(5, 11, dtype=torch.float64)
    log_q, ids = teacher.log_softmax(-1).sort(-1, descending=True)
    loss = topk_reverse_kl(logits, ids, log_q, vocab_size=11)
    torch.testing.assert_close(loss, _full_reverse_kl(logits, teacher))
    expected, = torch.autograd.grad(_full_reverse_kl(logits, teacher).sum(), logits)
    actual, = torch.autograd.grad(loss.sum(), logits)
    torch.testing.assert_close(actual, expected)


def test_top_k_loss_buckets_the_rest_of_the_vocabulary_and_lower_bounds_the_full_kl():
    torch.manual_seed(1)
    logits = torch.randn(6, 50, dtype=torch.float64, requires_grad=True)
    teacher = torch.randn(6, 50, dtype=torch.float64) * 3
    log_q, ids = teacher.log_softmax(-1).topk(8, dim=-1)
    loss = topk_reverse_kl(logits, ids, log_q, vocab_size=50)
    # Reference: KL between the coarse-grained distributions {8 teacher tokens, everything else}.
    p, q = logits.softmax(-1), teacher.softmax(-1)
    kept = torch.zeros(6, 50, dtype=torch.bool).scatter(-1, ids, True)
    coarse = (p * (p.log() - q.log()) * kept).sum(-1)
    rest_p, rest_q = (p * ~kept).sum(-1), (q * ~kept).sum(-1)
    torch.testing.assert_close(loss, coarse + rest_p * (rest_p.log() - rest_q.log()))
    assert (loss <= _full_reverse_kl(logits, teacher) + 1e-12).all() and (loss >= -1e-12).all()
    # Identical distributions give zero loss and zero gradient.
    same_log_q, same_ids = logits.detach().log_softmax(-1).topk(8, dim=-1)
    zero = topk_reverse_kl(logits, same_ids, same_log_q, vocab_size=50)
    torch.testing.assert_close(zero, torch.zeros_like(zero), atol=1e-12, rtol=0)
    gradient, = torch.autograd.grad(zero.sum(), logits)
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=1e-12, rtol=0)


def test_refresh_loads_the_exported_student_into_the_teacher_server(monkeypatch):
    calls = []

    class _Response:
        def __init__(self, body):
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps(self._body).encode()

    def urlopen(request, timeout):
        calls.append((request.full_url, json.loads(request.data)))
        return _Response({"success": len(calls) == 1})

    monkeypatch.setattr(crisp.urllib.request, "urlopen", urlopen)
    crisp.refresh_teacher(_args(), 49, None, "/runs/hf/step_49")
    assert calls == [("http://teacher:1/update_weights_from_disk", {"model_path": "/runs/hf/step_49"})]
    with pytest.raises(RuntimeError, match="rejected"):
        crisp.refresh_teacher(_args(), 99, None, "/runs/hf/step_99")
    with pytest.raises(ValueError, match="HF export"):
        crisp.refresh_teacher(_args(), 99, None, None)


def test_tracking_names_a_crisp_run_from_its_neutral_identifier_only():
    name = opsd_wandb.run_name("crisp-qwen3-8b-v1-top128-tu5-s1234-r1", seed=1234)
    assert name == ("CRISP qwen3-8b | concise-instruction teacher v1 | SGLang teacher top128 reverse KL"
                    " | teacher refresh every 5 | seed 1234 | attempt 1")
    variant = opsd_wandb.run_name("crisp-qwen3-8b-v2-top128-tqwen3-14b-grpo4-tu0-s1234-r1", seed=1234)
    assert variant == ("CRISP qwen3-8b | concise-instruction teacher v2 (qwen3-14b) | SGLang teacher top128 reverse KL"
                       " + GRPO x4 | frozen teacher | seed 1234 | attempt 1")
    for group, seed in [("crisp-private-host-s1234-r1", 1234), ("crisp-qwen3-8b-v1-top128-tu5-s1234-r1", 7)]:
        with pytest.raises(ValueError, match="CRISP run name"):
            opsd_wandb.run_name(group, seed=seed)
    # Only approved numeric recipe fields are uploaded; paths and other launch arguments never are.
    assert opsd_wandb.config({"opd_log_prob_top_k": 128, "hf_checkpoint": "/private/path", "lr": None}) == {
        "opd_log_prob_top_k": 128.0
    }
    assert opsd_wandb.metrics({"train/opsd_reverse_kl": 0.5, "rollout/response": "raw text"}) == {
        "train/opsd_reverse_kl": 0.5
    }


def test_evaluation_uses_the_student_prompt_and_weights_problems_equally():
    pytest.importorskip("aiohttp")
    pytest.importorskip("transformers")
    from tools.opsd.evaluate_crisp import build_prompts, summarize

    render = lambda messages, *, tokenize, add_generation_prompt: f"<user>{messages[0]['content']}<assistant>"  # noqa: E731
    prompts = build_prompts([{"problem": "2+2?"}], SimpleNamespace(apply_chat_template=render), {"prefix": "Solve. "})
    assert prompts == ["<user>Solve. 2+2?<assistant>"]
    responses = [[("a", 100, "stop"), ("b", 300, "length")], [("c", 10, "stop"), ("d", 30, "stop")]]
    assert summarize(responses, [1.0, 0.0, 1.0, 1.0]) == {
        "problems": 2, "samples_per_problem": 2, "accuracy_mean_at_k": 0.75, "accuracy_ci95": [0.5, 1.0],
        "mean_response_tokens": 110, "length_capped_fraction": 0.25,
    }


def test_conversion_keeps_both_messages_and_drops_overlong_teacher_prompts():
    pd = pytest.importorskip("pandas")
    pytest.importorskip("transformers")
    from tools.opsd.prepare_crisp import convert

    frame = pd.DataFrame({
        "problem": ["Step by step. Q1", "Step by step. Q2"],
        "answer": ["4", "5"],
        "metadata": [json.dumps({"question": "Q1"}), json.dumps({"question": "Q2 " * 50})],
        "concise_instruction": ["Concise. ", "Concise. "],
    })
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda messages, *, tokenize, add_generation_prompt: messages[0]["content"],
        encode=lambda text, *, add_special_tokens: list(text),
    )
    assert convert(frame, tokenizer=tokenizer, max_prompt_tokens=32) == [
        {"problem": "Step by step. Q1", "label": "4", "metadata": {"teacher_prompt": "Concise. Q1", "answer": "4"}}
    ]


def test_generate_samples_from_the_plain_prompt_and_carries_the_teacher_prefix_to_scoring(monkeypatch):
    requests = []

    async def post(url, payload, headers=None):
        requests.append((url, payload["input_ids"]))
        return {}

    async def update(args, sample, *, payload, output, tokenizer):
        sample.tokens, sample.response_length = [*payload["input_ids"], 5, 9, 7], 3

    monkeypatch.setattr(crisp, "post", post)
    monkeypatch.setattr(crisp, "update_sample_from_response", update)
    monkeypatch.setattr(crisp, "compute_routing_headers", lambda args, sample: {})
    monkeypatch.setattr(
        crisp, "compute_request_payload",
        lambda args, *, input_ids, sampling_params, evaluation: ({"input_ids": input_ids}, None),
    )
    tokenizer = _tokenizer()
    tokenizer.convert_tokens_to_ids = lambda token: 9
    args = Namespace(sglang_router_ip="router", sglang_router_port=1)
    sample = Sample(prompt="Q", metadata={"teacher_prompt": "Be brief. Q", "reasoning_only": True})
    request = SimpleNamespace(
        args=args, state=SimpleNamespace(tokenizer=tokenizer), sample=sample, sampling_params={}, evaluation=False
    )
    asyncio.run(crisp.generate(request))
    assert requests == [("http://router:1/generate", list(b"<user>Q<assistant>"))]
    assert sample.metadata[crisp._TEACHER_PROMPT_IDS] == list(b"<user>Be brief. Q<assistant>")
    assert sample.loss_mask == [1, 1, 0]  # Only the reasoning span, through the end-of-thinking token, is trained.
    assert sample.reward is None  # Left for the teacher reward function.
    with pytest.raises(ValueError, match="teacher_prompt"):
        asyncio.run(crisp.generate(SimpleNamespace(
            args=args, state=SimpleNamespace(tokenizer=tokenizer), sample=Sample(prompt="Q", metadata={"teacher_prompt": ""}),
            sampling_params={}, evaluation=False,
        )))


def _episode_tokenizer():
    def template(messages, *, tokenize, add_generation_prompt, enable_thinking):
        return "".join(f"<{message['role']}>{message['content']}" for message in messages) + "<assistant>"

    return SimpleNamespace(
        apply_chat_template=template,
        encode=lambda text, *, add_special_tokens: list(text.encode()),
        convert_tokens_to_ids=lambda token: 9,
        name_or_path="",
    )


def test_episode_teacher_prefix_is_the_first_prompt_with_the_instruction_and_masks_each_turn_to_its_reasoning():
    tokenizer = _episode_tokenizer()
    first = [{"role": "user", "content": "task"}]
    prompt = list(b"<user>task<assistant>")
    # Two assistant turns (think, close token 9, action) around one environment turn that is not trained.
    response, loss_mask = [5, 9, 7, 70, 71, 6, 6, 9, 8], [1, 1, 1, 0, 0, 1, 1, 1, 1]
    sample = Sample(tokens=[*prompt, *response], response_length=len(response), loss_mask=list(loss_mask),
                    metadata={"teacher_instruction": "Be brief.", "reasoning_only": True})
    crisp._attach_episode_teacher_prefix(sample, tokenizer)
    assert bytes(sample.metadata[crisp._TEACHER_PROMPT_IDS]).decode() == "<system>Be brief.<user>task<assistant>"
    assert sample.loss_mask == [1, 1, 0, 0, 0, 1, 1, 1, 0]
    assert reasoning_mask(response, close_id=9, loss_mask=[1] * 9) == [1, 1, 0, 0, 0, 0, 0, 0, 0]  # One span.
    # A system message is extended, not duplicated.
    assert crisp.with_instruction([{"role": "system", "content": "S"}, *first], "Be brief.")[0]["content"] == "S\n\nBe brief."
    # Prompts the insertion cannot be trusted on are refused, not scored against a guessed teacher prefix.
    with pytest.raises(ValueError, match="cannot place"):
        crisp.insert_system_instruction(tokenizer, [1, 2, 3], "Be brief.")
    with pytest.raises(ValueError, match="already has a system message"):
        crisp.insert_system_instruction(tokenizer, list(b"<system>S<user>task<assistant>"), "Be brief.")


def test_an_episode_keeps_its_own_verdict_as_the_task_reward(teacher_requests):
    sample = Sample(group_index=0, index=0, tokens=[1, 2, 7, 8], response_length=2,
                    metadata={crisp._TEACHER_PROMPT_IDS: [1, 5], "reward": 1.0})
    sample.reward = asyncio.run(crisp.reward_func(_args(rewards_normalization=False), sample))
    assert crisp.post_process_rewards(_args(rewards_normalization=False), [sample])[0] == [1.0]


def test_rest_mass_gradient_matches_autograd_through_the_explicit_sum():
    from miles.backends.training_utils.loss.hub.crisp_topk import _MassOutside

    torch.manual_seed(2)
    log_p = torch.randn(4, 9, dtype=torch.float64).log_softmax(-1).requires_grad_()
    # Row 0 names no column at all (index 9 is the width), as a rank holding none of the teacher's tokens does.
    columns = torch.tensor([[9, 9], [0, 3], [8, 9], [2, 2]])
    kept = torch.ones(4, 10, dtype=torch.bool).scatter(-1, columns, False)[:, :9]
    torch.testing.assert_close(_MassOutside.apply(log_p, columns), (log_p.exp() * kept).sum(-1))
    assert torch.autograd.gradcheck(lambda x: _MassOutside.apply(x, columns), (log_p,))


def test_lora_launcher_crisp_mode_swaps_grpo_for_the_engine_teacher_recipe(monkeypatch):
    from scripts import run_glm5_3_flash_lora as lora

    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    calls = []
    monkeypatch.setattr(lora.ScriptArgs, "create_backend", lambda _: SimpleNamespace(execute_train=lambda **kw: calls.append(kw)))
    lora._train(lora.ScriptArgs(model_name="GLM-5.3-Flash", crisp_data="/data/math.jsonl", num_rollout=100))
    train_args = calls[0]["train_args"]
    for expected in ("--prompt-data /data/math.jsonl --input-key problem ", "miles.rollout.crisp.generate ",
                     "miles.rollout.crisp.reward_func ", "crisp_topk_loss_function ", "--calculate-per-token-loss ",
                     "--opd-log-prob-top-k 128 ", "--rollout-batch-size 32 --n-samples-per-prompt 1 ",
                     "--global-batch-size 32 ", "--lora-rank 16 "):
        assert expected in train_args
    # The launcher's own chat templating and grader are gone, and no teacher server is named: the engines score.
    for absent in ("--apply-chat-template", "--rm-type", "--rm-url", "--advantage-estimator"):
        assert absent not in train_args


def test_teacher_scoring_falls_back_to_the_rollout_engines_without_a_teacher_server(teacher_requests):
    sample = Sample(tokens=[1, 2, 7, 8], response_length=2, metadata={crisp._TEACHER_PROMPT_IDS: [1, 5]})
    asyncio.run(crisp.reward_func(_args(rm_url=None, sglang_router_ip="10.0.0.1", sglang_router_port=3000), sample))
    assert teacher_requests[0][0] == "http://10.0.0.1:3000/generate"


def _save_adapter(save_dir, iteration, *, complete=True):
    adapter = save_dir / f"iter_{iteration:07d}" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    if complete:
        (adapter / "adapter_model.safetensors").write_bytes(b"")
    return str(adapter)


@pytest.fixture
def engine_requests(monkeypatch):
    """Teacher scoring and adapter loads against two engines behind the router, from a fresh teacher state."""
    requests, load_ok = [], {"success": True}
    monkeypatch.setattr(crisp, "_lora_teacher", {"iteration": None, "loop": None, "lock": None})

    async def worker_urls(args):
        return ["http://engine-0:1", "http://engine-1:1"]

    async def post_json(url, payload, timeout_secs=None):
        requests.append((url, payload))
        return dict(load_ok) if url.endswith("/load_lora_adapter") else _teacher_reply(payload)

    monkeypatch.setattr(crisp, "get_worker_urls", worker_urls)
    monkeypatch.setattr(crisp.opd, "_post_json", post_json)
    return requests, load_ok


def test_lora_teacher_scores_with_the_newest_saved_adapter_loaded_once_into_every_engine(engine_requests, tmp_path):
    requests, _ = engine_requests
    args = _args(rm_url=None, sglang_router_ip="router", sglang_router_port=2, crisp_teacher_adapter_dir=str(tmp_path))

    def score():
        requests.clear()
        sample = Sample(tokens=[1, 2, 7, 8], response_length=2, metadata={crisp._TEACHER_PROMPT_IDS: [1, 5]})
        asyncio.run(crisp.reward_func(args, sample))  # a new event loop each time, as across rollouts
        loads = [(url, payload) for url, payload in requests if url.endswith("/load_lora_adapter")]
        (_, scored), = [(url, payload) for url, payload in requests if url == "http://router:2/generate"]
        return loads, scored.get("lora_path")

    # Before the first save the teacher is the frozen base, which is also the step-0 student.
    assert score() == ([], None)
    first = _save_adapter(tmp_path, 49)
    loads, adapter = score()
    assert adapter == crisp.TEACHER_ADAPTER_NAME
    assert loads == [(f"http://engine-{i}:1/load_lora_adapter",
                      {"lora_name": crisp.TEACHER_ADAPTER_NAME, "lora_path": first, "upsert": True}) for i in (0, 1)]
    assert score() == ([], crisp.TEACHER_ADAPTER_NAME)  # already loaded
    # A save whose PEFT export is still being written is not loaded yet.
    _save_adapter(tmp_path, 99, complete=False)
    assert score() == ([], crisp.TEACHER_ADAPTER_NAME)
    (tmp_path / "iter_0000099" / "adapter" / "adapter_model.safetensors").write_bytes(b"")
    loads, _ = score()
    assert [payload["lora_path"] for _, payload in loads] == [str(tmp_path / "iter_0000099" / "adapter")] * 2


def test_lora_teacher_refresh_stops_the_run_when_an_engine_rejects_the_adapter(engine_requests, tmp_path):
    _, load_ok = engine_requests
    load_ok["success"] = False
    _save_adapter(tmp_path, 49)
    args = _args(rm_url=None, sglang_router_ip="router", sglang_router_port=2, crisp_teacher_adapter_dir=str(tmp_path))
    sample = Sample(tokens=[1, 2, 7, 8], response_length=2, metadata={crisp._TEACHER_PROMPT_IDS: [1, 5]})
    with pytest.raises(RuntimeError, match="rejected the CRISP teacher adapter"):
        asyncio.run(crisp.reward_func(args, sample))
    with pytest.raises(ValueError, match="--rm-url"):
        asyncio.run(crisp.reward_func(_args(crisp_teacher_adapter_dir=str(tmp_path)), sample))


def test_lora_launchers_refresh_the_teacher_from_the_adapter_saved_every_interval(monkeypatch):
    from scripts import run_glm5_3_flash_lora as lora

    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    calls = []
    monkeypatch.setattr(lora.ScriptArgs, "create_backend", lambda _: SimpleNamespace(execute_train=lambda **kw: calls.append(kw)))
    lora._train(lora.ScriptArgs(model_name="GLM-5.3-Flash", crisp_data="/data/math.jsonl", run_id="r",
                                skip_saving=False, crisp_teacher_update_interval=50))
    lora._train(lora.ScriptArgs(model_name="GLM-5.3-Flash", crisp_data="/data/math.jsonl", run_id="r"))
    refreshed, frozen = (call["train_args"] for call in calls)
    assert "--save /root/shared_data/r/checkpoints --save-interval 50 " in refreshed
    assert "--crisp-teacher-adapter-dir /root/shared_data/r/checkpoints " in refreshed
    assert "--crisp-teacher-adapter-dir" not in frozen
    with pytest.raises(ValueError, match="--no-skip-saving"):
        lora.ScriptArgs(model_name="GLM-5.3-Flash", crisp_data="/data/math.jsonl", crisp_teacher_update_interval=50)


def test_dual_path_math_grades_both_answer_line_and_boxed_equivalently():
    pytest.importorskip("math_verify")
    from miles.rollout.rm_hub import async_rm
    from miles.rollout.rm_hub.dual_path_math import dual_path_score

    assert dual_path_score("work...\nAnswer: 3816", "3816") == 1.0
    assert dual_path_score("<think>work</think>\n\nTherefore \\boxed{3816}.", "3816") == 1.0
    assert dual_path_score("Final: \\boxed{\\frac{1}{2}}", "0.5") == 1.0
    assert dual_path_score("<think>work</think>\n\n\\boxed{3815}", "3816") == 0.0
    assert dual_path_score("truncated before any answer", "3816") == 0.0

    rm_args = Namespace(custom_rm_path=None, rm_type="dual_path_math")
    sample = Sample(response="<think>ok</think>\n\\boxed{42}", label="42")
    assert asyncio.run(async_rm(rm_args, sample)) == 1.0
    wrong = Sample(response="<think>ok</think>\n\\boxed{41}", label="42")
    assert asyncio.run(async_rm(rm_args, wrong)) == 0.0


def test_per_token_loss_gives_equal_token_weight_across_short_and_long_responses(monkeypatch):
    from miles.backends.training_utils.data import context_parallel

    monkeypatch.setattr(
        context_parallel,
        "get_parallel_state",
        lambda: SimpleNamespace(cp=SimpleNamespace(size=1)),
    )
    short_and_long = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0], requires_grad=True)  # lengths 1 and 4
    masks = [torch.ones(1), torch.ones(4)]
    per_sample = context_parallel.get_sum_of_sample_mean([2, 5], [1, 4], masks, calculate_per_token_loss=False)
    per_token = context_parallel.get_sum_of_sample_mean([2, 5], [1, 4], masks, calculate_per_token_loss=True)

    (g_sample,) = torch.autograd.grad(per_sample(short_and_long), short_and_long)
    (g_token,) = torch.autograd.grad(per_token(short_and_long), short_and_long)
    assert g_sample.tolist() == pytest.approx([1.0, 0.25, 0.25, 0.25, 0.25])  # 4x short-trace bias
    assert g_token.tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0, 1.0])  # unbiased per-token weight


def test_late_anchor_ramps_down_compression_on_long_positions(monkeypatch):
    from miles.backends.training_utils.loss.hub import crisp_topk

    kl = [torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0])]

    class Layout:
        def map_logit_rows(self, logits, fn, side=None):
            return {"reverse_kl": torch.cat(kl)}

        def rows_at_positions(self, side):
            return torch.cat([side(i, torch.arange(len(k))) for i, k in enumerate(kl)])

        def sum_of_sample_mean(self, rows):
            return rows.sum()

    monkeypatch.setattr(crisp_topk, "response_layout", lambda *_: Layout())
    monkeypatch.setattr(crisp_topk, "get_parallel_state", lambda: SimpleNamespace(tp=SimpleNamespace(rank=0, size=1)))
    batch = {"teacher_topk_token_ids": None, "teacher_topk_log_probs": None}
    # pos 0,1 -> 1.0; pos 2 -> 0.5; pos 3,4 -> 0.0  => sum = 2.5
    args = Namespace(crisp_late_anchor_start=1, crisp_late_anchor_end=3)
    loss, log = crisp_topk.crisp_topk_loss_function(args, batch, torch.zeros(5, 4), None)
    assert loss.item() == pytest.approx(2.5) and log["opsd_reverse_kl"].item() == pytest.approx(5.0)
    # Hook config exposes both late-anchor flags.
    cfg = _compute_config_class(
        crisp_topk.crisp_topk_loss_function,
        path="miles.backends.training_utils.loss.hub.crisp_topk.crisp_topk_loss_function",
    )
    assert {"crisp_late_anchor_start", "crisp_late_anchor_end"} <= set(cfg.model_fields)


def test_lora_checkpoint_service_and_s3_upload_wiring(monkeypatch, tmp_path):
    from miles.utils.checkpoint_service.manifest import commit_step, compute_attempt_dir
    from scripts.run_crisp import ScriptArgs

    # Launcher wires checkpoint service + S3 upload + remote resume cleanly under LoRA.
    train_args, teacher_command = _launch(
        monkeypatch,
        save_upload_uri="s3://my-bucket/crisp/run1",
        save_upload_allow_user_credentials=True,
        keep_recent_checkpoints=2,
        lora_adapter_path="s3://my-bucket/crisp/run0",
        load_download_dir="/workspace/ckpt-downloads",
    )
    assert teacher_command is None
    for expected in (
        "--custom-checkpointer-path miles.utils.checkpoint_service.plugin.create_checkpointer ",
        "--save-upload-uri s3://my-bucket/crisp/run1 ",
        "--save-upload-allow-user-credentials ",
        "--keep-recent-checkpoints 2 ",
        "--lora-adapter-path s3://my-bucket/crisp/run0 ",
        "--load-download-dir /workspace/ckpt-downloads ",
    ):
        assert expected in train_args

    with pytest.raises(ValueError, match="post-save hook"):
        ScriptArgs(train_mode="full", refresh_teacher=True, save_upload_uri="s3://b/p")

    # newest_saved_adapter reads only committed steps when _manifests is present.
    attempt = compute_attempt_dir(str(tmp_path), step=49, attempt="run-a1")
    adapter = attempt / "iter_0000049" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"ok")
    (tmp_path / "_manifests").mkdir()
    assert crisp.newest_saved_adapter(str(tmp_path)) is None  # not committed yet
    commit_step(str(tmp_path), step=49, attempt="run-a1", run_uuid="run-a1", parts=["save"], files={"save": []})
    assert crisp.newest_saved_adapter(str(tmp_path)) == (49, str(adapter))
