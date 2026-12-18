"""CRISP: on-policy self-distillation toward a conciseness-instructed teacher on an SGLang server.

The student samples from the unchanged prompt (``generate``). A second SGLang server, the teacher, scores those
response tokens after the same prompt with a conciseness instruction (``reward_func``). Two signals leave that
one request:

- ``--opd-log-prob-top-k K`` with ``--loss-type custom_loss``: the teacher's top-K log-probs per position, for
  the in-trainer reverse KL of ``loss.hub.crisp_topk``.
- ``--use-opd``: the teacher log-prob of each sampled token, handled by ordinary Miles OPD.

With ``--rm-type`` set, the top-K path also grades each response, so a GRPO policy loss on that task reward can
be combined with the reverse KL (``crisp_topk.crisp_grpo_loss_function``). The teacher server may hold a
different, stronger model as long as it shares the student's tokenizer; such a teacher cannot be refreshed.

The teacher becomes progressive by loading each exported student checkpoint into that server
(``refresh_teacher``, a post-save hook).

Without ``--rm-url`` the rollout engines themselves are the teacher. Under LoRA they score with their frozen
base weights (a teacher request names no adapter), which is the original model as teacher at no extra GPUs;
without LoRA they score with the current student. ``--crisp-teacher-adapter-dir`` (the trainer's ``--save``) makes
that LoRA teacher progressive: each newly saved student adapter is loaded into the engines as a second adapter,
and the teacher scores with it from then on.

Data rows: ``prompt`` is a question string or the messages of a logged conversation whose next turn is generated,
and ``metadata.teacher_prompt`` is the same thing with the conciseness instruction. ``metadata.tools`` holds tool
definitions, and ``metadata.reasoning_only`` restricts the loss to the reasoning span of the response.

A row with ``metadata.domain == "terminal"`` is a task for a live multi-turn episode instead: the agent of
``--custom-agent-function-path`` works on it through the session server, and the teacher scores the whole
episode after the same first prompt with ``metadata.teacher_instruction`` inserted as a system message.
"""

import argparse
import asyncio
import copy
import json
import logging
import urllib.request
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np

from miles.ray.rollout.train_data_conversion import _post_process_rewards
from miles.rollout import on_policy_distillation as opd
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_hub import agentic_tool_call
from miles.rollout.generate_utils.generate_endpoint_utils import (
    compute_request_payload,
    compute_routing_headers,
    update_sample_from_response,
)
from miles.rollout.inference_rollout.inference_rollout_train import get_worker_urls
from miles.rollout.reward_shaping import is_correct_reward, reward_group_segments
from miles.rollout.rm_hub import async_rm
from miles.utils.args.utils import config_values
from miles.utils.chat_template_utils import deepseek, template
from miles.utils.http_utils import post
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

# Sample.metadata key that carries the teacher prefix from generation to scoring; removed after scoring.
_TEACHER_PROMPT_IDS = "crisp_teacher_prompt_ids"

# Key under which the task reward rides on the teacher reply until post-processing.
_TASK_REWARD = "crisp_task_reward"

# One reload of a full checkpoint from disk; generous because a timeout aborts the run.
_TEACHER_RELOAD_TIMEOUT_SECS = 1800

# The engines' name for the refreshed LoRA teacher, next to the student's own adapter.
TEACHER_ADAPTER_NAME = "crisp_teacher"

# Iteration of the saved adapter the engines hold as the teacher (None: the frozen base). One rollout process
# scores every sample, so this module state is the single owner; its lock makes concurrent scorers load once.
_lora_teacher: dict[str, Any] = {"iteration": None, "loop": None, "lock": None}


def _lora_teacher_lock() -> asyncio.Lock:
    # a lock binds to the event loop it first waits on, so a new loop gets a new lock
    loop = asyncio.get_running_loop()
    if _lora_teacher["loop"] is not loop:
        _lora_teacher.update(loop=loop, lock=asyncio.Lock())
    return _lora_teacher["lock"]


def encode_conversation(tokenizer, prompt: str | list[dict], tools: list[dict] | None = None) -> list[int]:
    """Thinking-mode prompt IDs: a raw question is one user message, a message list is a logged conversation."""
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    # Passing tools only when present keeps tool-free prompts byte-identical to the single-message path.
    extra = {"tools": tools} if tools else {}
    # Render to text, then encode: apply_chat_template's tokenized return type differs across versions.
    if deepseek.model_type(tokenizer) is not None:
        # DeepSeek checkpoints have no HF template for thinking mode; Miles renders them with their own encoder
        text = template.apply_chat_template(
            messages, tokenizer=tokenizer, tokenize=False, add_generation_prompt=True, enable_thinking=True, **extra
        )
    else:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True, **extra
        )
    return tokenizer.encode(text, add_special_tokens=False)


def with_instruction(messages: list[dict], instruction: str) -> list[dict]:
    """The conversation with the instruction appended to its system message, or as one when it has none."""
    if messages and messages[0]["role"] == "system":
        head = messages[0] | {"content": f"{messages[0]['content']}\n\n{instruction}"}
        return [head, *messages[1:]]
    return [{"role": "system", "content": instruction}, *messages]


def reasoning_mask(response_ids: list[int], *, close_id: int, loss_mask: list[int] | None = None) -> list[int]:
    """1 through the end-of-thinking token of each trained span, 0 after it; an unclosed span is all reasoning.

    ``loss_mask`` marks the trained (assistant) tokens of a multi-turn response; every such span starts in
    reasoning. Without it the whole response is one span.
    """
    mask, reasoning = [], True
    for token, trained in zip(response_ids, loss_mask or [1] * len(response_ids), strict=True):
        if not trained:
            reasoning = True  # The next assistant span starts in reasoning again.
        mask.append(int(bool(trained) and reasoning))
        if trained and token == close_id:
            reasoning = False
    return mask


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    if input.sample.metadata.get("domain") == "terminal":
        return await _generate_episode(input)
    args, sample, tokenizer = input.args, input.sample, input.state.tokenizer
    if not isinstance(sample.prompt, (str, list)) or sample.multimodal_inputs or sample.response_length:
        raise ValueError("CRISP requires a text prompt or a message list, and a fresh single-turn sample")
    tools = sample.metadata.get("tools")
    student_ids = encode_conversation(tokenizer, sample.prompt, tools)
    if not input.evaluation:
        teacher = sample.metadata["teacher_prompt"]
        if type(teacher) is not type(sample.prompt) or not teacher:
            raise ValueError("CRISP training requires a nonempty metadata.teacher_prompt shaped like the prompt")
        sample.metadata = sample.metadata | {_TEACHER_PROMPT_IDS: encode_conversation(tokenizer, teacher, tools)}

    payload, halt_status = compute_request_payload(
        args, input_ids=student_ids, sampling_params=input.sampling_params, evaluation=input.evaluation
    )
    if payload is None:
        sample.status = halt_status
        return GenerateFnOutput(samples=sample)
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    output = await post(url, payload, headers=compute_routing_headers(args, sample))
    await update_sample_from_response(args, sample, payload=payload, output=output, tokenizer=tokenizer)

    if sample.metadata.get("reasoning_only"):
        # Agent turns: compress the reasoning, and leave the action (tool call, patch, command) to the student.
        response = sample.tokens[len(sample.tokens) - sample.response_length :]
        sample.loss_mask = reasoning_mask(response, close_id=tokenizer.convert_tokens_to_ids("</think>"))
    # The reward stays unset: Miles scores exactly the samples without one, and the teacher is the reward function.
    return GenerateFnOutput(samples=sample)


async def _generate_episode(input: GenerateFnInput) -> GenerateFnOutput:
    """A live multi-turn episode; its samples get the teacher prefix of their own first prompt."""
    output = await agentic_tool_call.generate(input)
    if not input.evaluation:
        for sample in output.samples if isinstance(output.samples, list) else [output.samples]:
            if sample.status != Sample.Status.ABORTED:
                _attach_episode_teacher_prefix(sample, input.state.tokenizer)
    return output


def insert_system_instruction(tokenizer, prompt_ids: list[int], instruction: str) -> list[int]:
    """The prompt tokens with the instruction inserted as a leading system message.

    Works on tokens because an episode's messages are not kept with its sample: the chat template tells where a
    system message goes, from one probe conversation rendered with and without it.
    """
    probe = [{"role": "user", "content": "x"}]
    plain = encode_conversation(tokenizer, probe)
    instructed = encode_conversation(tokenizer, with_instruction(probe, instruction))
    lead = next((i for i, (a, b) in enumerate(zip(instructed, plain, strict=False)) if a != b), len(plain))
    system_ids = instructed[lead : len(instructed) - (len(plain) - lead)]
    if instructed != plain[:lead] + system_ids + plain[lead:] or prompt_ids[:lead] != plain[:lead]:
        raise ValueError("CRISP cannot place a system message in this chat template's prompt tokens")
    # shortcut: an agent that sends its own system message is refused, not merged with; extend when one is used.
    first, second = (encode_conversation(tokenizer, with_instruction(probe, text)) for text in ("a", "b"))
    header = next((i for i, (a, b) in enumerate(zip(first, second, strict=False)) if a != b), 0)
    if header > lead and prompt_ids[:header] == first[:header]:
        raise ValueError("CRISP episodes do not support an agent prompt that already has a system message")
    return prompt_ids[:lead] + system_ids + prompt_ids[lead:]


def _attach_episode_teacher_prefix(sample: Sample, tokenizer) -> None:
    prompt_length = len(sample.tokens) - sample.response_length
    teacher_ids = insert_system_instruction(
        tokenizer, list(sample.tokens[:prompt_length]), sample.metadata["teacher_instruction"]
    )
    sample.metadata = sample.metadata | {_TEACHER_PROMPT_IDS: teacher_ids}
    if sample.metadata.get("reasoning_only"):
        sample.loss_mask = reasoning_mask(
            sample.tokens[prompt_length:], close_id=tokenizer.convert_tokens_to_ids("</think>"), loss_mask=sample.loss_mask
        )


# Episodes run through the agentic generate function, so its flags (--custom-agent-function-path, --max-seq-len)
# belong to this one too.
generate.add_arguments = agentic_tool_call.generate.add_arguments


async def reward_func(args: Namespace, sample: Sample, **kwargs: Any) -> dict[str, Any]:
    teacher_prompt_ids = sample.metadata.get(_TEACHER_PROMPT_IDS)
    if not teacher_prompt_ids:
        raise ValueError("CRISP scoring requires a teacher prefix; generate with miles.rollout.crisp.generate")
    teacher_sample = copy.copy(sample)
    response = sample.tokens[len(sample.tokens) - sample.response_length :]
    teacher_sample.tokens = [*teacher_prompt_ids, *response]
    top_k = opd._get_opd_top_k(args)
    if args.use_opd:
        if top_k > 0:
            # OPD's top-k strategies need the student's candidates or score the student on the request sequence.
            raise ValueError("CRISP with --use-opd is sampled-token only; top-k uses the crisp_topk custom loss")
        return await opd.reward_func(args, teacher_sample, **kwargs)
    if top_k <= 0:
        raise ValueError("CRISP top-k scoring requires a positive --opd-log-prob-top-k")
    # No teacher server: the rollout engines score, with their base weights when the student is a LoRA adapter.
    teacher_url = args.rm_url or f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    payload = opd._score_payload(teacher_sample.tokens, top_k=top_k)
    if (adapter := await _refreshed_teacher_adapter(args)) is not None:
        payload["lora_path"] = adapter
    reply = await opd._post_json(teacher_url, payload, timeout_secs=args.sglang_router_request_timeout_secs)
    if args.rm_type:
        # GRPO + CRISP: the configured rule-based grader supplies the task reward next to the teacher signal.
        # This function is the configured custom reward, so the grader call must not resolve back to it.
        ungraded = copy.copy(sample)
        ungraded.reward_spec = None
        graded = await async_rm(Namespace(**(config_values(args) | {"custom_rm_path": None})), ungraded)
        reply[_TASK_REWARD] = float(graded["score"] if isinstance(graded, dict) else graded)
    return reply


def newest_saved_adapter(save_dir: str) -> tuple[int, str] | None:
    """(iteration, dir) of the newest ``iter_N/adapter`` whose PEFT export is written, or None before any save.

    Supports both plain ``--save`` directories and ``checkpoint_service`` roots (reading ``_manifests`` first
    so only fully committed steps are loaded).
    """
    root = Path(save_dir)
    if (root / "_manifests").is_dir():
        from miles.utils.checkpoint_service.adapter import adapter_path
        from miles.utils.checkpoint_service.manifest import compute_attempt_dir, resolve_committed_attempt

        committed = resolve_committed_attempt(str(root), step=None)
        if committed is None:
            return None
        attempt_dir = compute_attempt_dir(str(root), step=committed.step, attempt=committed.attempt)
        adapter = adapter_path(attempt_dir, committed.step)
        if (adapter / "adapter_config.json").is_file() and (adapter / "adapter_model.safetensors").is_file():
            return committed.step, str(adapter)
        return None
    saved = [
        (int(path.parent.name.removeprefix("iter_")), str(path))
        for path in root.glob("iter_*/adapter")
        # the PEFT files follow the commit of the dir, so a dir without them is still being written
        if (path / "adapter_config.json").is_file() and (path / "adapter_model.safetensors").is_file()
    ]
    return max(saved, default=None)


async def _refreshed_teacher_adapter(args: Namespace) -> str | None:
    """The adapter the LoRA teacher scores with: the newest saved student, loaded into every engine on first use.

    None until the first save, so the teacher is the frozen base, which is also the step-0 student. Loading happens
    here, during a rollout, because the colocated engines are paused while the trainer saves.
    """
    if not args.crisp_teacher_adapter_dir:
        return None
    if args.rm_url:
        raise ValueError("--crisp-teacher-adapter-dir refreshes the engines' LoRA teacher; a --rm-url server is another")
    async with _lora_teacher_lock():
        newest = newest_saved_adapter(args.crisp_teacher_adapter_dir)
        if newest is not None and newest[0] != _lora_teacher["iteration"]:
            await _load_teacher_adapter(args, path=newest[1])
            _lora_teacher["iteration"] = newest[0]
            logger.info(f"CRISP LoRA teacher now scores with the student saved at iteration {newest[0]}: {newest[1]}")
    return TEACHER_ADAPTER_NAME if _lora_teacher["iteration"] is not None else None


async def _load_teacher_adapter(args: Namespace, *, path: str) -> None:
    worker_urls = await get_worker_urls(args)
    if not worker_urls:
        raise RuntimeError("CRISP found no SGLang engine behind the router to load the teacher adapter into")
    request = {"lora_name": TEACHER_ADAPTER_NAME, "lora_path": path, "upsert": True}
    replies = await asyncio.gather(
        *(
            opd._post_json(f"{url}/load_lora_adapter", request, timeout_secs=_TEACHER_RELOAD_TIMEOUT_SECS)
            for url in worker_urls
        )
    )
    # A failed load stops the run: silently distilling toward a stale teacher is worse.
    if failed := [(url, reply) for url, reply in zip(worker_urls, replies, strict=True) if not reply.get("success")]:
        raise RuntimeError(f"SGLang engines rejected the CRISP teacher adapter {path}: {failed}")


def _add_reward_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--crisp-teacher-adapter-dir",
        type=str,
        default="",
        help="Under LoRA without --rm-url: the trainer's --save; each newly saved adapter becomes the teacher.",
    )
    parser.add_argument(
        "--crisp-kl-pass-rate-weight",
        action="store_true",
        help="GRPO + CRISP: weight each response's reverse KL by its prompt group's pass rate, so prompts the "
        "student cannot solve are not compressed.",
    )


reward_func.add_arguments = _add_reward_arguments


def post_process_rewards(args: Namespace, samples: list[Sample], **kwargs: Any) -> tuple[list[float], list[float]]:
    weight_by_pass_rate = args.crisp_kl_pass_rate_weight
    if weight_by_pass_rate and not args.rm_type:
        raise ValueError("--crisp-kl-pass-rate-weight needs graded responses (--rm-type)")
    for sample in samples:
        # The prefix has served its purpose; it would otherwise travel with the metadata into the train data.
        sample.metadata = {key: value for key, value in sample.metadata.items() if key != _TEACHER_PROMPT_IDS}
    if args.use_opd:
        return opd.post_process_rewards(args, samples, **kwargs)
    top_k = opd._get_opd_top_k(args)
    for sample in samples:
        entries = opd._trim_input_field(sample.reward["meta_info"], "input_top_logprobs", sample.response_length)
        shape = (sample.response_length, top_k)
        # Each entry is [log-prob, token id, text]; a ragged or short reply fails the reshape.
        sample.teacher_topk_log_probs = np.array(
            [[entry[0] for entry in position] for position in entries], dtype=np.float32
        ).reshape(shape)
        sample.teacher_topk_token_ids = np.array(
            [[entry[1] for entry in position] for position in entries], dtype=np.int32
        ).reshape(shape)
        # The teacher response is megabytes per sample at top-k; only the task reward stays: the grader's, else an
        # episode's own verdict (metadata.reward), else zero.
        sample.reward = sample.reward.get(_TASK_REWARD, float(sample.metadata.get("reward") or 0.0))
    if weight_by_pass_rate:
        for group in reward_group_segments(args, samples):
            pass_rate = np.float32(np.mean([is_correct_reward(samples[i].reward) for i in group]))
            for i in group:
                samples[i].crisp_kl_weight = np.array([pass_rate], dtype=np.float32)
    # Group normalization of the task reward is the default path's.
    return _post_process_rewards(args, samples, custom_reward_post_process_func=None)


# each hook sees only its own flags; the post-process reads --crisp-kl-pass-rate-weight, so it declares them too
post_process_rewards.add_arguments = _add_reward_arguments


def refresh_teacher(args: Namespace, rollout_id: int, checkpoint_dir: str | None, hf_checkpoint_dir: str | None) -> None:
    """Post-save hook: the teacher server loads the student checkpoint that was just exported."""
    if hf_checkpoint_dir is None or not args.crisp_teacher_url:
        raise ValueError("The CRISP teacher refresh requires an HF export (--save-hf) and --crisp-teacher-url")
    request = urllib.request.Request(
        args.crisp_teacher_url.rstrip("/") + "/update_weights_from_disk",
        data=json.dumps({"model_path": hf_checkpoint_dir}).encode(),
        headers={"Content-Type": "application/json"},
    )
    # A failed reload raises (HTTP error) and stops the run: silently distilling toward a stale teacher is worse.
    with urllib.request.urlopen(request, timeout=_TEACHER_RELOAD_TIMEOUT_SECS) as response:
        result = json.loads(response.read())
    if not result.get("success"):
        raise RuntimeError(f"Teacher server rejected {hf_checkpoint_dir}: {result}")
    logger.info(f"CRISP teacher loaded the student after rollout_id {rollout_id} from {hf_checkpoint_dir}")


def _add_refresh_arguments(parser: argparse.ArgumentParser) -> None:
    # The hook runs in the trainer, which does not see the rollout-side --rm-url.
    parser.add_argument(
        "--crisp-teacher-url", type=str, default=None, help="Base URL of the teacher SGLang server to refresh."
    )


refresh_teacher.add_arguments = _add_refresh_arguments
