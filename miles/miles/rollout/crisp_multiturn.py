"""Multi-turn CRISP: on-policy self-distillation for tool-calling episodes with configurable placement.

Wraps ``miles.rollout.generate_hub.multi_turn.generate`` and scores each episode's assistant spans against a
conciseness-instructed teacher on the SGLang rollout engines (or ``--rm-url``). Supports three placement modes:

- ``sys``   (Idea 1):  conciseness instruction inside the leading system message (1 teacher forward pass).
- ``every`` (Idea 2B): instruction appended before every assistant turn, kept in history (1 teacher forward pass,
  assistant spans gathered back to student positions).
- ``last``  (Idea 2A): ephemeral instruction appended right before turn ``i`` only, keeping history clean and
  student-matched (one teacher request per assistant turn, executed concurrently).

With ``--crisp-mt-reasoning-only`` (default on), the loss mask keeps only ``<think>...</think>`` tokens inside each
assistant turn, leaving tool calls and final answers uncompressed.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from argparse import Namespace
from typing import Any

from miles.rollout import crisp
from miles.rollout import on_policy_distillation as opd
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_hub import multi_turn
from miles.utils.function_registry import load_function
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

_META_KEYS = (
    "crisp_mt_prompt_len",
    "crisp_mt_spans",
    "crisp_mt_sys_prefix_ids",
    "crisp_mt_reminder_ids",
    "crisp_mt_tail_ids",
    "crisp_mt_placement",
)

DEFAULT_INSTRUCTION = (
    "Keep your reasoning brief and direct: do not restate the task, narrate obvious steps, or re-derive what "
    "the tool output already shows. Do not change which actions you take, and never skip a check the task depends on."
)

# Leading `<|im_start|>system\n` and `<|im_end|>\n<|im_start|>assistant\n` markers for Qwen-family templates.
_IM_START_SYSTEM = "<|im_start|>system\n"
_IM_END_ID_TEXT = "<|im_end|>"
_ASSISTANT_TAIL = "<|im_end|>\n<|im_start|>assistant\n"


def assistant_spans(loss_mask: list[int]) -> list[tuple[int, int]]:
    """Maximal contiguous ``[start, end)`` intervals where ``loss_mask[i]`` is truthy."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for i, m in enumerate(loss_mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(loss_mask)))
    return spans


def inject_before_tail(token_ids: list[int], reminder_ids: list[int], tail_ids: list[int]) -> list[int]:
    """Insert ``reminder_ids`` immediately before ``tail_ids`` (``<|im_end|>\\n<|im_start|>assistant\\n``)."""
    n = len(tail_ids)
    if n > 0 and len(token_ids) >= n and token_ids[-n:] == tail_ids:
        return [*token_ids[:-n], *reminder_ids, *tail_ids]
    raise ValueError(
        f"Expected turn prefix to end with assistant boundary tokens {tail_ids}, "
        f"got tail {token_ids[-max(n, 8):]}"
    )


def build_sys_prefix(tokenizer, prompt_ids: list[int], instruction: str) -> list[int]:
    """Insert ``instruction`` into the leading system message if present, else add one."""
    sys_start = tokenizer.encode(_IM_START_SYSTEM, add_special_tokens=False)
    im_end = tokenizer.encode(_IM_END_ID_TEXT, add_special_tokens=False)
    if len(im_end) == 1 and sys_start and prompt_ids[: len(sys_start)] == sys_start:
        end_pos = next((i for i in range(len(sys_start), len(prompt_ids)) if prompt_ids[i] == im_end[0]), None)
        if end_pos is not None:
            add_ids = tokenizer.encode(f"\n\n{instruction}", add_special_tokens=False)
            return [*prompt_ids[:end_pos], *add_ids, *prompt_ids[end_pos:]]
    return crisp.insert_system_instruction(tokenizer, prompt_ids, instruction)


def build_every_teacher_seq(
    prompt_ids: list[int],
    response_ids: list[int],
    spans: list[tuple[int, int]],
    reminder_ids: list[int],
    tail_ids: list[int],
) -> tuple[list[int], list[tuple[int, int]]]:
    """Insert ``reminder_ids`` before every assistant turn in ``spans``.

    Returns ``(teacher_seq, mapped_spans)`` where ``mapped_spans[i]`` is the ``[t_start, t_end)``
    index range of assistant turn ``i`` inside ``teacher_seq`` (same length as ``spans[i]``).
    """
    seq = inject_before_tail(prompt_ids, reminder_ids, tail_ids) if reminder_ids else list(prompt_ids)
    mapped: list[tuple[int, int]] = []
    prev_end = 0
    for idx, (s, e) in enumerate(spans):
        gap = response_ids[prev_end:s]
        if idx > 0:
            gap = inject_before_tail(gap, reminder_ids, tail_ids) if reminder_ids else gap
        seq.extend(gap)
        t_s = len(seq)
        seq.extend(response_ids[s:e])
        mapped.append((t_s, len(seq)))
        prev_end = e
    if prev_end < len(response_ids):
        seq.extend(response_ids[prev_end:])
    return seq, mapped


def build_last_turn_seq(
    prompt_ids: list[int],
    response_ids: list[int],
    spans: list[tuple[int, int]],
    turn_idx: int,
    reminder_ids: list[int],
    tail_ids: list[int],
) -> tuple[list[int], int]:
    """Ephemeral placement for turn ``turn_idx``: clean history with ``reminder_ids`` before turn ``turn_idx`` only.

    Returns ``(teacher_seq, target_start)`` where assistant turn ``turn_idx`` occupies
    ``teacher_seq[target_start : target_start + (e - s)]``.
    """
    s, e = spans[turn_idx]
    if turn_idx == 0:
        prefix = inject_before_tail(prompt_ids, reminder_ids, tail_ids) if reminder_ids else list(prompt_ids)
    else:
        before_gap = response_ids[:s]
        patched_before = inject_before_tail(before_gap, reminder_ids, tail_ids) if reminder_ids else before_gap
        prefix = [*prompt_ids, *patched_before]
    return [*prefix, *response_ids[s:e]], len(prefix)


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    args, sample, tokenizer = input.args, input.sample, input.state.tokenizer
    if not input.evaluation and isinstance(sample.prompt, str):
        raise ValueError(
            "crisp_multiturn.generate received a pre-rendered str prompt (would silently skip tool_specs!). "
            "Remove --apply-chat-template so multi_turn.generate injects tools via apply_chat_template."
        )
    output = await multi_turn.generate(input)
    if input.evaluation:
        return output

    instruction = args.crisp_mt_instruction or DEFAULT_INSTRUCTION
    placement = args.crisp_mt_placement
    close_id = tokenizer.convert_tokens_to_ids("</think>")
    reminder_ids = tokenizer.encode(f"\n\n{instruction}", add_special_tokens=False) if instruction else []
    tail_ids = tokenizer.encode(_ASSISTANT_TAIL, add_special_tokens=False)

    samples = output.samples if isinstance(output.samples, list) else [output.samples]
    for s in samples:
        if s.status == Sample.Status.ABORTED or s.response_length <= 0:
            continue
        prompt_len = len(s.tokens) - s.response_length
        prompt_ids = list(s.tokens[:prompt_len])
        response_ids = list(s.tokens[prompt_len:])
        orig_mask = list(s.loss_mask) if s.loss_mask is not None else [1] * s.response_length
        spans = assistant_spans(orig_mask)

        meta = dict(s.metadata) if isinstance(s.metadata, dict) else {}
        meta["crisp_mt_prompt_len"] = prompt_len
        meta["crisp_mt_spans"] = spans
        meta["crisp_mt_placement"] = placement
        meta["crisp_mt_reminder_ids"] = reminder_ids
        meta["crisp_mt_tail_ids"] = tail_ids
        meta["crisp_mt_turns"] = len(spans)
        if placement == "sys":
            meta["crisp_mt_sys_prefix_ids"] = build_sys_prefix(tokenizer, prompt_ids, instruction)

        if args.crisp_mt_reasoning_only:
            s.loss_mask = crisp.reasoning_mask(response_ids, close_id=close_id, loss_mask=orig_mask)
            meta["crisp_mt_reasoning_tokens"] = sum(s.loss_mask)
        else:
            meta["crisp_mt_reasoning_tokens"] = sum(orig_mask)
        meta["crisp_mt_total_assistant_tokens"] = sum(orig_mask)
        meta["crisp_mt_non_reasoning_assistant_tokens"] = sum(orig_mask) - meta["crisp_mt_reasoning_tokens"]
        s.metadata = meta

    return output


def _add_generate_arguments(parser: argparse.ArgumentParser) -> None:
    multi_turn.generate.add_arguments(parser)
    parser.add_argument("--crisp-mt-placement", choices=("sys", "every", "last"), default="last")
    parser.add_argument("--crisp-mt-instruction", type=str, default=DEFAULT_INSTRUCTION)
    parser.add_argument("--crisp-mt-reasoning-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--crisp-mt-task-rm-path", type=str, default="examples.retool_v2.tool_sandbox.reward_func")


generate.add_arguments = _add_generate_arguments


def _dummy_row(top_k: int) -> list[list[Any]]:
    return [[0.0, 0, ""] for _ in range(top_k)]


async def _score_seq(
    args: Namespace, teacher_url: str, seq: list[int], *, top_k: int, adapter: str | None, start_len: int = 0
) -> list[list[Any]]:
    payload = opd._score_payload(seq, top_k=top_k)
    if start_len > 0:
        payload["logprob_start_len"] = start_len
    if adapter is not None:
        payload["lora_path"] = adapter
    reply = await opd._post_json(teacher_url, payload, timeout_secs=args.sglang_router_request_timeout_secs)
    entries = reply["meta_info"]["input_top_logprobs"]
    expected = len(seq) - start_len
    if len(entries) != expected:
        raise ValueError(
            f"SGLang input_top_logprobs length mismatch: got {len(entries)}, expected {expected} "
            f"(len(seq)={len(seq)}, logprob_start_len={start_len}). "
            "Refusing to silently shift teacher positions."
        )
    return entries


def _validate_scored_row(pos: Any, *, top_k: int, resp_pos: int, required: bool) -> list[list[Any]] | None:
    if pos is not None and len(pos) == top_k:
        return pos
    if required:
        got = "None" if pos is None else f"len={len(pos)}"
        raise ValueError(
            f"Missing or ragged teacher top-{top_k} logprobs at trained response position {resp_pos} ({got}). "
            "Refusing to substitute a dummy row."
        )
    return None


async def reward_func(args: Namespace, sample: Sample, **kwargs: Any) -> dict[str, Any]:
    meta = sample.metadata
    if "crisp_mt_spans" not in meta:
        raise ValueError("crisp_multiturn.reward_func requires crisp_multiturn.generate")

    top_k = opd._get_opd_top_k(args)
    if top_k <= 0:
        raise ValueError("CRISP multi-turn top-k scoring requires --opd-log-prob-top-k > 0")

    prompt_len = meta["crisp_mt_prompt_len"]
    prompt_ids = list(sample.tokens[:prompt_len])
    response_ids = list(sample.tokens[prompt_len:])
    resp_len = len(response_ids)
    spans: list[tuple[int, int]] = meta["crisp_mt_spans"]
    reminder_ids: list[int] = meta["crisp_mt_reminder_ids"]
    tail_ids: list[int] = meta["crisp_mt_tail_ids"]
    placement: str = meta["crisp_mt_placement"]

    teacher_url = args.rm_url or f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    adapter = await crisp._refreshed_teacher_adapter(args)

    # Task reward (logged accuracy) computed alongside teacher scoring.
    task_score = 0.0
    if args.crisp_mt_task_rm_path:
        task_rm = load_function(args.crisp_mt_task_rm_path)
        graded = await task_rm(args, sample, **kwargs)
        raw = graded["score"] if isinstance(graded, dict) else graded
        task_score = float(1.0 if float(raw) > 0.0 else 0.0)

    out: list[list[Any]] = [_dummy_row(top_k) for _ in range(resp_len)]
    active_mask = list(sample.loss_mask) if sample.loss_mask is not None else [1] * resp_len

    if spans:
        if placement == "sys":
            sys_prefix = meta["crisp_mt_sys_prefix_ids"]
            seq = [*sys_prefix, *response_ids]
            start_len = max(0, len(sys_prefix) - 1)
            entries = await _score_seq(args, teacher_url, seq, top_k=top_k, adapter=adapter, start_len=start_len)
            # entries aligns to seq[start_len:]; response tokens start at offset (len(sys_prefix) - start_len).
            offset = len(sys_prefix) - start_len
            for r in range(resp_len):
                validated = _validate_scored_row(
                    entries[offset + r], top_k=top_k, resp_pos=r, required=bool(active_mask[r])
                )
                if validated is not None:
                    out[r] = validated
        elif placement == "every":
            seq, mapped = build_every_teacher_seq(prompt_ids, response_ids, spans, reminder_ids, tail_ids)
            start_len = max(0, mapped[0][0] - 1)
            entries = await _score_seq(args, teacher_url, seq, top_k=top_k, adapter=adapter, start_len=start_len)
            for (s, e), (t_s, t_e) in zip(spans, mapped, strict=True):
                assert (e - s) == (t_e - t_s)
                for off in range(e - s):
                    r = s + off
                    validated = _validate_scored_row(
                        entries[(t_s - start_len) + off], top_k=top_k, resp_pos=r, required=bool(active_mask[r])
                    )
                    if validated is not None:
                        out[r] = validated
        elif placement == "last":
            async def score_turn(idx: int) -> None:
                s, e = spans[idx]
                seq, target_start = build_last_turn_seq(prompt_ids, response_ids, spans, idx, reminder_ids, tail_ids)
                start_len = max(0, target_start - 1)
                entries = await _score_seq(args, teacher_url, seq, top_k=top_k, adapter=adapter, start_len=start_len)
                offset = target_start - start_len
                for off in range(e - s):
                    r = s + off
                    validated = _validate_scored_row(
                        entries[offset + off], top_k=top_k, resp_pos=r, required=bool(active_mask[r])
                    )
                    if validated is not None:
                        out[r] = validated

            await asyncio.gather(*(score_turn(i) for i in range(len(spans))))
        else:
            raise ValueError(f"Unknown --crisp-mt-placement: {placement}")

    # Leading None matches opd._trim_input_field (`values[1:][-response_length:]`).
    return {"meta_info": {"input_top_logprobs": [None, *out]}, crisp._TASK_REWARD: task_score}


reward_func.add_arguments = crisp.reward_func.add_arguments


def post_process_rewards(args: Namespace, samples: list[Sample], **kwargs: Any) -> tuple[list[float], list[float]]:
    for s in samples:
        if isinstance(s.metadata, dict):
            s.metadata = {k: v for k, v in s.metadata.items() if k not in _META_KEYS}
    return crisp.post_process_rewards(args, samples, **kwargs)


post_process_rewards.add_arguments = crisp.post_process_rewards.add_arguments


if __name__ == "__main__":
    tail = [99, 98]
    rem = [50, 51]
    prompt = [1, 2, *tail]
    resp = [10, 11, 12, 20, 21, *tail, 30, 31, 40, *tail, 55, 56]
    mask = [1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1]
    sp = assistant_spans(mask)
    assert sp == [(0, 3), (7, 9), (12, 14)], sp

    seq_every, mapped = build_every_teacher_seq(prompt, resp, sp, rem, tail)
    for (s, e), (ts, te) in zip(sp, mapped, strict=True):
        assert seq_every[ts:te] == resp[s:e]
        assert seq_every[ts - len(tail) - len(rem) : ts - len(tail)] == rem

    for i, (s, e) in enumerate(sp):
        seq_last, t0 = build_last_turn_seq(prompt, resp, sp, i, rem, tail)
        assert seq_last[t0 : t0 + (e - s)] == resp[s:e]
        assert seq_last[t0 - len(tail) - len(rem) : t0 - len(tail)] == rem
        # No earlier reminder tokens leak into history.
        assert seq_last[: t0 - len(tail) - len(rem)].count(50) == 0

    assert _validate_scored_row(None, top_k=4, resp_pos=3, required=False) is None
    try:
        _validate_scored_row(None, top_k=4, resp_pos=3, required=True)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for missing trained teacher row")
    print("crisp_multiturn self-check ok")
