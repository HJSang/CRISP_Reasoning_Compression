"""Build a mixed CRISP training file: math rows plus next-turn samples from logged agent trajectories.

Each trajectory yields one sample. The conversation up to a randomly chosen assistant turn is the prompt and
the student generates that turn, so no sandbox is needed. The teacher sees the same conversation with a
conciseness instruction appended to the system message, and the loss covers the reasoning span only
(``metadata.reasoning_only``): the action the student takes is left alone.

Trajectory sources are Hub datasets (or local JSON files through the ``json`` builder) whose rows hold
OpenAI-style chat messages and, optionally, tool definitions. Keep evaluation benchmarks out of the sources.

Example:
  python tools/opsd/prepare_crisp_mix.py --math crisp-concise-v2.jsonl --tokenizer /root/models/Qwen3-8B \
      --source nebius/SWE-rebench-openhands-trajectories:train:trajectory:tools:swe:4000 \
      --output crisp-mix.jsonl
"""

import argparse
import json
import os
import random

from datasets import load_dataset
from transformers import AutoTokenizer

AGENT_INSTRUCTION = (
    "Keep your reasoning brief and direct: do not restate the task, narrate obvious steps, or re-derive what "
    "the tool output already shows. Do not change which actions you take, and never skip a check the task depends on."
)
_MESSAGE_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")


def clean_message(message: dict) -> dict:
    """Keep the chat-template fields; tool-call arguments become objects, as chat templates expect."""
    cleaned = {key: message[key] for key in _MESSAGE_KEYS if message.get(key) is not None}
    cleaned.setdefault("content", "")
    for call in cleaned.get("tool_calls", []):
        arguments = call.get("function", {}).get("arguments")
        if isinstance(arguments, str):
            call["function"]["arguments"] = json.loads(arguments)
    return cleaned


def with_instruction(messages: list[dict], instruction: str) -> list[dict]:
    if messages and messages[0]["role"] == "system":
        head = messages[0] | {"content": f"{messages[0]['content']}\n\n{instruction}"}
        return [head, *messages[1:]]
    return [{"role": "system", "content": instruction}, *messages]


def next_turn_sample(messages, tools, *, domain, rng, tokenizer, max_prompt_tokens) -> dict | None:
    """One sample per trajectory: a random assistant turn whose teacher prompt fits the token budget."""
    # Tokenizing an 80K-token history only to reject it is slow: screen turns by character count first
    # (under two characters per token is rare), then check the exact token budget.
    characters, running = [], len(json.dumps(tools or []))
    for message in messages:
        characters.append(running)
        running += len(json.dumps(message))
    turns = [index for index, message in enumerate(messages)
             if index and message["role"] == "assistant" and characters[index] <= 6 * max_prompt_tokens]
    rng.shuffle(turns)
    for turn in turns:
        prompt = [clean_message(json.loads(json.dumps(message))) for message in messages[:turn]]
        teacher = with_instruction(prompt, AGENT_INSTRUCTION)
        # Render to text, then encode: apply_chat_template's tokenized return type differs across versions.
        rendered = tokenizer.apply_chat_template(teacher, tools=tools or None, tokenize=False, add_generation_prompt=True)
        if len(tokenizer.encode(rendered, add_special_tokens=False)) <= max_prompt_tokens:
            return {"problem": prompt, "label": "", "metadata": {
                "teacher_prompt": teacher, "tools": tools or None, "reasoning_only": True, "domain": domain}}
    return None


def trajectory_samples(spec: str, *, rng, tokenizer, max_prompt_tokens) -> list[dict]:
    dataset, split, messages_key, tools_key, domain, count = spec.rsplit(":", 5)
    kwargs = {"data_files": dataset} if dataset.endswith((".json", ".jsonl")) else {}
    rows = load_dataset("json" if kwargs else dataset, split=split, streaming=True, **kwargs)
    samples = []
    for row in rows:
        messages, tools = row[messages_key], row.get(tools_key) if tools_key != "-" else None
        messages = json.loads(messages) if isinstance(messages, str) else messages
        tools = json.loads(tools) if isinstance(tools, str) else tools
        sample = next_turn_sample(messages, tools, domain=domain, rng=rng, tokenizer=tokenizer,
                                  max_prompt_tokens=max_prompt_tokens)
        if sample is not None:
            samples.append(sample)
        if len(samples) == int(count):
            break
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--math", required=True, help="JSONL from prepare_crisp.py.")
    parser.add_argument("--math-count", type=int, default=None, help="Math rows to keep (default: all).")
    parser.add_argument("--source", action="append", default=[],
                        help="dataset:split:messages_key:tools_key_or_-:domain:count; repeatable.")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--max-prompt-tokens", type=int, default=16000,
                        help="Agent system prompts with tool definitions alone run to about 8K tokens.")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    math = [json.loads(line) for line in open(args.math) if line.strip()]
    rng.shuffle(math)
    rows = [row | {"metadata": row["metadata"] | {"domain": "math"}} for row in math[: args.math_count]]
    for spec in args.source:
        rows += trajectory_samples(spec, rng=rng, tokenizer=tokenizer, max_prompt_tokens=args.max_prompt_tokens)
    rng.shuffle(rows)
    with open(args.output, "w") as output:
        output.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    counts = {}
    for row in rows:
        counts[row["metadata"]["domain"]] = counts.get(row["metadata"]["domain"], 0) + 1
    print(f"Wrote {len(rows)} rows to {args.output}: {counts}", flush=True)
    if args.source:
        # shortcut: a streaming Hub reader left mid-iteration aborts the interpreter at shutdown (exit 134,
        # PyGILState_Release in a reader thread). The output is closed, so skip finalizers; remove this once
        # the datasets library tears its streaming threads down cleanly.
        os._exit(0)


if __name__ == "__main__":
    main()
