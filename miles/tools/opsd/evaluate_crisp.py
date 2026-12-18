"""Evaluate one served checkpoint with the CRISP paper protocol.

Reports mean@8 accuracy and mean response tokens on a math benchmark: 8 samples per problem at temperature
0.6, top-p 0.95, top-k 20, up to 30,000 new tokens, the paper's student prompt in thinking mode, and the
dual-path grader (an ``Answer:`` line or a ``\\boxed{}`` expression). The caller owns the SGLang servers,
which must all serve the same checkpoint. Raw responses are private run outputs; keep them out of the repo.

Example:
  PYTHONPATH=. python tools/opsd/evaluate_crisp.py --model /root/models/Qwen3-8B \
      --data ../workspace/data/MATH-500/test.jsonl \
      --urls http://127.0.0.1:31000,http://127.0.0.1:31001 --output /root/runs/base-math500.json
"""

import argparse
import asyncio
import importlib.util
import json
import random
import re
import sys
from multiprocessing import Pool
from pathlib import Path
from statistics import fmean

import aiohttp
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}


def load_grader(path: Path):
    """The paper's scorer lives in the verl-era workspace, which is not a package."""
    spec = importlib.util.spec_from_file_location("dual_path_math_verify", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # Forked grading workers resolve the function by this module name.
    spec.loader.exec_module(module)
    return module.dual_path_score


_LETTER = re.compile(r"(?i)Answer\s*:\s*\**\s*\(?([A-D])\b")


def letter_score(response: str, answer: str) -> float:
    """Multiple choice: the last ``Answer: X`` after the reasoning must be the gold letter."""
    letters = _LETTER.findall(response.rsplit("</think>", 1)[-1])
    return float(bool(letters) and letters[-1].upper() == answer.strip().upper())


def build_prompts(rows: list[dict], tokenizer, template: dict) -> list[str]:
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": template["prefix"] + row["problem"] + template.get("suffix", "")}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for row in rows
    ]


def _generate_request(prompt: str, sampling: dict) -> tuple[str, dict]:
    return "/generate", {"text": prompt, "sampling_params": sampling}


def _generate_reply(output: dict) -> tuple[str, int, str]:
    meta = output["meta_info"]
    return output["text"], meta["completion_tokens"], meta["finish_reason"]["type"]


def _chat_request(prompt: str, sampling: dict) -> tuple[str, dict]:
    """The server renders its own chat template, so any served model family works."""
    extra = {key: value for key, value in sampling.items() if key != "max_new_tokens"}
    return "/v1/chat/completions", {
        "model": "default", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": sampling["max_new_tokens"], **extra,
    }


def _chat_reply(output: dict) -> tuple[str, int, str]:
    choice = output["choices"][0]
    message = choice["message"]
    # A reasoning parser moves the thinking out of content; the response is both parts.
    text = (message.get("reasoning_content") or "") + (message.get("content") or "")
    return text, output["usage"]["completion_tokens"], choice["finish_reason"]


_APIS = {"generate": (_generate_request, _generate_reply), "chat": (_chat_request, _chat_reply)}


async def generate(prompts: list[str], *, urls: list[str], samples: int, sampling: dict, concurrency: int,
                   api: str = "generate", attempts: int = 3):
    """One request per sample; returns per problem a list of (text, completion tokens, finish reason)."""
    limit = asyncio.Semaphore(concurrency * len(urls))
    build, parse = _APIS[api]

    async def one(session, index, prompt):
        path, payload = build(prompt, sampling)
        for attempt in range(attempts):
            try:
                async with limit:
                    async with session.post(f"{urls[index % len(urls)]}{path}", json=payload) as response:
                        response.raise_for_status()
                        return parse(await response.json())
            except (aiohttp.ClientError, asyncio.TimeoutError):
                # A long unattended run should survive a dropped connection, not a persistent server error.
                if attempt == attempts - 1:
                    raise

    repeated = [prompt for prompt in prompts for _ in range(samples)]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as session:
        flat = await asyncio.gather(*(one(session, index, prompt) for index, prompt in enumerate(repeated)))
    return [flat[start : start + samples] for start in range(0, len(flat), samples)]


def bootstrap_ci(per_problem: list[float], *, resamples: int = 10_000, seed: int = 0) -> list[float]:
    """95% percentile interval of the mean, resampling problems: samples of one problem are not independent."""
    rng = random.Random(seed)
    means = sorted(fmean(rng.choices(per_problem, k=len(per_problem))) for _ in range(resamples))
    return [means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]]


def summarize(responses: list[list[tuple]], scores: list[float]) -> dict:
    """mean@k weights every problem equally; lengths average over all responses."""
    samples = len(responses[0])
    per_problem = [fmean(scores[start : start + samples]) for start in range(0, len(scores), samples)]
    flat = [response for group in responses for response in group]
    return {
        "problems": len(responses),
        "samples_per_problem": samples,
        "accuracy_mean_at_k": fmean(per_problem),
        "accuracy_ci95": bootstrap_ci(per_problem),
        "mean_response_tokens": fmean(tokens for _, tokens, _ in flat),
        "length_capped_fraction": fmean(finish == "length" for _, _, finish in flat),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Checkpoint the servers hold; its tokenizer renders the prompts.")
    parser.add_argument("--data", required=True, help="JSONL rows with problem and answer.")
    parser.add_argument("--urls", required=True, help="Comma-separated SGLang base URLs.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--responses", default=None, help="Optional JSONL of raw responses (private).")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=30000)
    parser.add_argument("--concurrency", type=int, default=96, help="Concurrent requests per server.")
    parser.add_argument("--prompts-json", default=str(_REPO_ROOT / "workspace/config/prompts.json"))
    parser.add_argument("--prompt-template", default="opsd_qwen3_student")
    parser.add_argument("--grader", default=str(_REPO_ROOT / "workspace/src/rewards/dual_path_math_verify.py"))
    parser.add_argument("--grading-workers", type=int, default=32)
    parser.add_argument("--api", choices=sorted(_APIS), default="generate",
                        help="generate: token-exact prompt from the checkpoint's template; chat: the server's template.")
    parser.add_argument("--sampling", choices=["paper", "model"], default="paper")
    parser.add_argument("--chat-extra", default="{}", help="JSON object merged into each chat request (--api chat).")
    parser.add_argument("--scoring", choices=["math", "letter"], default="math",
                        help="math: the dual-path grader; letter: multiple choice (GPQA).")
    args = parser.parse_args()

    grade = letter_score if args.scoring == "letter" else load_grader(Path(args.grader))
    grade("\\boxed{1}", "1")  # a grader with a missing dependency fails here, not after hours of generation
    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    template = json.loads(Path(args.prompts_json).read_text())[args.prompt_template]
    if args.api == "chat":
        prompts = [template["prefix"] + row["problem"] + template.get("suffix", "") for row in rows]
    else:
        prompts = build_prompts(rows, AutoTokenizer.from_pretrained(args.model), template)
    # "model" leaves sampling to the served model's own generation defaults.
    sampling = (_SAMPLING if args.sampling == "paper" else {}) | {"max_new_tokens": args.max_new_tokens}
    # Extra chat request fields, e.g. the switch that turns reasoning on for models that default to off.
    sampling |= json.loads(args.chat_extra)
    responses = asyncio.run(generate(
        prompts, urls=args.urls.split(","), samples=args.samples, sampling=sampling, concurrency=args.concurrency,
        api=args.api,
    ))
    pairs = [(text, str(row["answer"])) for row, group in zip(rows, responses, strict=True) for text, _, _ in group]
    # math-verify's timeouts use signals, which need each grading call on a process's main thread.
    with Pool(args.grading_workers) as pool:
        scores = pool.starmap(grade, pairs, chunksize=16)
    summary = summarize(responses, scores) | {"model": args.model, "data": args.data, "api": args.api,
                                              "prompt_template": args.prompt_template, **sampling}
    Path(args.output).write_text(json.dumps(summary, indent=2))
    if args.responses:
        with open(args.responses, "w") as output:
            for (text, _), (_, tokens, finish), score in zip(
                pairs, (response for group in responses for response in group), scores, strict=True
            ):
                output.write(json.dumps({"text": text, "tokens": tokens, "finish": finish, "score": score}) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
