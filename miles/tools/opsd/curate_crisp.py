"""Curate the two fixed-size CRISP training sets, sized so that one run reads every row exactly once.

A run reads ``batch size x updates`` prompts (32 x 100 = 3,200 by default):

  math   that many problems sampled from a prepared DAPO-Math-17k file (tools/opsd/prepare_crisp.py);
  mixed  the first part of the same math sample plus TMax terminal tasks, shuffled together.

A TMax row holds only the task (``metadata.instance_id`` names its Harbor task directory). The student works on it
live in a sandbox over several turns; the teacher scores the same conversation with
``metadata.teacher_instruction`` added to the system message, and the loss covers the reasoning spans only. Problems are sampled by text, so the v1 and v2 math files give the same
problems for the same seed. Keep evaluation benchmarks out of the task table.

Example:
  PYTHONPATH=. python tools/opsd/curate_crisp.py --math crisp-concise-v2.jsonl \
      --tmax TMax-15K-Harbor/data/train-00000-of-00001.parquet \
      --output-math crisp-math-3200-v2.jsonl --output-mixed crisp-mixed-3200-v2.jsonl
"""

import argparse
import json
import random
from collections import Counter

import pandas as pd

from tools.opsd.prepare_crisp_mix import AGENT_INSTRUCTION


def sample_math(rows: list[dict], *, count: int, max_problem_chars: int, rng: random.Random) -> list[dict]:
    """Sample by problem text: duplicates collapse, and the order of the input file does not matter."""
    by_problem = {row["problem"]: row for row in rows if len(row["problem"]) <= max_problem_chars}
    return [by_problem[problem] | {"metadata": by_problem[problem]["metadata"] | {"domain": "math"}}
            for problem in rng.sample(sorted(by_problem), count)]


def sample_tmax(frame: pd.DataFrame, *, count: int, rng: random.Random, agent_name: str = "terminus-2") -> list[dict]:
    tasks = frame.drop_duplicates("instruction").sort_values("task_id").to_dict("records")
    return [{"problem": task["instruction"], "label": "", "metadata": {
        "domain": "terminal", "task_id": task["task_id"], "task_domain": task["domain"],
        "instance_id": task["task_id"].rsplit("/", 1)[-1], "agent_name": agent_name,
        "teacher_instruction": AGENT_INSTRUCTION, "reasoning_only": True,
    }} for task in rng.sample(tasks, count)]


def curate(math_rows: list[dict], tmax: pd.DataFrame, *, total: int, tmax_fraction: float,
           max_problem_chars: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    math = sample_math(math_rows, count=total, max_problem_chars=max_problem_chars, rng=rng)
    tmax_count = round(total * tmax_fraction)
    # The mixed set reuses the head of the math sample, so the two runs differ only in the swapped-in tasks.
    mixed = math[: total - tmax_count] + sample_tmax(tmax, count=tmax_count, rng=rng)
    rng.shuffle(mixed)
    assert len(math) == len(mixed) == total and len({row["problem"] for row in mixed}) == total
    return math, mixed


def _write(path: str, rows: list[dict]) -> None:
    with open(path, "w") as output:
        output.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--math", required=True, help="Prepared math JSONL (v1 or v2 teacher prompts).")
    parser.add_argument("--tmax", required=True, help="TMax-15K-Harbor task table (parquet).")
    parser.add_argument("--output-math", required=True)
    parser.add_argument("--output-mixed", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--tmax-fraction", type=float, default=0.5)
    parser.add_argument("--max-problem-chars", type=int, default=2000,
                        help="Tokenizer-independent length screen, so one file serves every model.")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    with open(args.math) as source:
        math_rows = [json.loads(line) for line in source if line.strip()]
    math, mixed = curate(math_rows, pd.read_parquet(args.tmax), total=args.batch_size * args.updates,
                         tmax_fraction=args.tmax_fraction, max_problem_chars=args.max_problem_chars, seed=args.seed)
    _write(args.output_math, math)
    _write(args.output_mixed, mixed)
    domains = Counter(row["metadata"]["domain"] for row in mixed)
    # A shuffled mix should not starve a batch of either domain.
    terminal_per_batch = [sum(row["metadata"]["domain"] == "terminal" for row in mixed[start : start + args.batch_size])
                          for start in range(0, len(mixed), args.batch_size)]
    print(f"math: {len(math)} rows -> {args.output_math}")
    print(f"mixed: {dict(domains)} -> {args.output_mixed}; terminal rows per batch "
          f"min {min(terminal_per_batch)} max {max(terminal_per_batch)}")


if __name__ == "__main__":
    main()
