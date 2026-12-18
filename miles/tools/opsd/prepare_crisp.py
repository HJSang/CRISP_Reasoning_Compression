"""Convert the released CRISP training parquet into Miles OPSD JSONL rows.

Input is a file of the pb09204048/CRISP dataset (v1 uniform or v2 difficulty-aware):
``problem`` is the student prompt, and the teacher prompt is ``concise_instruction``
followed by ``metadata.question``. The conciseness variant is therefore chosen by
the input file, not here.

Rows whose templated teacher prompt exceeds --max-prompt-tokens are dropped, as
the paper pipeline's filter_overlong_prompts does; the generator rejects an
oversized prefix instead of truncating it.

Example:
  python tools/opsd/prepare_crisp.py --input dapo_math_17k_crisp_train_full_vocab_v2.parquet \
      --output crisp-concise.jsonl --tokenizer /root/models/Qwen3-8B
"""

import argparse
import json

import pandas as pd
from transformers import AutoTokenizer


def convert(frame, *, tokenizer, max_prompt_tokens: int) -> list[dict]:
    rows = []
    for record in frame.to_dict("records"):
        teacher = record["concise_instruction"] + json.loads(record["metadata"])["question"]
        if not record["problem"].strip() or not record["concise_instruction"].strip():
            raise ValueError("CRISP rows need a nonempty problem and conciseness instruction")
        # Render to text, then encode: apply_chat_template's tokenized return type differs across versions.
        templated = tokenizer.apply_chat_template(
            [{"role": "user", "content": teacher}], tokenize=False, add_generation_prompt=True
        )
        if len(tokenizer.encode(templated, add_special_tokens=False)) > max_prompt_tokens:
            continue
        # The label is only read by a task-reward grader (GRPO + CRISP); pure CRISP ignores it.
        rows.append({"problem": record["problem"], "label": str(record["answer"]),
                     "metadata": {"teacher_prompt": teacher, "answer": str(record["answer"])}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    args = parser.parse_args()
    frame = pd.read_parquet(args.input)
    rows = convert(frame, tokenizer=AutoTokenizer.from_pretrained(args.tokenizer),
                   max_prompt_tokens=args.max_prompt_tokens)
    with open(args.output, "w") as output:
        output.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(f"Wrote {len(rows)} of {len(frame)} rows to {args.output}")


if __name__ == "__main__":
    main()
