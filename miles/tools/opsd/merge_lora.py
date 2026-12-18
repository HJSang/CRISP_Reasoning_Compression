"""Merge a PEFT LoRA adapter (e.g. ``checkpoints/iter_0000049/adapter``) into its base HF checkpoint.

Always write merged models to ``/workspace`` or ``/data-volume`` (never the ephemeral root disk)
before running 30K/64K SGLang benchmarks, since live ``--enable-lora`` serving is much slower.

Usage:
    python tools/opsd/merge_lora.py --base /root/models/Qwen3-8B \
        --adapter /workspace/runs/my-run/checkpoints/iter_0000049/adapter \
        --output /workspace/merged/my-run-s49
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_lora(*, base: str, adapter: str, output: str, dtype: str = "bfloat16") -> Path:
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch_dtype = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch_dtype, device_map="cpu", trust_remote_code=True)
    merged = PeftModel.from_pretrained(model, adapter, device_map="cpu").merge_and_unload()
    merged.save_pretrained(out_dir, safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    tokenizer.save_pretrained(out_dir)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge a CRISP PEFT LoRA adapter into its base HF model.")
    parser.add_argument("--base", required=True, help="Base HuggingFace checkpoint directory.")
    parser.add_argument("--adapter", required=True, help="PEFT adapter directory (e.g. iter_0000049/adapter).")
    parser.add_argument("--output", required=True, help="Destination directory on /workspace or /data-volume.")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    args = parser.parse_args()
    out_dir = merge_lora(base=args.base, adapter=args.adapter, output=args.output, dtype=args.dtype)
    print(f"Merged LoRA checkpoint written to {out_dir}")


if __name__ == "__main__":
    main()
