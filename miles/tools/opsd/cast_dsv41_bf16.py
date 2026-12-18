"""Cast the served DeepSeek-V4.1 checkpoint to the BF16 HF checkpoint the Miles trainer loads (`--load-from-hf`).

docs/models/deepseek/deepseek-v4-1-flash.md lists what the cast must do; its own tool is not public. Here:
- blockwise FP8 linears (e4m3 weight, one E8M0 scale per 32x32 block) and MXFP4 routed experts (packed e2m1 in int8,
  one E8M0 scale per 32 inputs) are dequantized to BF16 and their `.scale` tensors dropped;
- the engram embedding tables keep their FP8 bits and E8M0 scales (the trainer reads them that way);
- MTP, vision, aligner and image tokens are dropped;
- config.json is flattened (text_config fields at the top, no quantization or vision config, no MTP layers).

python tools/opsd/cast_dsv41_bf16.py --src <served ckpt> --dst <bf16 ckpt> [--workers 8]
"""

import json
import shutil
from argparse import ArgumentParser
from pathlib import Path

import torch
import torch.multiprocessing as mp
from safetensors import safe_open
from safetensors.torch import save_file

from tools.convert_mimo_v2_to_bf16 import dequant_mxfp4

FP8_BLOCK = 32
_DROP_PREFIXES = ("mtp.", "vision.", "aligner.", "image_")


def dequant_fp8_block32(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows, cols = weight.shape
    assert scale.shape == (-(-rows // FP8_BLOCK), -(-cols // FP8_BLOCK)), f"{weight.shape=} {scale.shape=}"
    factor = torch.exp2(scale.view(torch.uint8).float() - 127.0)
    factor = factor.repeat_interleave(FP8_BLOCK, dim=0)[:rows].repeat_interleave(FP8_BLOCK, dim=1)[:, :cols]
    return (weight.float() * factor).to(torch.bfloat16)


def kept(name: str) -> bool:
    return not name.startswith(_DROP_PREFIXES)


def is_engram_table(name: str) -> bool:
    return ".engram.embed." in name


def convert_shard(src: Path, dst: Path, device: str, index: dict[str, str]) -> dict[str, str]:
    """Convert one source shard; returns {tensor name: output file name}. A weight's scale may sit in another shard."""
    out: dict[str, torch.Tensor] = {}
    with safe_open(src, "pt") as f:
        for name in sorted(f.keys()):
            if not kept(name) or (name.endswith(".scale") and not is_engram_table(name)):
                continue
            tensor = f.get_tensor(name)
            scale_name = name.removesuffix(".weight") + ".scale"
            if is_engram_table(name) or not name.endswith(".weight") or scale_name not in index:
                assert tensor.dtype not in (torch.float8_e4m3fn, torch.int8) or is_engram_table(name), name
                out[name] = tensor
                continue
            with safe_open(src.parent / index[scale_name], "pt") as g:
                scale = g.get_tensor(scale_name).to(device)
            if tensor.dtype == torch.float8_e4m3fn:
                out[name] = dequant_fp8_block32(tensor.to(device), scale).cpu()
            elif tensor.dtype == torch.int8:
                out[name] = dequant_mxfp4(tensor.to(device), scale.view(torch.uint8)).cpu()
            else:
                raise ValueError(f"{name}: unexpected quantized dtype {tensor.dtype}")
    if not out:
        return {}
    save_file(out, str(dst / src.name), metadata={"format": "pt"})
    return {name: src.name for name in out}


def worker(rank: int, shards: list[Path], dst: Path, results) -> None:
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    index = json.loads((shards[0].parent / "model.safetensors.index.json").read_text())["weight_map"]
    mapping = {}
    for shard in shards[rank :: results["workers"]]:
        mapping.update(convert_shard(shard, dst, device, index))
        print(f"[{rank}] {shard.name} done", flush=True)
    results[rank] = mapping


def flatten_config(config: dict) -> dict:
    flat = {k: v for k, v in config.items() if k not in ("text_config", "vision_config", "quantization_config")}
    flat |= config.get("text_config", {})
    flat["model_type"] = "deepseek_v41"
    flat["num_nextn_predict_layers"] = 0
    flat.pop("quantization_config", None)
    return flat


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.dst.mkdir(parents=True, exist_ok=True)
    shards = sorted(args.src.glob("*.safetensors"))
    manager = mp.Manager()
    results = manager.dict({"workers": args.workers})
    mp.spawn(worker, args=(shards, args.dst, results), nprocs=args.workers, join=True)
    weight_map = {}
    for rank in range(args.workers):
        weight_map.update(results[rank])
    total = sum((args.dst / f).stat().st_size for f in set(weight_map.values()))
    (args.dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=2)
    )
    for item in args.src.iterdir():
        if item.suffix != ".safetensors" and item.name not in ("model.safetensors.index.json", "config.json"):
            (shutil.copytree if item.is_dir() else shutil.copy2)(item, args.dst / item.name)
    config = json.loads((args.src / "config.json").read_text())
    (args.dst / "config.json").write_text(json.dumps(flatten_config(config), indent=2))
    print(f"wrote {len(weight_map)} tensors, {total / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
