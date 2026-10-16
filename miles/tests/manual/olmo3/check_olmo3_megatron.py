"""Tiny random Olmo-3: HF vs Megatron (bridge) logits, packed THD, QK-norm grads and HF round trip.

Run from the Miles root in its GPU environment (TP equals the process count):
  torchrun --standalone --nproc-per-node=1 tests/manual/olmo3/check_olmo3_megatron.py --work-dir /tmp/olmo3-check
  torchrun --standalone --nproc-per-node=2 tests/manual/olmo3/check_olmo3_megatron.py --work-dir /tmp/olmo3-check

The sequences are longer than the sliding window and than the YaRN original context, so both
the window and the per-layer RoPE are exercised. Downloads nothing.
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.bridge import AutoBridge
from megatron.core import parallel_state as mpu
from megatron.core import tensor_parallel
from megatron.core.packed_seq_params import PackedSeqParams
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, Olmo3Config

import miles_plugins.megatron_bridge  # noqa: F401  (registers the Olmo-3 bridge)
from tests.manual.olmo3.hf_reference import hf_reference_logits

TINY_CONFIG = {
    "architectures": ["Olmo3ForCausalLM"],
    "model_type": "olmo3",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "hidden_act": "silu",
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "num_hidden_layers": 4,
    "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
    "sliding_window": 16,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-6,
    "rope_theta": 500000,
    "rope_scaling": {
        "rope_type": "yarn", "factor": 8.0, "original_max_position_embeddings": 32,
        "beta_fast": 32.0, "beta_slow": 1.0, "attention_factor": 1.2079441541679836,
    },
    "tie_word_embeddings": False,
    "vocab_size": 1000,
    "pad_token_id": 999,
    "eos_token_id": 998,
    "dtype": "bfloat16",
}


def _initialize():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    mpu.initialize_model_parallel(tensor_model_parallel_size=dist.get_world_size())
    tensor_parallel.model_parallel_cuda_manual_seed(41)


def _models(work_dir: Path):
    torch.manual_seed(41)
    config = Olmo3Config.from_dict(TINY_CONFIG)
    reference = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).cuda().eval()
    with torch.no_grad():  # random non-unit norm weights, so a swapped or mis-sharded norm shows up
        for name, param in reference.named_parameters():
            if "norm" in name:
                param.uniform_(0.5, 1.5)
    if dist.get_rank() == 0:
        reference.save_pretrained(work_dir / "base")
        (work_dir / "base" / "config.json").write_text(json.dumps(TINY_CONFIG))
    dist.barrier()
    bridge = AutoBridge.from_hf_pretrained(str(work_dir / "base"), torch_dtype=torch.bfloat16)
    provider = bridge.to_megatron_provider(load_weights=False)
    provider.tensor_model_parallel_size = dist.get_world_size()
    provider.pipeline_model_parallel_size = 1
    provider.context_parallel_size = 1
    provider.sequence_parallel = False
    provider.gradient_accumulation_fusion = False
    provider.attention_dropout = 0.0
    provider.finalize()
    model = provider.provide_distributed_model(wrap_with_ddp=False)
    bridge.load_hf_weights(model)
    return reference, bridge, model


def _gather_last_dim(tensor: torch.Tensor) -> torch.Tensor:
    shards = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(shards, tensor.contiguous())
    return torch.cat(shards, dim=-1).float()


def _gather_vocab(logits: torch.Tensor, vocab: int) -> torch.Tensor:
    return _gather_last_dim(logits)[..., :vocab]


def _unwrap(module):
    while hasattr(module, "module"):  # Float16Module / DDP wrappers
        module = module.module
    return module


def _megatron_logits(model, input_ids, packed_seq_params=None, position_ids=None):
    if position_ids is None:
        position_ids = torch.arange(input_ids.shape[1], device=input_ids.device)[None]
    logits = model[0](
        input_ids=input_ids, position_ids=position_ids, attention_mask=None, packed_seq_params=packed_seq_params
    )
    return logits


def _check_logits(reference, model, vocab):
    generator = torch.Generator(device="cuda").manual_seed(7)
    input_ids = torch.randint(0, vocab - 2, (1, 96), device="cuda", generator=generator)
    with torch.no_grad():
        expected = hf_reference_logits(reference, input_ids)
        unpatched = reference(input_ids=input_ids).logits.float()
        actual = _gather_vocab(_megatron_logits(model, input_ids), vocab)
    diff = (actual - expected).abs()
    report = {"max_abs": diff.max().item(), "mean_abs": diff.mean().item(),
              "reference_mean_abs": expected.abs().mean().item(),
              "hf_unpatched_vs_reference_max_abs": (unpatched - expected).abs().max().item()}
    assert report["max_abs"] < 0.15 and report["mean_abs"] < 0.02, report
    return report


def _check_packed(reference, model, vocab):
    """Two sequences packed as THD, as Miles trains; each must match its own HF forward."""
    generator = torch.Generator(device="cuda").manual_seed(8)
    lengths = (40, 72)
    sequences = [torch.randint(0, vocab - 2, (1, n), device="cuda", generator=generator) for n in lengths]
    cu = torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32, device="cuda")
    params = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=max(lengths), max_seqlen_kv=max(lengths)
    )
    position_ids = torch.cat([torch.arange(n, device="cuda") for n in lengths])[None]
    with torch.no_grad():
        packed = _gather_vocab(_megatron_logits(model, torch.cat(sequences, dim=1), params, position_ids), vocab)
        expected = torch.cat([hf_reference_logits(reference, s) for s in sequences], dim=1)
    diff = (packed - expected).abs()
    report = {"max_abs": diff.max().item(), "mean_abs": diff.mean().item(),
              "reference_mean_abs": expected.abs().mean().item(), "megatron_mean_abs": packed.abs().mean().item()}
    assert report["max_abs"] < 0.15 and report["mean_abs"] < 0.02, report
    return report


def _check_qk_norm_grads(reference, model, vocab):
    """Gradients reach the TP-sharded full-width norm weights as in HF (exercises the all-reduce backward)."""
    generator = torch.Generator(device="cuda").manual_seed(9)
    input_ids = torch.randint(0, vocab - 2, (1, 48), device="cuda", generator=generator)
    probe = torch.randn(1, 48, vocab, device="cuda", generator=generator)
    reference.zero_grad(set_to_none=True)
    (hf_reference_logits(reference, input_ids) * probe).sum().backward()
    model[0].zero_grad(set_to_none=True)
    logits = _megatron_logits(model, input_ids)
    tp, rank = dist.get_world_size(), dist.get_rank()
    width = logits.shape[-1]
    local_probe = torch.nn.functional.pad(probe, (0, width * tp - vocab))[..., rank * width : (rank + 1) * width]
    (logits.float() * local_probe).sum().backward()
    worst = 0.0
    for layer, hf_layer in zip(_unwrap(model[0]).decoder.layers, reference.model.layers, strict=True):
        for mine, theirs in ((layer.self_attention.q_layernorm, hf_layer.self_attn.q_norm),
                             (layer.self_attention.k_layernorm, hf_layer.self_attn.k_norm)):
            gathered = _gather_last_dim(mine.weight.grad)
            expected = theirs.weight.grad.float()
            worst = max(worst, ((gathered - expected).norm() / expected.norm()).item())
    assert worst < 0.05, worst
    return {"max_relative_grad_error": worst}


def _check_round_trip(bridge, model, work_dir: Path):
    """The export Miles uses for SGLang weight sync and HF snapshots returns every tensor bit-exactly."""
    original = {}
    for path in sorted((work_dir / "base").glob("*.safetensors")):
        original |= load_file(path)
    exported = {name: tensor.cpu() for name, tensor in bridge.export_hf_weights(model, cpu=True)}
    assert set(exported) == set(original), sorted(set(exported) ^ set(original))
    mismatched = [name for name in original if not torch.equal(exported[name].to(original[name].dtype), original[name])]
    assert not mismatched, mismatched
    return {"tensors": len(original), "bitwise_equal": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    _initialize()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    reference, bridge, model = _models(args.work_dir)
    vocab = TINY_CONFIG["vocab_size"]
    results = {
        "tp": dist.get_world_size(),
        "logits": _check_logits(reference, model, vocab),
        "packed_thd": _check_packed(reference, model, vocab),
        "qk_norm_grads": _check_qk_norm_grads(reference, model, vocab),
        "round_trip": _check_round_trip(bridge, model, args.work_dir),
    }
    if dist.get_rank() == 0:
        print(json.dumps(results, indent=2), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
