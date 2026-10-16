"""Olmo-3 checkpoint parity: SGLang rollouts, HF reference and Megatron (bridge) per-token log-probs.

Stages share a work directory and run one at a time (each needs its own GPUs):
  python tests/manual/olmo3/check_olmo3_parity.py sglang --model /path/Olmo-3-7B-Instruct --work-dir W [--deterministic]
  python tests/manual/olmo3/check_olmo3_parity.py hf --model ... --work-dir W
  torchrun --nproc-per-node=N tests/manual/olmo3/check_olmo3_parity.py megatron --model ... --work-dir W [--export-dir E]

Run sglang (and optionally sglang --deterministic) first, then hf, compare-sglang and megatron.
The sglang stage renders 16 fixed math prompts with the study prompt builder (non-thinking),
samples responses and records decode log-probs, then appends two long teacher-forced
sequences (> 4096 tokens, past the sliding window) and records SGLang prefill log-probs
for every sequence. The hf and megatron stages score the same tokens and report max/mean
absolute differences against the HF reference (plain RoPE on sliding layers).
"""

import argparse
import json
import os
from pathlib import Path

import torch

PROBLEMS = [
    "What is 17 times 23?",
    "Solve for x: 3x + 7 = 31.",
    "What is the sum of the first 20 positive integers?",
    "A rectangle has perimeter 30 and length 9. What is its area?",
    "What is the greatest common divisor of 84 and 126?",
    "How many positive divisors does 60 have?",
    "Compute 2^10 - 3^5.",
    "What is the remainder when 1234 is divided by 7?",
    "If f(x) = x^2 - 4x + 1, what is f(5)?",
    "What is the least common multiple of 12 and 18?",
    "A train travels 180 km in 2.5 hours. What is its average speed in km/h?",
    "How many ways can 4 distinct books be arranged on a shelf?",
    "What is 15% of 240?",
    "Find the positive solution of x^2 - 5x - 14 = 0.",
    "What is the sum of the interior angles of a hexagon, in degrees?",
    "Simplify (3/4) + (5/6) as a fraction in lowest terms.",
]
LONG_TOKENS = (4608, 6144)


def _sglang(args):
    import sglang
    from transformers import AutoTokenizer

    from miles.utils.opsd_prompts import make_study_prefixes

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prefixes = [list(make_study_prefixes(tokenizer, problem=p, context=None).student_ids) for p in PROBLEMS]
    engine = sglang.Engine(
        model_path=args.model,
        json_model_override_args=json.dumps({"architectures": ["Olmo2ForCausalLM"]}),
        mem_fraction_static=0.6, enable_deterministic_inference=args.deterministic,
        sampling_backend="pytorch", random_seed=17, log_level="error",
    )
    sampling = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_new_tokens": args.max_new_tokens}
    outputs = engine.generate(input_ids=prefixes, sampling_params=sampling, return_logprob=True)
    sequences, decode = [], []
    for prefix, output in zip(prefixes, outputs, strict=True):
        response = [token for _, token, _ in output["meta_info"]["output_token_logprobs"]]
        sequences.append({"tokens": prefix + response, "prompt_length": len(prefix)})
        decode.append([logprob for logprob, _, _ in output["meta_info"]["output_token_logprobs"]])
    pool = [token for sequence in sequences for token in sequence["tokens"]]
    for length in LONG_TOKENS:
        tokens = (pool * (length // len(pool) + 1))[:length]
        sequences.append({"tokens": tokens, "prompt_length": 1})
    prefill = engine.generate(
        input_ids=[s["tokens"] for s in sequences], sampling_params={"max_new_tokens": 1, "temperature": 0.0},
        return_logprob=True, logprob_start_len=0,
    )
    engine.shutdown()
    result = {
        "sequences": sequences,
        "decode_logprobs": decode,
        # input_token_logprobs[i] scores token i given tokens[:i]; the first entry is undefined.
        "prefill_logprobs": [[lp for lp, _, _ in out["meta_info"]["input_token_logprobs"]][1:] for out in prefill],
        "finish_reasons": [out["meta_info"]["finish_reason"] for out in outputs],
    }
    name = "sglang-deterministic.json" if args.deterministic else "sglang.json"
    (args.work_dir / name).write_text(json.dumps(result))
    lengths = [len(s["tokens"]) for s in sequences]
    print(json.dumps({"sequences": len(sequences), "max_tokens": max(lengths),
                      "finish_reasons": sorted(set(json.dumps(r) for r in result["finish_reasons"]))}))


def _token_logprobs(logits: torch.Tensor, tokens: list[int]) -> torch.Tensor:
    """log p(tokens[i+1] | tokens[:i+1]) from [seq, vocab] logits."""
    target = torch.tensor(tokens[1:], device=logits.device)
    return logits[:-1].float().log_softmax(-1).gather(-1, target[:, None])[:, 0].cpu()


def _hf(args):
    from transformers import AutoModelForCausalLM

    from tests.manual.olmo3.hf_reference import hf_reference_logits

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.eval()
    report = {}
    for run in _sglang_runs(args.work_dir):
        sequences = json.loads(run.read_text())["sequences"]
        reference, unpatched = [], []
        with torch.no_grad():
            for sequence in sequences:
                input_ids = torch.tensor([sequence["tokens"]], device="cuda")
                reference.append(_token_logprobs(hf_reference_logits(model, input_ids)[0], sequence["tokens"]))
                unpatched.append(_token_logprobs(model(input_ids=input_ids).logits[0], sequence["tokens"]))
        torch.save({"reference": reference, "unpatched": unpatched}, run.with_suffix(".hf.pt"))
        report[run.name] = {"hf_unpatched_vs_reference": _compare(unpatched, reference, sequences)}
    print(json.dumps(report, indent=2))


def _sglang_runs(work_dir: Path) -> list[Path]:
    return sorted(work_dir.glob("sglang*.json"))


def _compare(candidate, reference, sequences, *, response_only=False):
    diffs = []
    for c, r, s in zip(candidate, reference, sequences, strict=True):
        c, r = torch.as_tensor(c, dtype=torch.float32), torch.as_tensor(r, dtype=torch.float32)
        start = s["prompt_length"] - 1 if response_only else 0
        diffs.append((c[start:] - r[start:]).abs())
    flat = torch.cat(diffs)
    return {"max_abs": flat.max().item(), "mean_abs": flat.mean().item(), "tokens": flat.numel()}


def _compare_sglang(args):
    report = {}
    for path in _sglang_runs(args.work_dir):
        run = json.loads(path.read_text())
        sequences = run["sequences"]
        reference = torch.load(path.with_suffix(".hf.pt"))["reference"]
        short = len(run["decode_logprobs"])
        report[path.name] = {
            "decode_vs_hf": _compare(
                [torch.tensor(d) for d in run["decode_logprobs"]],
                [r[s["prompt_length"] - 1 :] for r, s in zip(reference[:short], sequences[:short], strict=True)],
                [{"prompt_length": 1}] * short,
            ),
            "prefill_vs_hf": _compare(run["prefill_logprobs"], reference, sequences),
            "prefill_vs_hf_long": _compare(run["prefill_logprobs"][short:], reference[short:], sequences[short:]),
        }
    print(json.dumps(report, indent=2))


def _megatron(args):
    import torch.distributed as dist
    from megatron.bridge import AutoBridge
    from megatron.core import parallel_state as mpu
    from megatron.core import tensor_parallel
    from safetensors.torch import load_file

    import miles_plugins.megatron_bridge  # noqa: F401  (registers the Olmo-3 bridge)

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    tp = dist.get_world_size()
    mpu.initialize_model_parallel(tensor_model_parallel_size=tp)
    tensor_parallel.model_parallel_cuda_manual_seed(17)
    bridge = AutoBridge.from_hf_pretrained(args.model, torch_dtype=torch.bfloat16)
    provider = bridge.to_megatron_provider(load_weights=False)
    provider.tensor_model_parallel_size = tp
    provider.pipeline_model_parallel_size = 1
    provider.context_parallel_size = 1
    provider.sequence_parallel = False
    provider.gradient_accumulation_fusion = False
    provider.attention_dropout = 0.0
    provider.finalize()
    model = provider.provide_distributed_model(wrap_with_ddp=False)
    bridge.load_hf_weights(model)
    model[0].eval()
    run = args.work_dir / "sglang.json"
    sequences = json.loads(run.read_text())["sequences"]
    vocab = bridge.hf_pretrained.config.vocab_size
    scores = []
    with torch.no_grad():
        for sequence in sequences:
            input_ids = torch.tensor([sequence["tokens"]], device="cuda")
            position_ids = torch.arange(input_ids.shape[1], device="cuda")[None]
            local = model[0](input_ids=input_ids, position_ids=position_ids, attention_mask=None)[0]
            shards = [torch.empty_like(local) for _ in range(tp)]
            dist.all_gather(shards, local.contiguous())
            scores.append(_token_logprobs(torch.cat(shards, dim=-1)[:, :vocab], sequence["tokens"]))
    report = {"tp": tp}
    if dist.get_rank() == 0:
        reference = torch.load(run.with_suffix(".hf.pt"))["reference"]
        report["megatron_vs_hf"] = _compare(scores, reference, sequences)
        report["megatron_vs_hf_long"] = _compare(scores[16:], reference[16:], sequences[16:])
        torch.save(scores, args.work_dir / f"megatron-tp{tp}.pt")
    original = {}
    for path in sorted(Path(args.model).glob("*.safetensors")):
        original |= load_file(path)
    mismatched = [
        name for name, tensor in bridge.export_hf_weights(model, cpu=True)
        if not torch.equal(tensor.to(original[name].dtype), original.pop(name))
    ]
    report["export_mismatched_tensors"] = mismatched
    report["export_missing_tensors"] = sorted(original)
    if args.export_dir is not None:
        bridge.save_hf_pretrained(model, str(args.export_dir))
        dist.barrier()
        if dist.get_rank() == 0:
            reloaded = {}
            for path in sorted(args.export_dir.glob("*.safetensors")):
                reloaded |= load_file(path)
            source = {}
            for path in sorted(Path(args.model).glob("*.safetensors")):
                source |= load_file(path)
            report["saved_export_bitwise_equal"] = set(reloaded) == set(source) and all(
                torch.equal(reloaded[k], source[k]) for k in source
            )
    if dist.get_rank() == 0:
        print(json.dumps(report, indent=2), flush=True)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sglang", "hf", "compare-sglang", "megatron"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    {"sglang": _sglang, "hf": _hf, "compare-sglang": _compare_sglang, "megatron": _megatron}[args.stage](args)


if __name__ == "__main__":
    main()
