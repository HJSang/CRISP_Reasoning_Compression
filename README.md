# CRISP: Compressed Reasoning via Iterative Self-Policy Distillation

This repository contains the code for **CRISP** (**C**ompressed **R**easoning via **I**terative **S**elf-**P**olicy Distillation), an on-policy self-distillation method that teaches reasoning models to think more concisely by distilling their own concise behavior back into their weights — with no ground-truth answers, target token budgets, or difficulty estimators.

**Paper:** [arXiv:2603.05433](https://arxiv.org/abs/2603.05433) | [Repository PDF (v2)](crisp_compressed_reasoning_via_iterative_self_policy_distillation.pdf)

**Authors:** Hejian Sang\*, Yuanda Xu\*, Zhengze Zhou\*, Ran He\*, Zhipeng Wang, Jiachen Sun

**Related write-up:** [Scorer Choice in Math Reasoning Evaluation](https://zhengzezhou.github.io/math-scorer-choice/) — a four-policy decomposition of how verifier choice (answer-extraction vs. symbolic equivalence) can swing reported MATH-500 accuracy by up to ~80 percentage points on identical generations.

## Key Idea

Reasoning models think out loud, often spending thousands of tokens on problems that need only a fraction of that budget. CRISP uses a simple loop: *ask the model to be concise, then teach it to do so without being asked*.

- **Student:** The model conditioned on the original prompt (no conciseness instruction).
- **Teacher:** A stop-gradient copy of the same model conditioned on a conciseness instruction, served **colocated** via LoRA adapters (no separate teacher GPU or server required).
- **Objective:** Per-token reverse KL divergence $\mathrm{KL}(\pi_{\text{student}} \,\|\, \pi_{\text{teacher}})$ on the student's own on-policy rollouts (top-$k$ + exact rest-of-vocabulary bucket in Miles, full-vocabulary in the original VERL pipeline), with optional periodic teacher refresh.

## Results (7 Models, Dense / MoE / Hybrid)

All results use the uniform **v1** conciseness instruction under the paper's dual-path math grader (`Answer:` line **or** `\boxed{}`, symbolically verified). `Red.` is mean response-token reduction relative to each model's base baseline; `4-Set Avg` averages across MATH-500, AIME 2024, AIME 2025, and GPQA-Diamond. Full per-dataset CIs, prompt-budget Pareto sweeps, and teacher-refresh ablations are in the paper (`arXiv:2603.05433`).

| Model (Architecture, Budget) | Method | MATH-500 (Acc / Red.) | AIME 2024 (Acc / Red.) | AIME 2025 (Acc / Red.) | GPQA-D (Acc / Red.) | 4-Set Avg (ΔAcc / Red.) |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3-8B** (Dense, 30K) | Base | 96.9 / — | 74.2 / — | **68.8** / — | **58.7** / — | 0.0 / — |
| | Concise prompt | 95.9 / **44.5%** | 74.2 / 23.0% | 63.3 / 16.8% | 57.7 / **35.8%** | −1.9 / **30.0%** |
| | **CRISP** | **96.9** / 29.5% | **75.4** / **24.4%** | 65.4 / **21.3%** | 56.6 / 34.4% | **−1.0** / 27.4% |
| **Qwen3-14B** (Dense, 30K) | Base | **96.4** / — | **80.8** / — | **72.5** / — | **63.6** / — | 0.0 / — |
| | Concise prompt | 96.3 / **54.3%** | 73.8 / **31.4%** | 67.1 / **28.2%** | 62.3 / **39.1%** | −3.5 / **38.3%** |
| | **CRISP** | 96.1 / 41.1% | 76.3 / 26.7% | 67.1 / 24.4% | 60.0 / 38.2% | **−3.5** / 32.6% |
| **Qwen3-30B-A3B** (MoE, 30K) | Base | **96.5** / — | **79.6** / — | 70.8 / — | 60.2 / — | 0.0 / — |
| | Concise prompt | 96.2 / **45.9%** | 77.9 / **28.1%** | 66.7 / **23.4%** | 60.4 / **37.2%** | −1.5 / **33.6%** |
| | **CRISP** | 95.2 / 27.0% | 77.5 / 21.5% | **71.7** / 17.8% | **62.1** / 29.8% | **−0.2** / 24.0% |
| **Qwen3.8-27B** (Hybrid GDN Dense, 64K) | Base | **99.1** / — | **96.7** / — | **97.9** / — | 89.4 / — | 0.0 / — |
| | Concise prompt | 98.7 / 54.5% | 95.8 / 50.8% | 94.2 / 37.4% | 89.8 / 33.7% | −1.2 / 44.1% |
| | **CRISP** | 98.7 / 36.5% | 96.3 / 30.9% | 96.3 / 22.5% | **90.0** / 19.6% | **−0.5** / 27.4% |
| | **CRISP (2.0×)** | 98.2 / **64.2%** | 94.6 / **53.5%** | 94.6 / **43.7%** | 89.1 / **38.8%** | −1.6 / **50.1%** |
| **Qwen3.6-35B-A3B** (Hybrid GDN MoE, 64K) | Base | **98.9** / — | **90.0** / — | **87.5** / — | **82.7** / — | 0.0 / — |
| | Concise prompt | 98.0 / **40.0%** | 85.4 / 37.9% | 79.6 / **27.8%** | 81.3 / **32.9%** | −3.7 / **34.7%** |
| | **CRISP** | 98.5 / 26.1% | 86.7 / **40.8%** | 85.4 / 26.3% | **82.7** / 30.1% | **−1.5** / 30.8% |
| **GLM-5.3-Flash** (KDA+DSA MoE, 64K) | Base | **98.3** / — | **94.6** / — | **93.8** / — | 90.4 / — | 0.0 / — |
| | Concise prompt | 94.9 / **61.8%** | 85.8 / **32.0%** | 82.1 / 13.9% | **90.5** / **34.5%** | −5.9 / **35.5%** |
| | **CRISP** | 97.1 / 39.1% | 90.4 / 30.9% | 84.6 / **20.5%** | 89.3 / 24.8% | **−3.9** / 28.8% |
| **DeepSeek-V4.1** (MLA+CSA MoE, 64K) | Base | **99.1** / — | **100.0** / — | **99.6** / — | 90.9 / — | 0.0 / — |
| | Concise prompt | 98.6 / **46.7%** | 96.7 / **38.7%** | 97.9 / **35.6%** | 90.4 / **40.9%** | −1.5 / **40.5%** |
| | **CRISP** | 99.0 / 41.3% | 99.2 / 31.2% | 98.8 / 33.9% | **91.5** / 39.4% | **−0.3** / 36.4% |

**Key Takeaways:**
- **Beats prompting on hard math across all 7 models:** On pooled AIME 2024+2025, CRISP outperforms the identical inference-only concise prompt on **7/7** models by **+1.3 to +3.5 pts** (avg **+2.2 pts**), with zero compression-prompt overhead at inference.
- **Scales cleanly to frontier MoE & hybrid models:** On DeepSeek-V4.1, CRISP cuts output length by **36.4%** within **0.3 pts** of base on the 4-set average; on Qwen3.8-27B, it reaches **50.1% (2.0×)** compression at **−1.6 pts** average drop.
- **Stronger accuracy–length tradeoff than prompting:** Prompt-budget sweeps saturate in a narrow length band, whereas CRISP tunes compression continuously in weight space.
- **Baselines on Qwen3-8B (30K):** Inference-only `NoWait` (`logit_bias=-100`) drops **−7.31 pts @ 23.1% red.** (vs. CRISP **+6.26 pts**, AIME-60 **+12.71 pts**, **+4.3 pp** more reduction). An unmatched aggressive `DLER`-style GRPO baseline (full-param, GT labels, 4K rollout cap) drops **−9.01 pts @ 62.8% red.**

## Recommended Codebase: CRISP on Miles

New experiments use the vendored [Miles source](miles/) pinned to upstream commit `c6cf9c93692bc8cebdcea8188067c7e585adb3d7` (recorded in [CRISP_UPSTREAM.json](miles/CRISP_UPSTREAM.json), license and notices preserved). Make changes directly under `miles/` — see [docs/miles-development.html](docs/miles-development.html) for workflow conventions.

### Quick Start (LoRA, Colocated Teacher)

`miles/scripts/run_crisp.py` defaults to `--train-mode lora` (`rank=16`, `alpha=32`, `lr=5e-6`, `all-linear`). The colocated rollout engines double as the teacher with radix cache disabled (`--sglang-disable-radix-cache`), so no extra teacher GPU is needed. Pass `--train-mode full` or `--teacher-model-name` to run a dedicated teacher server on `--teacher-gpu`.

```bash
cd miles

# 1. Prepare paired student/teacher prompts (v1 uniform or v2 difficulty-aware)
python tools/opsd/prepare_crisp.py \
    --input dapo_math_17k_crisp_train_full_vocab_v2.parquet \
    --output /root/datasets/crisp-concise.jsonl \
    --tokenizer /root/models/Qwen3-8B

# 2. Train CRISP (optional: add --checkpoint-service --save-upload-uri s3://bucket/prefix)
python scripts/run_crisp.py \
    --model-dir /root/models \
    --data-dir /root/datasets \
    --num-rollout 100

# 3. Merge the saved LoRA adapter into its base HF checkpoint for long-context evaluation
python tools/opsd/merge_lora.py \
    --base /root/models/Qwen3-8B \
    --adapter /root/runs/<run-id>/checkpoints/iter_0000049/adapter \
    --output /root/merged/<run-id>-s49

# 4. Evaluate with the dual-path math grader
PYTHONPATH=. python tools/opsd/evaluate_crisp.py \
    --model /root/merged/<run-id>-s49 \
    --data ../workspace/data/MATH-500/test.jsonl \
    --urls http://127.0.0.1:31000 \
    --output /root/eval/results/math500.json
```

*(Note: Miles uses top-k reverse KL over `--teacher-top-k` tokens, default `128`, plus one exact rest-of-vocabulary bucket; pass `--teacher-top-k 0` to switch to sampled-token OPD. Passing `--checkpoint-service` enables manifest-backed LoRA saving/resuming and optional S3/GCS upload via `--save-upload-uri`.)*

### Additional CRISP Scripts & Variants

| Entry point | Purpose |
|---|---|
| `miles/scripts/run_crisp.py` | Main single-turn CRISP launcher (LoRA default, full-param, cross-model teacher, optional GRPO + CRISP, late-anchor weighting) |
| `miles/scripts/run_glm5_3_flash_lora.py` / `miles/scripts/run_deepseek_v4_1.py` | Frontier MoE launchers with `--crisp-data`, `--crisp-teacher-update-interval`, and checkpoint-service flags |
| `miles/miles/rollout/crisp_multiturn.py` & `miles/scripts/run_crisp_multiturn.py` | Experimental multi-turn tool-calling CRISP (`--placement sys\|every\|last`, `--reasoning-only` / `--no-reasoning-only`) on the ReTool v2 Python sandbox |
| `miles/miles/rollout/crisp_routed.py` | Correctness-routed teacher using `dual_path_math` (compresses correct trajectories, anchors wrong ones) |
| `miles/tools/opsd/q8b_baselines.py` & `miles/tools/opsd/dler_rm.py` | Context-distillation SFT (`--mode sft`) and DLER-style GRPO (`--mode dler`) baseline launchers |
| `miles/tools/opsd/merge_lora.py` | Merge PEFT LoRA adapter (`iter_N/adapter`) into base HF weights |
| `miles/tools/opsd/prepare_crisp_mix.py` & `curate_crisp.py` | Build mixed math + tool-calling datasets and curate CRISP rows |

## Repository Structure

```text
CRISP_Reasoning_Compression/
├── miles/                                 # Vendored Miles (c6cf9c93) with CRISP recipes
│   ├── scripts/
│   │   ├── run_crisp.py                   # Single-turn CRISP launcher (LoRA default)
│   │   ├── run_crisp_multiturn.py         # Multi-turn CRISP launcher (sys / every / last)
│   │   ├── run_glm5_3_flash_lora.py       # GLM-5.3-Flash LoRA + CRISP launcher
│   │   └── run_deepseek_v4_1.py           # DeepSeek-V4.1 LoRA + CRISP launcher
│   ├── miles/
│   │   ├── rollout/crisp.py               # Single-turn & Harbor rollout + LoRA teacher refresh
│   │   ├── rollout/crisp_multiturn.py     # Multi-turn placement & reasoning-only masking
│   │   ├── rollout/crisp_routed.py        # Correctness-routed teacher
│   │   ├── rollout/rm_hub/dual_path_math.py
│   │   └── backends/training_utils/loss/hub/crisp_topk.py
│   └── tools/opsd/                        # Data prep, LoRA merge, eval, and baseline scripts
├── docs/                                  # HTML development notes & study reports
└── workspace/                             # Original paper pipeline (VERL, full-vocab KL)
    ├── config/prompts.json                # Prompt templates (student, teacher, length prune)
    ├── data/                              # Dataset layouts (DAPO-Math, MATH-500, AIME24/25)
    ├── execution-configs/                 # Original Qwen3-8B / 14B ablation configs
    ├── scripts/sft/train_opsd.sh          # Original VERL launch script
    └── src/                               # Data processing & hybrid OPSD trainer/worker
```

## Model Checkpoints (Earlier v1/v2 Releases)

Released full-weight checkpoints from the earlier paper runs are hosted at [huggingface.co/pb09204048](https://huggingface.co/pb09204048/models) (`pb09204048/CRISP` holds the DAPO-Math training prompts with v1/v2 conciseness columns):

| Base model | v1 (uniform) | v2 (difficulty-aware) |
|---|---|---|
| Qwen3-8B | [CRISP-Qwen3-8B-v1](https://huggingface.co/pb09204048/CRISP-Qwen3-8B-v1) | [CRISP-Qwen3-8B-v2](https://huggingface.co/pb09204048/CRISP-Qwen3-8B-v2) |
| Qwen3-14B | [CRISP-Qwen3-14B-v1](https://huggingface.co/pb09204048/CRISP-Qwen3-14B-v1) | [CRISP-Qwen3-14B-v2](https://huggingface.co/pb09204048/CRISP-Qwen3-14B-v2) |
| DeepSeek-R1-Distill-Llama-8B | [CRISP-DeepSeek-R1-Distill-Llama-8B-v1](https://huggingface.co/pb09204048/CRISP-DeepSeek-R1-Distill-Llama-8B-v1) | [CRISP-DeepSeek-R1-Distill-Llama-8B-v2](https://huggingface.co/pb09204048/CRISP-DeepSeek-R1-Distill-Llama-8B-v2) |

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "pb09204048/CRISP-Qwen3-8B-v2"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

prompt = 'Find all real numbers x such that x^3 - 6x^2 + 11x - 6 = 0.\n\nRemember to put your answer on its own line after "Answer:".'
inputs = tok.apply_chat_template(
    [{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt"
).to(model.device)
out = model.generate(inputs, max_new_tokens=30000, temperature=0.6, top_p=0.95, top_k=20)
print(tok.decode(out[0][inputs.shape[1]:], skip_special_tokens=True))
```

## Original Paper Pipeline (`workspace/`, VERL)

The original full-vocabulary KL pipeline under `workspace/` assumes a compatible [VERL](https://github.com/volcengine/verl) checkout at `./verl` (not vendored here) and 8× 80GB GPUs:

```bash
# 1. Process eval & training splits
cd workspace/src/data
python process_eval_data.py --data_dir ../../data --output_dir ../../data/processed

# 2. Generate paired student/teacher length-pruning prompts
python prepare_length_prune_data.py batch \
    --input-parquet ../../data/DAPO-Math-17k-dedup/distinct-prompts-with-rewards.parquet \
    --output-root ../../data

# 3. Launch OPSD training (see workspace/execution-configs/ for ablation presets)
cd ../../..
MODEL_PATH=/path/to/Qwen3-8B \
SD_PROMPTS_PATH=./workspace/data/length_prune_concise/self_distill_prompts.parquet \
SD_VAL_PROMPTS_PATH=./workspace/data/length_prune_concise/self_distill_prompts_val.parquet \
OPSD_LOSS_TYPE=reverse_kl TEACHER_UPDATE_FREQ=50 LEARNING_RATE=1e-6 \
SD_TEMPERATURE=1.0 SD_TOP_P=1.0 SD_MAX_TOKENS=8192 SFT_MAX_LENGTH=10240 \
TRAIN_BATCH_SIZE=32 MICRO_BATCH_SIZE=2 TP_SIZE=2 ULYSSES_SP_SIZE=4 \
MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=30000 VAL_MAX_TOKENS=30000 \
USE_LIGER=true CHECK_STRUCTURE=false TOTAL_EPOCHS=1 GPU_MEM_UTIL=0.75 \
EXPERIMENT_NAME=opsd_length_prune_concise \
bash workspace/scripts/sft/train_opsd.sh
```

## Acknowledgments

The current LoRA recipe is built on [Miles](https://github.com/radixark/miles) (`c6cf9c93`) and SGLang; the original full-vocabulary pipeline under `workspace/` builds on [VERL](https://github.com/volcengine/verl).

## Citation

```bibtex
@article{sang2025crisp,
  title={CRISP: Compressed Reasoning via Iterative Self-Policy Distillation},
  author={Sang, Hejian and Xu, Yuanda and Zhou, Zhengze and He, Ran and Wang, Zhipeng and Sun, Jiachen},
  journal={arXiv preprint arXiv:2603.05433},
  year={2026}
}
```
