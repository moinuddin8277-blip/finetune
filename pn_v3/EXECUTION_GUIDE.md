# Power Native v3 — Execution Guide
# Lightning AI (testing) → Azure A100 (production)

## Quick Start (Lightning AI)

### Step 1 — Clone data repo
```bash
git clone https://github.com/Vsravanthi02/pbi_dataset \
  /teamspace/studios/this_studio/pbi_dataset
```

### Step 2 — Set up project
```bash
cd /teamspace/studios/this_studio
# Upload or clone this pipeline project
pip install -r requirements.txt
```

### Step 3 — Configure
Edit `configs/training_config.yaml` — change ONLY these 2 values:
```yaml
data:
  github:
    enabled: false
  local:
    raw_dir: "/teamspace/studios/this_studio/pbi_dataset/new_pipeline_output_without_description/pipeline_output"
```

Copy `.env.template` → `.env`:
```
ANTHROPIC_API_KEY=sk-ant-your-key   # for benchmark vs Claude Sonnet 4.6
```

### Step 4 — Run
```bash
# Full pipeline (all 6 steps)
python train_pipeline.py --config configs/training_config.yaml

# Skip baseline for faster dev iteration
python train_pipeline.py --config configs/training_config.yaml --skip_baseline

# Resume from checkpoint
python train_pipeline.py --config configs/training_config.yaml \
  --resume_from_checkpoint outputs/checkpoints/checkpoint-2500
```

---

## Pipeline Steps

| Step | What happens | Time |
|---|---|---|
| STEP 1 | Tokenization: GitHub data + schema JSONL + PDFs → ChatML splits | ~10-30 min |
| STEP 2 | Model loading: Qwen2.5-Coder-7B 8-bit + Unsloth QLoRA | ~5 min |
| STEP 3a | Baseline eval: 10 benchmark prompts → DAX/MQuery/Visual metrics | ~15 min |
| STEP 3b | Benchmark eval: Claude Sonnet 4.6 on 10 prompts (API) | ~5 min |
| STEP 4 | QLoRA fine-tuning: SFTTrainer + callbacks → checkpoints | ~2-4 hours |
| STEP 5 | Post-FT eval: same 10 prompts on fine-tuned model | ~15 min |
| STEP 6 | MLflow artifact registration | ~2 min |

---

## View results in MLflow UI

```bash
mlflow ui --port 5000
# Open http://localhost:5000
# Experiments → powernative-qwen25-finetune → Metrics
```

On Azure ML Studio: Jobs → [job name] → Metrics / Outputs / Params

### What you'll see in MLflow UI

**Metrics tab:**
- `train/final_loss`, `eval/perplexity` — training quality
- `eval/baseline/dax/f1_score`, `eval/baseline/dax/codebleu` — baseline scores
- `eval/benchmark/dax/f1_score` — Claude Sonnet 4.6 ceiling
- `eval/post_ft/dax/f1_score`, `eval/post_ft/dax/codebleu` — after fine-tuning
- `eval/*/ragas/faithfulness` — RAGAS scores (Claude as judge)
- `hw/gpu_memory_used_gb`, `hw/tokens_per_second` — hardware telemetry

**Outputs tab:**
- `lora_adapter/` — LoRA weights + tokenizer
- `evaluation/baseline/responses.json` — per-prompt responses
- `evaluation/post_ft/metric_summary.json` — full metric table
- `acceptance_gates.json` — pass/fail for all hard gates
- `evaluation_comparison.json` — baseline vs post-FT side-by-side

**Params tab:**
- Model config, LoRA hyperparams, training config, quantisation mode

---

## Acceptance Gates (from Azure Eval Framework v1.0)

| Metric | Target | Gate Level |
|---|---|---|
| DAX Pass@1 | > 72% | HARD |
| M-Query Pass@1 | > 68% | HARD |
| DAX CodeBLEU | > 0.60 | HARD |
| RAGAS Faithfulness | > 0.92 | HARD |
| DAX Hallucination Rate | < 5% | HARD |
| DAX Syntax Pass | > 90% | HARD |
| DAX F1 Score | > 0.83 | HARD |
| Empty Output Rate | < 1% | HARD |
| M-Query F1 | > 0.79 | WARN |
| Visual Type Accuracy | > 75% | WARN |

All HARD gates must pass before the adapter is cleared for production.

---

## Run standalone evaluation

```bash
# Baseline only
python src/evaluation/evaluator.py --stage baseline \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --output_dir outputs/results/baseline/

# Post-FT only (after training)
python src/evaluation/evaluator.py --stage post_ft \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --adapter outputs/lora_adapter/ \
  --output_dir outputs/results/post_ft/
```
