#!/usr/bin/env python3
"""
train_pipeline.py — Power Native Fine-Tuning Pipeline v3
══════════════════════════════════════════════════════════
Platform : Lightning AI (testing) → Azure A100 (production)
Model    : Qwen2.5-Coder-7B-Instruct (8-bit = Q8_0 equivalent)
Benchmark: Claude Sonnet 4.6 (Anthropic API)
Method   : QLoRA via Unsloth (rank=32, alpha=64)
Tracking : MLflow → Azure ML Studio UI

Pipeline:
  STEP 1 → Tokenization     : GitHub/cloned repo + schema JSONL + PDFs → ChatML
  STEP 2 → Model Loading    : Qwen2.5-Coder-7B 8-bit + QLoRA (Unsloth)
  STEP 3a→ Baseline Eval    : Qwen base on 10 benchmark prompts → MLflow
  STEP 3b→ Benchmark Eval   : Claude Sonnet 4.6 on 10 prompts → MLflow
  STEP 4 → Fine-Tuning      : SFTTrainer + callbacks → checkpoints
  STEP 5 → Post-FT Eval     : Qwen + LoRA on 10 prompts → MLflow
  STEP 6 → MLflow Artifacts : adapter, configs, responses, metric summaries

Azure ML Studio UI shows:
  Jobs → Metrics  : train/loss, eval/perplexity, hw/*, eval/baseline/*, eval/post_ft/*
  Jobs → Outputs  : lora_adapter, evaluation responses, metric summaries
  Jobs → Params   : model config, LoRA config, training hyperparams, eval scores

Usage:
  python train_pipeline.py --config configs/training_config.yaml
  python train_pipeline.py --config configs/training_config.yaml --skip_baseline
  python train_pipeline.py --config configs/training_config.yaml \\
    --resume_from_checkpoint outputs/checkpoints/checkpoint-2500
"""

import argparse
import logging
import os
import sys
import threading
from pathlib import Path

import mlflow
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.logging import RichHandler

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(message)s", datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)],
)
logger  = logging.getLogger("powernative")
console = Console()

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

from src.data.github_loader       import load_features
from src.data.schema_loader       import load_all_data_sources
from src.data.validator           import validate_and_split
from src.data.pdf_processor       import process_pdfs
from src.data.tokenizer_pipeline  import load_tokenizer, run_tokenization
from src.data.dataset_builder     import build_dataset
from src.training.model_loader    import load_model_and_tokenizer, save_lora_adapter
from src.training.trainer         import build_trainer
from src.evaluation.evaluator     import (
    run_baseline_evaluation,
    run_benchmark_evaluation,
    run_postft_evaluation,
    log_stage_to_mlflow,
    check_acceptance_gates,
)
from src.monitoring.hardware_monitor import HardwareMonitor, start_hw_monitor_thread
from src.monitoring.mlflow_logger import (
    setup_mlflow_experiment, log_dataset_sha256, log_run_parameters,
    log_eval_decoding_version, register_training_artifacts,
)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _banner(step: str, title: str) -> None:
    console.rule(f"[bold blue]{step}  {title}")


def run_pipeline(
    config_path: str,
    checkpoint_dir: str | None = None,
    adapter_dir: str | None    = None,
    resume_from_checkpoint: str | None = None,
    skip_baseline: bool        = False,
) -> None:
    cfg          = load_config(config_path)
    data_cfg     = cfg.get("data", {})
    model_cfg    = cfg.get("model", {})
    lora_cfg     = cfg.get("lora", {})
    training_cfg = cfg.get("training", {})
    token_cfg    = cfg.get("tokenization", {})
    output_cfg   = cfg.get("output", {})
    prompt_cfg   = cfg.get("prompt", {})
    eval_cfg     = cfg.get("evaluation", {})

    # ── Paths ──────────────────────────────────────────────────────────────
    raw_dir       = data_cfg.get("local", {}).get("raw_dir",       "data/raw")
    processed_dir = data_cfg.get("local", {}).get("processed_dir", "data/processed")
    docs_dir      = data_cfg.get("local", {}).get("docs_dir",      "data/docs")
    schemas_dir   = data_cfg.get("local", {}).get("schemas_dir",   "data/schemas")
    out_ckpt      = checkpoint_dir or training_cfg.get("output_dir", "outputs/checkpoints")
    out_adapter   = adapter_dir    or output_cfg.get("lora_adapter_dir", "outputs/lora_adapter")
    results_dir   = output_cfg.get("results_dir", "outputs/results")
    eval_dec_path = "configs/eval_decoding.yaml"

    for d in [processed_dir, out_ckpt, out_adapter, results_dir,
              f"{results_dir}/baseline", f"{results_dir}/benchmark", f"{results_dir}/post_ft"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    max_length     = token_cfg.get("max_length", 4096)
    system_prompt  = prompt_cfg.get("system_prompt",
        "You are a Power BI engineering assistant. Answer precisely and only with "
        "what is asked.").strip()
    prompt_version = prompt_cfg.get("version", "v1")
    seed           = cfg.get("seed", 42)
    conf_threshold = data_cfg.get("confidence_threshold", 0.7)

    base_model      = model_cfg.get("hf_model_id", "Qwen/Qwen2.5-Coder-7B-Instruct")
    load_in_8bit    = model_cfg.get("load_in_8bit", True) and not model_cfg.get("load_in_4bit", False)
    eval_metrics    = eval_cfg.get("metrics", ["codebleu", "exact_match", "bertscore"])
    run_baseline    = eval_cfg.get("run_baseline", True) and not skip_baseline
    run_benchmark   = eval_cfg.get("run_benchmark", True) and not skip_baseline
    benchmark_model = eval_cfg.get("benchmark_model", "claude-sonnet-4-6")
    benchmark_max   = eval_cfg.get("benchmark_max_samples", 10)
    ragas_enabled   = eval_cfg.get("ragas_enabled", True)

    # API keys
    anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY", "")

    # ── MLflow ────────────────────────────────────────────────────────────
    setup_mlflow_experiment(cfg)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        logger.info("MLflow run ID: %s", run_id)
        logger.info("Azure ML Studio → Jobs → [this job] → Metrics / Outputs / Params")
        log_run_parameters(cfg)
        mlflow.log_param("config_path",  config_path)
        mlflow.log_param("base_model",   base_model)
        mlflow.log_param("quant_mode",   "8-bit Q8_0" if load_in_8bit else "4-bit NF4")
        mlflow.log_param("benchmark",    benchmark_model)
        log_eval_decoding_version(eval_dec_path)

        # ══════════════════════════════════════════════════════════════════
        # STEP 1 — TOKENIZATION
        # Data: GitHub/cloned repo + local schema JSONL + schema PDFs
        # ══════════════════════════════════════════════════════════════════
        _banner("STEP 1", "Tokenization — Data Loading + ChatML Formatting + Token Stats")

        # 1a. Load GitHub features or local cloned repo
        github_paths = load_features(cfg=cfg, output_dir=raw_dir)
        log_dataset_sha256(github_paths)
        logger.info("Features loaded: %s", list(github_paths.keys()))

        # 1b. Merge with local schema JSONL (d3, dax_svg, python, r, vega, vegalite)
        all_paths = load_all_data_sources(cfg, raw_dir, github_paths)
        logger.info("All data sources: %s", list(all_paths.keys()))

        # 1c. Load tokenizer for pre-check
        pre_tokenizer = load_tokenizer(base_model)

        # 1d. Validate + dedup + split
        val_stats = validate_and_split(
            input_paths=all_paths, output_dir=processed_dir,
            tokenizer=pre_tokenizer, max_length=max_length,
            confidence_threshold=conf_threshold,
            train_split=data_cfg.get("train_split", 0.8),
            val_split=data_cfg.get("val_split", 0.1),
            seed=seed,
        )
        logger.info("Validation: %d accepted | train=%d val=%d test=%d | dup=%.2f%%",
                    val_stats["accepted"], val_stats.get("train_count",0),
                    val_stats.get("validation_count",0), val_stats.get("test_count",0),
                    val_stats.get("duplicate_rate_pct",0))

        # 1e. PDF ingestion (schema PDFs + any legacy PBI PDFs)
        all_pdf_sources = data_cfg.get("schema_pdf_sources", []) + data_cfg.get("pdf_sources", [])
        if all_pdf_sources:
            pdf_out   = str(Path(processed_dir) / "pdf_samples.jsonl")
            pdf_count = process_pdfs(
                pdf_dir=docs_dir, pdf_filenames=all_pdf_sources, output_jsonl=pdf_out,
                chunk_tokens=data_cfg.get("pdf_chunk_tokens", 512),
                overlap=data_cfg.get("pdf_chunk_overlap", 64),
                system_prompt=system_prompt,
            )
            if pdf_count > 0:
                _merge_pdf_to_train(pdf_out, processed_dir, seed=seed)
                logger.info("PDF samples merged: %d", pdf_count)

        # 1f. Tokenize and compute stats → MLflow
        token_stats = run_tokenization(
            processed_dir=processed_dir, tokenizer=pre_tokenizer,
            max_length=max_length, system_prompt=system_prompt, output_dir=processed_dir,
        )
        logger.info("Tokenization | train_tokens=%d | val_tokens=%d",
                    token_stats.get("train_stats",{}).get("total_tokens",0),
                    token_stats.get("validation_stats",{}).get("total_tokens",0))
        del pre_tokenizer

        # 1g. Build ChatML HuggingFace DatasetDict
        dataset = build_dataset(
            train_jsonl=str(Path(processed_dir) / "train.jsonl"),
            val_jsonl=str(Path(processed_dir) / "validation.jsonl"),
            system_prompt=system_prompt, output_dir=processed_dir,
            seed=seed, prompt_version=prompt_version,
        )
        logger.info("Dataset: train=%d val=%d", len(dataset["train"]), len(dataset["validation"]))

        # ══════════════════════════════════════════════════════════════════
        # STEP 2 — MODEL LOADING
        # Qwen2.5-Coder-7B-Instruct 8-bit (Q8_0 equivalent) + QLoRA
        # ══════════════════════════════════════════════════════════════════
        _banner("STEP 2", "Model Loading — Qwen2.5-Coder-7B 8-bit + Unsloth QLoRA")
        model, tokenizer = load_model_and_tokenizer(model_cfg, lora_cfg)
        logger.info("Model ready | LoRA rank=%d alpha=%d",
                    lora_cfg.get("r", 32), lora_cfg.get("lora_alpha", 64))

        # ══════════════════════════════════════════════════════════════════
        # STEP 3 — BASELINE + BENCHMARK EVALUATION (before fine-tuning)
        # Uses the 10 official benchmark prompts
        # ══════════════════════════════════════════════════════════════════
        baseline_result  = None
        benchmark_result = None

        if run_baseline:
            _banner("STEP 3a", "Baseline Evaluation — Qwen2.5-Coder-7B Q8_0 on 10 Benchmark Prompts")
            baseline_result = run_baseline_evaluation(
                model_name        = base_model,
                output_dir        = f"{results_dir}/baseline",
                load_in_8bit      = load_in_8bit,
                anthropic_api_key = anthropic_api_key,
                ragas_enabled     = ragas_enabled and bool(anthropic_api_key),
            )
            log_stage_to_mlflow(baseline_result)
            logger.info("Baseline | dax_f1=%s | mquery_f1=%s | dax_codebleu=%s | latency=%.0fms",
                        baseline_result.dax_f1, baseline_result.mquery_f1,
                        baseline_result.dax_codebleu, baseline_result.avg_latency_ms)

            if run_benchmark and anthropic_api_key:
                _banner("STEP 3b", f"Benchmark — {benchmark_model} on {benchmark_max} Prompts")
                benchmark_result = run_benchmark_evaluation(
                    anthropic_api_key = anthropic_api_key,
                    output_dir        = f"{results_dir}/benchmark",
                    model             = benchmark_model,
                    max_samples       = benchmark_max,
                    ragas_enabled     = ragas_enabled,
                )
                log_stage_to_mlflow(benchmark_result)
                logger.info("Benchmark | dax_f1=%s | mquery_f1=%s",
                            benchmark_result.dax_f1, benchmark_result.mquery_f1)
            elif not anthropic_api_key:
                logger.warning("ANTHROPIC_API_KEY not set — benchmark stage skipped")
        else:
            logger.info("Baseline + benchmark skipped (--skip_baseline)")

        # ══════════════════════════════════════════════════════════════════
        # STEP 4 — FINE-TUNING
        # ══════════════════════════════════════════════════════════════════
        _banner("STEP 4", "QLoRA Fine-Tuning — Unsloth + SFTTrainer")

        trainer = build_trainer(
            model=model, tokenizer=tokenizer, dataset=dataset,
            training_cfg=training_cfg, output_dir=out_ckpt,
            max_seq_length=max_length,
            resume_from_checkpoint=resume_from_checkpoint,
        )

        hw_monitor = HardwareMonitor(gpu_index=0)
        stop_hw    = threading.Event()
        hw_thread  = start_hw_monitor_thread(hw_monitor, stop_hw, interval_sec=30)

        logger.info("trainer.train(resume=%s)", resume_from_checkpoint)
        train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)

        stop_hw.set()
        hw_thread.join(timeout=10)

        mlflow.log_metric("train/final_loss",  train_result.training_loss)
        mlflow.log_metric("train/runtime_sec", train_result.metrics.get("train_runtime", 0))
        logger.info("Fine-tuning done | loss=%.4f | runtime=%.0fs",
                    train_result.training_loss, train_result.metrics.get("train_runtime", 0))

        save_lora_adapter(model, tokenizer, out_adapter)

        # ══════════════════════════════════════════════════════════════════
        # STEP 5 — POST-FT EVALUATION
        # Same 10 prompts, same model (Qwen 8-bit) + LoRA adapter
        # ══════════════════════════════════════════════════════════════════
        _banner("STEP 5", "Post-FT Evaluation — Qwen + LoRA on 10 Benchmark Prompts")

        post_ft_result = run_postft_evaluation(
            model_name        = base_model,
            adapter_path      = out_adapter,
            output_dir        = f"{results_dir}/post_ft",
            load_in_8bit      = load_in_8bit,
            anthropic_api_key = anthropic_api_key,
            ragas_enabled     = ragas_enabled and bool(anthropic_api_key),
        )
        log_stage_to_mlflow(post_ft_result)
        logger.info("Post-FT | dax_f1=%s | mquery_f1=%s | dax_codebleu=%s",
                    post_ft_result.dax_f1, post_ft_result.mquery_f1, post_ft_result.dax_codebleu)

        # ── Acceptance gate check ──────────────────────────────────────
        if baseline_result:
            gates = check_acceptance_gates(baseline_result, post_ft_result)
            all_passed = gates.get("_overall_hard_gates_passed", False)
            mlflow.set_tag("acceptance_gates_passed", str(all_passed))
            mlflow.log_dict(gates, "acceptance_gates.json")
            logger.info("Acceptance gates: %s", "ALL PASSED ✓" if all_passed else "⚠ SOME FAILED — check outputs/results/")
            for gate, detail in gates.items():
                if gate.startswith("_"): continue
                status = "✓" if detail.get("passed") else "✗"
                logger.info("  [%s] %s: %.3f (threshold %.2f) [%s]",
                            status, gate,
                            detail.get("value") or 0,
                            detail.get("threshold") or 0,
                            detail.get("level", ""))

        # ══════════════════════════════════════════════════════════════════
        # STEP 6 — MLFLOW ARTIFACTS
        # ══════════════════════════════════════════════════════════════════
        _banner("STEP 6", "MLflow Artifact Registration")

        register_training_artifacts(
            adapter_dir        = out_adapter,
            tokenizer_dir      = out_adapter,
            config_path        = config_path,
            processed_dir      = processed_dir,
            eval_decoding_path = eval_dec_path,
        )

        # Log comparison table
        if baseline_result and post_ft_result:
            comparison = {
                "baseline":  {
                    "model": baseline_result.model_label,
                    "dax_f1": baseline_result.dax_f1,
                    "dax_codebleu": baseline_result.dax_codebleu,
                    "mquery_f1": baseline_result.mquery_f1,
                    "ragas_faithfulness": baseline_result.ragas_faithfulness,
                },
                "benchmark": {
                    "model": benchmark_result.model_label if benchmark_result else "skipped",
                    "dax_f1": benchmark_result.dax_f1 if benchmark_result else None,
                },
                "post_ft": {
                    "model": post_ft_result.model_label,
                    "dax_f1": post_ft_result.dax_f1,
                    "dax_codebleu": post_ft_result.dax_codebleu,
                    "mquery_f1": post_ft_result.mquery_f1,
                    "ragas_faithfulness": post_ft_result.ragas_faithfulness,
                },
            }
            mlflow.log_dict(comparison, "evaluation_comparison.json")

        # ── Summary ───────────────────────────────────────────────────
        console.rule("[bold green]Pipeline Complete")
        logger.info("LoRA adapter  : %s", out_adapter)
        logger.info("Checkpoints   : %s", out_ckpt)
        logger.info("Results       : %s", results_dir)
        logger.info("MLflow run ID : %s", run_id)
        logger.info("Azure ML Studio → Jobs → [this job]")
        logger.info("  → Metrics   : train/*, eval/baseline/*, eval/post_ft/*, hw/*")
        logger.info("  → Outputs   : lora_adapter, evaluation/*, acceptance_gates.json")
        logger.info("  → Params    : model config, LoRA config, training hyperparams")


def _merge_pdf_to_train(pdf_jsonl: str, processed_dir: str, seed: int = 42) -> None:
    import json, random
    rng = random.Random(seed)
    train_path = Path(processed_dir) / "train.jsonl"
    val_path   = Path(processed_dir) / "validation.jsonl"
    with open(pdf_jsonl) as f_in, \
         open(train_path, "a", encoding="utf-8") as f_train, \
         open(val_path,   "a", encoding="utf-8") as f_val:
        for line in f_in:
            line = line.strip()
            if line:
                (f_train if rng.random() < 0.9 else f_val).write(line + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Power Native Fine-Tuning Pipeline v3")
    parser.add_argument("--config",  default="configs/training_config.yaml")
    parser.add_argument("--checkpoint_dir",          default=None)
    parser.add_argument("--adapter_dir",             default=None)
    parser.add_argument("--resume_from_checkpoint",  default=None,
        help="Explicit path only. NEVER pass True.")
    parser.add_argument("--skip_baseline", action="store_true",
        help="Skip baseline + benchmark evaluation (faster dev iteration)")
    args = parser.parse_args()

    run_pipeline(
        config_path            = args.config,
        checkpoint_dir         = args.checkpoint_dir,
        adapter_dir            = args.adapter_dir,
        resume_from_checkpoint = args.resume_from_checkpoint,
        skip_baseline          = args.skip_baseline,
    )


if __name__ == "__main__":
    main()
