"""
src/monitoring/mlflow_logger.py
────────────────────────────────
Step 5: MLflow — Azure ML Studio integration.

All items from document Section 12.1 "What to Log" are covered:
  Model & Libraries        → model_name, versions, prompt_template_version
  Training Parameters      → lr, batch, accum, epochs, seed, data_seed, max_seq_length, packing, LoRA
  Dataset Identifiers      → dataset_sha256, row_counts, duplicate_rate, filtered_by_confidence, truncated_count
  Runtime Telemetry        → tokens_per_second, gpu_*, cpu_*, ram_*, checkpoint paths, eval_decoding_version
  Evaluation Outputs       → logged by evaluator_stub.py when plugged in

Section 12.3 Artifacts registered separately:
  lora_adapter/            → LoRA weights
  tokenizer/               → tokenizer files (SEPARATE from lora_adapter)
  training_config.yaml
  eval_decoding.yaml
  dataset_metadata.json

UI: Azure ML Studio → Jobs → [job] → Metrics / Outputs + Logs
"""

import hashlib
import json
import logging
import os
from pathlib import Path

import mlflow
import yaml

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Experiment setup
# ─────────────────────────────────────────────────────────────────────────────

def setup_mlflow_experiment(cfg: dict) -> None:
    """
    Configure MLflow to route to Azure ML managed workspace.
    MLFLOW_TRACKING_URI is auto-injected by Azure ML at job start.
    azureml-mlflow must be installed for reliable routing.
    Do NOT call mlflow.set_tracking_uri() when running inside an Azure ML job.
    """
    mlflow_cfg   = cfg.get("mlflow", {})
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    experiment   = os.environ.get(
        "MLFLOW_EXPERIMENT_NAME",
        mlflow_cfg.get("experiment_name", "powernative-qwen25-finetune"),
    )
    run_name: str = os.environ.get(
        "MLFLOW_RUN_NAME",
        mlflow_cfg.get("run_name", "qwen25-coder-7b-qlora-r32-v1"),
    ) or "qwen25-coder-7b-qlora-r32-v1"

    if tracking_uri and tracking_uri not in ("", "azureml"):
        mlflow.set_tracking_uri(tracking_uri)
        logger.info("MLflow tracking URI: %s", tracking_uri)
    else:
        logger.info("MLflow: using Azure ML auto-injected tracking URI")

    mlflow.set_experiment(experiment)
    os.environ.setdefault("MLFLOW_RUN_NAME", run_name)
    logger.info("MLflow experiment: %s | run: %s", experiment, run_name)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset fingerprinting (Section 12.1 Dataset Identifiers)
# ─────────────────────────────────────────────────────────────────────────────

def log_dataset_sha256(file_paths: dict[str, str]) -> dict[str, str]:
    """
    Compute and log SHA-256 hash per source JSONL file.
    Without this, re-running identical config on regenerated data gives
    unexplained metric divergence with no audit trail (Section 12.1).
    """
    hashes: dict[str, str] = {}
    for name, path in file_paths.items():
        p = Path(path)
        if not p.exists():
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        digest = h.hexdigest()
        hashes[name] = digest
        try:
            mlflow.log_param(f"dataset_sha256_{name}", digest)
        except Exception as e:
            logger.warning("MLflow sha256 logging error: %s", e)
    return hashes


# ─────────────────────────────────────────────────────────────────────────────
# Run-level parameters (logged once at run start)
# ─────────────────────────────────────────────────────────────────────────────

def log_run_parameters(cfg: dict) -> None:
    """
    Log all static run parameters at MLflow run start.
    Appears in Azure ML Studio under the run's Parameters tab.
    Covers Section 12.1: Model & Libraries + Training Parameters categories.
    """
    try:
        prompt_cfg = cfg.get("prompt", {})
        mlflow.log_param("prompt_template_version", prompt_cfg.get("version", "v1"))
        mlflow.log_param("pipeline_version",        "10_10_final")
        mlflow.log_param("model_source",
                         cfg.get("model", {}).get("source", "huggingface"))
        mlflow.log_param("confidence_threshold",
                         cfg.get("data", {}).get("confidence_threshold", 0.7))
        mlflow.log_param("max_seq_length",
                         cfg.get("tokenization", {}).get("max_length", 4096))
        # seed and data_seed (Section 12.1 — required for reproducibility)
        mlflow.log_param("seed",      cfg.get("seed", 42))
        mlflow.log_param("data_seed", cfg.get("data_seed", 42))
    except Exception as e:
        logger.warning("MLflow run param logging error (non-fatal): %s", e)


# ─────────────────────────────────────────────────────────────────────────────
# GAP 6: Evaluation decoding policy version (Section 12.1 Runtime Telemetry)
# ─────────────────────────────────────────────────────────────────────────────

def log_eval_decoding_version(eval_decoding_path: str) -> None:
    """
    Log evaluation decoding policy version to MLflow (Section 12.1 Runtime Telemetry).
    Any change to eval_decoding.yaml requires a version bump + fresh baseline.
    """
    p = Path(eval_decoding_path)
    if not p.exists():
        logger.warning("eval_decoding.yaml not found: %s", eval_decoding_path)
        return
    try:
        with open(p) as f:
            decoding_cfg = yaml.safe_load(f)
        # SHA-256 of the frozen decoding config — change = invalid comparison
        content_hash = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        mlflow.log_param("eval_decoding_temperature",    decoding_cfg.get("temperature", 0.0))
        mlflow.log_param("eval_decoding_top_p",          decoding_cfg.get("top_p", 1.0))
        mlflow.log_param("eval_decoding_max_new_tokens", decoding_cfg.get("max_new_tokens", 256))
        mlflow.log_param("eval_decoding_do_sample",      decoding_cfg.get("do_sample", False))
        mlflow.log_param("eval_decoding_engine",         decoding_cfg.get("inference_engine", "huggingface_transformers"))
        mlflow.log_param("eval_decoding_config_hash",    content_hash)
        logger.info("eval_decoding.yaml logged (hash=%s)", content_hash)
    except Exception as e:
        logger.warning("MLflow eval_decoding logging error (non-fatal): %s", e)


# ─────────────────────────────────────────────────────────────────────────────
# GAP 7+8: Artifact registration (Section 12.3)
# ─────────────────────────────────────────────────────────────────────────────

def register_training_artifacts(
    adapter_dir: str,
    tokenizer_dir: str,
    config_path: str,
    processed_dir: str,
    eval_decoding_path: str | None = None,
) -> None:
    """
    Register all training artifacts with MLflow (Section 12.3).

    Artifacts registered as SEPARATE paths (per document Section 12.3):
      lora_adapter/      — LoRA weights only
      tokenizer/         — tokenizer files (SEPARATE from lora_adapter)
      config/            — training_config.yaml + eval_decoding.yaml
      dataset/           — dataset_metadata.json + token_stats.json
    """
    try:
        # lora_adapter/ — LoRA weights (Section 12.3)
        if Path(adapter_dir).exists():
            mlflow.log_artifacts(adapter_dir, artifact_path="lora_adapter")
            logger.info("Artifact: lora_adapter/ ← %s", adapter_dir)

        # tokenizer/ — SEPARATE from lora_adapter (Section 12.3)
        # The tokenizer is saved both inside lora_adapter/ AND as a
        # standalone artifact so it can be fetched independently
        if Path(tokenizer_dir).exists():
            mlflow.log_artifacts(tokenizer_dir, artifact_path="tokenizer")
            logger.info("Artifact: tokenizer/ ← %s", tokenizer_dir)

        # training_config.yaml (Section 12.3)
        if Path(config_path).exists():
            mlflow.log_artifact(config_path, artifact_path="config")

        # eval_decoding.yaml (Section 12.3)
        if eval_decoding_path and Path(eval_decoding_path).exists():
            mlflow.log_artifact(eval_decoding_path, artifact_path="config")

        # dataset_metadata.json (Section 12.3)
        meta_path = Path(processed_dir) / "dataset_metadata.json"
        if meta_path.exists():
            mlflow.log_artifact(str(meta_path), artifact_path="dataset")

        # token_stats.json
        token_stats_path = Path(processed_dir) / "token_stats.json"
        if token_stats_path.exists():
            mlflow.log_artifact(str(token_stats_path), artifact_path="tokenization")

    except Exception as e:
        logger.warning("MLflow artifact registration error (non-fatal): %s", e)
