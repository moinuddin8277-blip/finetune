"""
src/data/tokenizer_pipeline.py
────────────────────────────────
Step 1 of fine-tuning: Tokenization.

What this module does:
  1. Loads the Qwen2.5-Coder-7B-Instruct tokenizer
  2. Tokenizes every training/validation sample
  3. Computes per-sample token counts and dataset-level statistics
  4. Logs token statistics to MLflow (visible in Azure ML Studio)
  5. Returns tokenized HuggingFace datasets ready for the trainer

Key outputs logged to MLflow (all visible in Azure ML Studio → Metrics):
  token/train_total_tokens       — total tokens in training set
  token/train_mean_length        — mean tokens per sample
  token/train_p50/p90/p99/max    — distribution percentiles
  token/train_truncated_count    — samples exceeding max_length
  token/train_truncated_pct      — % of samples truncated
  (same for validation and test splits)

Token count table is also logged as an MLflow artifact (token_stats.json).
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, cast

import mlflow
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Tokenizer loader
# ─────────────────────────────────────────────────────────────────────────────

def load_tokenizer(model_name_or_path: str) -> PreTrainedTokenizerBase:
    """
    Load the Qwen2.5-Coder-7B-Instruct tokenizer.
    Works for both HuggingFace ID and local path (Azure Blob download).
    """
    logger.info("Loading tokenizer: %s", model_name_or_path)
    tokenizer: PreTrainedTokenizerBase = cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        ),
    )
    # Qwen2.5 uses EOS as pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    logger.info(
        "Tokenizer loaded | vocab_size=%d | pad_token=%s",
        tokenizer.vocab_size, tokenizer.pad_token,
    )
    return tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# Per-split tokenization
# ─────────────────────────────────────────────────────────────────────────────

def _record_to_text(record: dict, tokenizer, system_prompt: str) -> str:
    """Convert a record to the ChatML text the tokenizer will see."""
    if "messages" in record:
        msgs = record["messages"]
    else:
        instruction = (record.get("instruction") or "").strip()
        inp          = (record.get("input") or "").strip()
        output       = (record.get("output") or "").strip()
        user_content = f"{instruction}\n\n{inp}" if inp else instruction
        msgs = [
            {"role": "system",    "content": system_prompt},
            {"role": "user",      "content": user_content},
            {"role": "assistant", "content": output},
        ]

    # CRITICAL: apply_chat_template inserts im_start/im_end automatically
    # NEVER manually insert those tokens
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False
    )


def tokenize_split(
    jsonl_path: str,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    system_prompt: str,
    split_name: str = "train",
) -> tuple[list[dict], dict[str, Any]]:
    """
    Tokenize a single split (train/validation/test).

    Returns:
        (tokenized_records, stats_dict)
        tokenized_records: list of {text, input_ids, attention_mask,
                                    token_count, task_type, _source, truncated}
        stats_dict: distribution metrics for this split
    """
    records = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    logger.info("Tokenizing %s: %d records", split_name, len(records))

    tokenized = []
    token_counts: list[int] = []
    skipped = 0

    for rec in tqdm(records, desc=f"Tokenize {split_name}", leave=False):
        try:
            text = _record_to_text(rec, tokenizer, system_prompt)
        except Exception as e:
            logger.debug("Skipping record (formatting error): %s", e)
            skipped += 1
            continue

        # Tokenize without truncation first — get true length for truncation flag
        _enc_full = tokenizer(text, truncation=False, padding=False)
        _ids_full: list = list(_enc_full["input_ids"])  # type: ignore[index]
        full_len  = len(_ids_full)
        is_truncated = full_len > max_length

        # Tokenize with truncation for actual training tensors
        encoding = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_attention_mask=True,
        )

        n_tokens = min(full_len, max_length)

        tokenized.append({
            "text":           text,
            "input_ids":      encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "token_count":    n_tokens,
            "task_type":      rec.get("task_type", rec.get("_source", "unknown")),
            "_source":        rec.get("_source", "unknown"),
            "truncated":      is_truncated,
            # preserve messages for SFTTrainer formatting_func
            "messages":       rec.get("messages"),
        })
        token_counts.append(n_tokens)

    if not token_counts:
        logger.error("No records tokenized for split: %s", split_name)
        return [], {}

    arr             = np.array(token_counts)
    truncated_count = sum(1 for r in tokenized if r["truncated"])
    truncated_pct   = truncated_count / len(tokenized) * 100

    stats = {
        "split":             split_name,
        "total_samples":     len(tokenized),
        "skipped":           skipped,
        "total_tokens":      int(arr.sum()),
        "mean_length":       float(np.mean(arr)),
        "median_length":     float(np.median(arr)),
        "p50":               float(np.percentile(arr, 50)),
        "p90":               float(np.percentile(arr, 90)),
        "p99":               float(np.percentile(arr, 99)),
        "max_length":        int(np.max(arr)),
        "min_length":        int(np.min(arr)),
        "truncated_count":   truncated_count,
        "truncated_pct":     round(truncated_pct, 2),
    }

    # Per-task token distribution
    task_counts: dict[str, list[int]] = {}
    for r in tokenized:
        t = r["task_type"]
        task_counts.setdefault(t, []).append(r["token_count"])
    stats["per_task"] = {
        t: {"count": len(v), "mean": round(float(np.mean(v)), 1)}
        for t, v in task_counts.items()
    }

    logger.info(
        "[%s] samples=%d | total_tokens=%d | mean=%.0f | p90=%.0f | "
        "p99=%.0f | max=%d | truncated=%.1f%%",
        split_name, len(tokenized), stats["total_tokens"],
        stats["mean_length"], stats["p90"],
        stats["p99"], stats["max_length"], truncated_pct,
    )

    if truncated_pct > 5.0:
        logger.warning(
            "TRUNCATION WARNING [%s]: %.1f%% of samples exceed max_length=%d. "
            "Consider increasing max_length in training_config.yaml.",
            split_name, truncated_pct, max_length,
        )

    return tokenized, stats


# ─────────────────────────────────────────────────────────────────────────────
# Full tokenization pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_tokenization(
    processed_dir: str,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    system_prompt: str,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """
    Tokenize all three splits and log statistics to MLflow.

    Returns:
        {
          "train_stats":      {...},
          "validation_stats": {...},
          "test_stats":       {...},
          "summary":          {...},    ← combined stats
          "token_stats_path": str,      ← path to token_stats.json artifact
        }
    """
    out_dir = output_dir or processed_dir
    os.makedirs(out_dir, exist_ok=True)

    all_stats: dict[str, Any] = {}
    split_names = ["train", "validation", "test"]

    for split in split_names:
        jsonl_path = Path(processed_dir) / f"{split}.jsonl"
        if not jsonl_path.exists():
            logger.warning("Split file not found: %s — skipping", jsonl_path)
            continue

        _, stats = tokenize_split(
            jsonl_path=str(jsonl_path),
            tokenizer=tokenizer,
            max_length=max_length,
            system_prompt=system_prompt,
            split_name=split,
        )
        all_stats[f"{split}_stats"] = stats

        # Log every metric to MLflow (visible in Azure ML Studio)
        try:
            prefix = f"token/{split}"
            mlflow.log_metric(f"{prefix}/total_samples",   stats.get("total_samples", 0))
            mlflow.log_metric(f"{prefix}/total_tokens",    stats.get("total_tokens", 0))
            mlflow.log_metric(f"{prefix}/mean_length",     stats.get("mean_length", 0))
            mlflow.log_metric(f"{prefix}/median_length",   stats.get("median_length", 0))
            mlflow.log_metric(f"{prefix}/p50",             stats.get("p50", 0))
            mlflow.log_metric(f"{prefix}/p90",             stats.get("p90", 0))
            mlflow.log_metric(f"{prefix}/p99",             stats.get("p99", 0))
            mlflow.log_metric(f"{prefix}/max_length",      stats.get("max_length", 0))
            mlflow.log_metric(f"{prefix}/min_length",      stats.get("min_length", 0))
            mlflow.log_metric(f"{prefix}/truncated_count", stats.get("truncated_count", 0))
            mlflow.log_metric(f"{prefix}/truncated_pct",   stats.get("truncated_pct", 0))
            for task, ts in stats.get("per_task", {}).items():
                mlflow.log_metric(f"{prefix}/task_{task}_count", ts["count"])
                mlflow.log_metric(f"{prefix}/task_{task}_mean_tokens", ts["mean"])
        except Exception as e:
            logger.warning("MLflow token metric logging error (non-fatal): %s", e)

    # Summary across all splits
    train_s = all_stats.get("train_stats", {})
    val_s   = all_stats.get("validation_stats", {})
    summary = {
        "total_tokens_across_splits":
            train_s.get("total_tokens", 0) + val_s.get("total_tokens", 0),
        "train_samples":      train_s.get("total_samples", 0),
        "validation_samples": val_s.get("total_samples", 0),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "max_length_config":  max_length,
    }
    all_stats["summary"] = summary

    # Save token_stats.json artifact
    stats_path = Path(out_dir) / "token_stats.json"
    with open(stats_path, "w") as f:
        json.dump(all_stats, f, indent=2, default=str)

    # Log artifact to MLflow
    try:
        mlflow.log_artifact(str(stats_path), artifact_path="tokenization")
        mlflow.log_param("tokenizer_vocab_size", tokenizer.vocab_size)
        mlflow.log_param("tokenization_max_length", max_length)
        mlflow.log_param("train_total_tokens", train_s.get("total_tokens", 0))
    except Exception as e:
        logger.warning("MLflow token artifact logging error (non-fatal): %s", e)

    all_stats["token_stats_path"] = str(stats_path)
    logger.info(
        "Tokenization complete | train_tokens=%d | val_tokens=%d",
        train_s.get("total_tokens", 0), val_s.get("total_tokens", 0),
    )
    return all_stats