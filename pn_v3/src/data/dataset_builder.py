"""
src/data/dataset_builder.py
────────────────────────────
Stage 3: Builds HuggingFace DatasetDict in ChatML messages[] format.

CRITICAL:
  - NEVER manually insert <|im_start|> or <|im_end|> tokens.
    apply_chat_template() handles this automatically.
  - System prompt is version-controlled. Any change = version bump + new baseline.
  - formatting_func is a trl==0.8.6 workaround — batch-safe isinstance guard required.
"""

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import mlflow
from datasets import Dataset, DatasetDict, interleave_datasets

logger = logging.getLogger(__name__)


def _record_to_chatml(record: dict, system_prompt: str, task_type: str = "") -> dict | None:
    """Convert a JSONL record to ChatML messages[] format."""
    if "messages" in record:
        msgs = list(record["messages"])
        if msgs and msgs[0]["role"] == "system":
            msgs[0]["content"] = system_prompt
        else:
            msgs.insert(0, {"role": "system", "content": system_prompt})
        return {
            "messages":  msgs,
            "_source":   record.get("_source", "unknown"),
            "task_type": record.get("task_type", task_type),
        }

    # Flat format
    instruction = (record.get("instruction") or "").strip()
    inp         = (record.get("input") or "").strip()
    output      = (record.get("output") or "").strip()
    if not instruction or not output:
        return None

    user_content = f"{instruction}\n\n{inp}" if inp else instruction
    return {
        "messages": [
            {"role": "system",    "content": system_prompt},
            {"role": "user",      "content": user_content},
            {"role": "assistant", "content": output},
        ],
        "_source":   record.get("_source", "unknown"),
        "task_type": record.get("task_type", task_type),
    }


def build_dataset(
    train_jsonl: str,
    val_jsonl: str,
    system_prompt: str,
    output_dir: str,
    seed: int = 42,
    prompt_version: str = "v1",
) -> DatasetDict:
    """
    Build HuggingFace DatasetDict (train + validation) in ChatML format.
    Computes SHA-256 fingerprint and logs everything to MLflow.
    """
    os.makedirs(output_dir, exist_ok=True)

    def _load_format(path: str) -> list[dict]:
        out = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                formatted = _record_to_chatml(rec, system_prompt)
                if formatted:
                    out.append(formatted)
        return out

    logger.info("Building ChatML dataset from %s and %s", train_jsonl, val_jsonl)
    train_recs = _load_format(train_jsonl)
    val_recs   = _load_format(val_jsonl)

    if not train_recs:
        raise ValueError("No valid training records after ChatML formatting.")

    ds = DatasetDict({
        "train":      Dataset.from_list(train_recs),
        "validation": Dataset.from_list(val_recs),
    })

    # Dataset SHA-256 fingerprint for reproducibility
    fingerprint = hashlib.sha256(
        "".join(json.dumps(r, sort_keys=True) for r in train_recs + val_recs).encode()
    ).hexdigest()

    # Metadata artifact
    meta = {
        "dataset_sha256":       fingerprint,
        "train_samples":        len(train_recs),
        "val_samples":          len(val_recs),
        "prompt_version":       prompt_version,
        "system_prompt_hash":   hashlib.md5(system_prompt.encode()).hexdigest(),
        "format":               "chatML_messages_v2",
        "task_distribution":    _count_by_task(train_recs),
    }
    meta_path = Path(output_dir) / "dataset_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Log to MLflow
    try:
        mlflow.log_param("dataset_sha256",     fingerprint)
        mlflow.log_param("prompt_version",     prompt_version)
        mlflow.log_param("system_prompt_hash", meta["system_prompt_hash"])
        mlflow.log_metric("data/train_samples", len(train_recs))
        mlflow.log_metric("data/val_samples",   len(val_recs))
        for task, cnt in meta["task_distribution"].items():
            mlflow.log_metric(f"data/task_{task}_count", cnt)
        mlflow.log_artifact(str(meta_path), artifact_path="dataset")
    except Exception as e:
        logger.warning("MLflow dataset logging error (non-fatal): %s", e)

    logger.info(
        "Dataset built: train=%d val=%d | sha256=%s...",
        len(train_recs), len(val_recs), fingerprint[:12],
    )
    return ds


def formatting_func(example: dict, tokenizer) -> list[str] | str:
    """
    Batch-safe formatting function for TRL SFTTrainer (messages[] + packing workaround).

    TRL passes a batch dict where example['messages'] is a list-of-lists.
    The isinstance guard handles both batch and single-sample shapes.

    CRITICAL: apply_chat_template() inserts im_start/im_end automatically.
    DO NOT manually insert <|im_start|> or <|im_end|>.
    """
    messages = example["messages"]
    if isinstance(messages[0], list):
        return [
            tokenizer.apply_chat_template(
                m, tokenize=False, add_generation_prompt=False
            )
            for m in messages
        ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )


def _count_by_task(records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in records:
        k = r.get("task_type") or r.get("_source") or "unknown"
        counts[k] = counts.get(k, 0) + 1
    return counts
