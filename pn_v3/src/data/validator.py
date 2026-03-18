"""
src/data/validator.py
─────────────────────
Stage 1 of the pipeline.
Validates, deduplicates, and splits all JSONL feature files.

Quality filters applied in order (cheapest first):
  1. JSON integrity
  2. Null / empty field check
  3. Unicode validity (prevents Qwen2.5 tokenizer crashes)
  4. Council confidence filter (DAX/MQuery, threshold ≥ 0.7)
  5. Token length pre-check
  6. MD5 deduplication

Split policy: 80/10/10 at PBIX project level (not sample level)
to prevent data leakage.
"""

import hashlib
import json
import logging
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import mlflow
from tqdm import tqdm

logger = logging.getLogger(__name__)

CANONICAL_ROLES = ("system", "user", "assistant")


def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8", errors="replace")).hexdigest()


def _is_valid_unicode(text: str) -> bool:
    try:
        text.encode("utf-8").decode("utf-8")
        return True
    except (UnicodeDecodeError, AttributeError):
        return False


def _fingerprint_text(record: dict) -> str:
    if "messages" in record:
        return " ".join(m.get("content", "") for m in record["messages"])
    return (
        (record.get("instruction") or "")
        + " " + (record.get("input") or "")
        + " " + (record.get("output") or "")
    )


def _get_project_id(record: dict) -> str:
    return (
        record.get("project_id")
        or record.get("source_project")
        or record.get("_source", "unknown")
    )


def validate_and_split(
    input_paths: dict[str, str],      # {feature_name: jsonl_path}
    output_dir: str,
    tokenizer=None,
    max_length: int = 4096,
    confidence_threshold: float = 0.7,
    train_split: float = 0.8,
    val_split: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Validate all feature JSONL files, deduplicate, and split.
    Writes: train.jsonl, validation.jsonl, test.jsonl to output_dir.
    Returns stats dict (all logged to MLflow).
    """
    os.makedirs(output_dir, exist_ok=True)
    seen_hashes: set[str] = set()
    rng = random.Random(seed)

    stats: dict[str, Any] = {
        "total_read": 0,
        "rejected_json": 0,
        "rejected_null": 0,
        "rejected_unicode": 0,
        "filtered_by_confidence": 0,
        "rejected_overlength": 0,
        "rejected_duplicate": 0,
        "accepted": 0,
        "per_source": {},
    }

    accepted_records: list[dict] = []

    for feature_name, src_path in input_paths.items():
        src_stats = defaultdict(int)
        logger.info("Validating: %s (%s)", feature_name, src_path)

        try:
            lines = Path(src_path).read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        except FileNotFoundError:
            logger.warning("File not found, skipping: %s", src_path)
            continue

        for line in tqdm(lines, desc=feature_name, leave=False):
            line = line.strip()
            if not line:
                continue

            stats["total_read"] += 1
            src_stats["read"] += 1

            # 1. JSON integrity
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                stats["rejected_json"] += 1
                src_stats["rejected_json"] += 1
                continue

            # 2. Null / empty field check
            if "messages" not in record:
                instr = (record.get("instruction") or "").strip()
                out   = (record.get("output") or "").strip()
                if not instr or not out:
                    stats["rejected_null"] += 1
                    src_stats["rejected_null"] += 1
                    continue

            # 3. Unicode validity
            fp_text = _fingerprint_text(record)
            if not _is_valid_unicode(fp_text):
                stats["rejected_unicode"] += 1
                src_stats["rejected_unicode"] += 1
                continue

            # 4. Council confidence filter (DAX / MQuery)
            task_type  = record.get("task_type", feature_name)
            confidence = record.get("confidence_score", 1.0)
            if task_type in ("dax", "mquery") and confidence < confidence_threshold:
                stats["filtered_by_confidence"] += 1
                src_stats["filtered_confidence"] += 1
                continue

            # 5. Token length pre-check (fast — uses tokenizer if available)
            if tokenizer is not None:
                try:
                    n = len(tokenizer.encode(fp_text, add_special_tokens=False))
                    if n > max_length:
                        stats["rejected_overlength"] += 1
                        src_stats["rejected_overlength"] += 1
                        continue
                except Exception:
                    pass

            # 6. MD5 deduplication
            fp = _md5(fp_text)
            if fp in seen_hashes:
                stats["rejected_duplicate"] += 1
                src_stats["rejected_duplicate"] += 1
                continue
            seen_hashes.add(fp)

            record["_source"]    = feature_name
            record["task_type"]  = task_type
            accepted_records.append(record)
            stats["accepted"] += 1
            src_stats["accepted"] += 1

        stats["per_source"][feature_name] = dict(src_stats)
        logger.info(
            "  [%s] read=%d accepted=%d dup=%d overlength=%d conf_filtered=%d",
            feature_name, src_stats["read"], src_stats["accepted"],
            src_stats["rejected_duplicate"], src_stats["rejected_overlength"],
            src_stats["filtered_confidence"],
        )

    if not accepted_records:
        raise ValueError(
            "No valid records after validation. Check your input files and filters."
        )

    # Project-level 80/10/10 split — prevents data leakage
    by_project: dict[str, list[dict]] = defaultdict(list)
    for rec in accepted_records:
        by_project[_get_project_id(rec)].append(rec)

    project_ids = list(by_project.keys())
    rng.shuffle(project_ids)
    n  = len(project_ids)
    n_train = int(n * train_split)
    n_val   = int(n * val_split)

    train_pids = set(project_ids[:n_train])
    val_pids   = set(project_ids[n_train: n_train + n_val])
    test_pids  = set(project_ids[n_train + n_val:])

    # Assert zero overlap
    assert len(train_pids & val_pids)  == 0, "DATA LEAKAGE: train ∩ val"
    assert len(train_pids & test_pids) == 0, "DATA LEAKAGE: train ∩ test"
    assert len(val_pids   & test_pids) == 0, "DATA LEAKAGE: val ∩ test"

    splits = {
        "train":      [r for p in train_pids for r in by_project[p]],
        "validation": [r for p in val_pids   for r in by_project[p]],
        "test":       [r for p in test_pids  for r in by_project[p]],
    }

    for split_name, records in splits.items():
        out_path = Path(output_dir) / f"{split_name}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats[f"{split_name}_count"] = len(records)

    dup_rate = stats["rejected_duplicate"] / max(stats["total_read"], 1) * 100
    stats["duplicate_rate_pct"] = round(dup_rate, 2)

    # Log all stats to MLflow
    try:
        for k in ["total_read","rejected_json","rejected_null","rejected_unicode",
                  "filtered_by_confidence","rejected_overlength","rejected_duplicate",
                  "accepted","duplicate_rate_pct"]:
            mlflow.log_metric(f"validate/{k}", stats[k])
        for split_name in ("train","validation","test"):
            mlflow.log_metric(f"validate/{split_name}_count", stats.get(f"{split_name}_count", 0))
        for src, ss in stats["per_source"].items():
            mlflow.log_metric(f"validate/{src}_accepted", ss.get("accepted", 0))
    except Exception as e:
        logger.warning("MLflow logging error (non-fatal): %s", e)

    logger.info(
        "Validation complete: %d/%d accepted | train=%d val=%d test=%d | dup_rate=%.2f%%",
        stats["accepted"], stats["total_read"],
        splits["train"].__len__(), splits["validation"].__len__(), splits["test"].__len__(),
        dup_rate,
    )
    return stats
