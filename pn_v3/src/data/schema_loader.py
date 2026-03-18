"""
src/data/schema_loader.py
──────────────────────────
Loads local schema JSONL files and schema reference PDFs.

Schema files (in data/schemas/):
  d3.jsonl          — D3.js v7 chart generation
  dax_&_svg.jsonl   — Power BI DAX + SVG visualization (messages[] format)
  python.jsonl      — Matplotlib/Python chart examples (complex nested format)
  r.jsonl           — ggplot2 R chart examples (complex nested format)
  vega.jsonl        — Vega v5 JSON specification
  vegalite.jsonl    — Vega-Lite v5 JSON specification

Schema PDFs (in data/docs/):
  d3_syntax_reference.pdf
  dax_svg_syntax_reference.pdf
  Python Syntax.pdf
  R Syntax.pdf
  vega_syntax_reference.pdf
  vega_lite_syntax_reference.pdf

All loaded records are normalised to flat instruction/input/output or
messages[] format before entering the training pipeline.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import mlflow

logger = logging.getLogger(__name__)

# Maps schema filename stem → task_type label used throughout the pipeline
SCHEMA_TASK_MAP: dict[str, str] = {
    "d3":          "d3_generation",
    "dax_&_svg":   "dax_svg_generation",
    "dax___svg":   "dax_svg_generation",   # URL-safe variant
    "python":      "python_chart_generation",
    "r":           "r_chart_generation",
    "vega":        "vega_generation",
    "vegalite":    "vegalite_generation",
}

# System prompt for schema tasks
SCHEMA_SYSTEM_PROMPT = (
    "You are a Power BI engineering assistant specialised in data visualisation. "
    "Answer precisely and only with what is asked."
)


def _normalise_record(record: dict, task_type: str, source_file: str) -> dict | None:
    """
    Normalise any schema JSONL record into a flat instruction/input/output dict
    so the downstream validator and dataset_builder handle it uniformly.

    Handles three formats observed in the schema files:
      1. Flat:   {instruction, input, output}          — d3, vega, vegalite
      2. Messages: {messages: [...]}                   — dax_&_svg
      3. Nested examples: {examples: [{python_code/r_code, ...}]}  — python, r
    """
    # Format 1 — flat instruction/input/output (d3, vega, vegalite)
    if "instruction" in record and "output" in record:
        return {
            "instruction": (record.get("instruction") or "").strip(),
            "input":       (record.get("input") or "").strip(),
            "output":      (record.get("output") or "").strip(),
            "task_type":   task_type,
            "_source":     source_file,
        }

    # Format 2 — messages[] (dax_&_svg)
    if "messages" in record:
        msgs = record["messages"]
        if isinstance(msgs, list) and len(msgs) >= 2:
            return {
                "messages":  msgs,
                "task_type": task_type,
                "_source":   source_file,
            }

    # Format 3 — nested examples list (python, r)
    if "examples" in record:
        results = []
        core_pattern = record.get("core_pattern", "")
        for ex in record["examples"]:
            code = ex.get("python_code") or ex.get("r_code") or ""
            if not code:
                continue
            instruction_text = ex.get("instruction", "").strip()
            schema_info = json.dumps(ex.get("input_schema", {}), ensure_ascii=False)
            results.append({
                "instruction": instruction_text,
                "input":       schema_info,
                "output":      code,
                "task_type":   task_type,
                "_source":     source_file,
            })
        # Also add the core_pattern as a standalone example if present
        if core_pattern and record.get("must_have"):
            must_have = "\n".join(record["must_have"]) if isinstance(record["must_have"], list) else ""
            results.append({
                "instruction": f"Show the core pattern and must-have boilerplate for a {record.get('chart_type', '')} using {record.get('library', '')}.",
                "input":       "",
                "output":      f"# Core pattern:\n{core_pattern}\n\n# Must have:\n{must_have}",
                "task_type":   task_type,
                "_source":     source_file,
            })
        return results  # type: ignore[return-value]

    logger.debug("Unrecognised schema record format in %s — skipping", source_file)
    return None


def load_schema_jsonl(schemas_dir: str) -> dict[str, str]:
    """
    Load all schema JSONL files from schemas_dir, normalise records,
    and write merged output files to a temp location inside schemas_dir.

    Returns dict: task_type → merged output JSONL path.
    """
    schemas_path = Path(schemas_dir)
    if not schemas_path.exists():
        logger.warning("schemas_dir not found: %s", schemas_dir)
        return {}

    out_dir = schemas_path / "_merged"
    out_dir.mkdir(exist_ok=True)

    result_paths: dict[str, str] = {}
    total_records = 0

    for jsonl_file in sorted(schemas_path.glob("*.jsonl")):
        stem      = jsonl_file.stem
        task_type = SCHEMA_TASK_MAP.get(stem, f"schema_{stem}")
        out_path  = out_dir / f"{stem}_normalised.jsonl"

        count = 0
        with open(jsonl_file, encoding="utf-8") as f_in, \
             open(out_path, "w", encoding="utf-8") as f_out:

            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                normalised = _normalise_record(record, task_type, stem)
                if normalised is None:
                    continue

                # _normalise_record may return a list (from nested examples)
                if isinstance(normalised, list):
                    for r in normalised:
                        f_out.write(json.dumps(r, ensure_ascii=False) + "\n")
                        count += 1
                else:
                    f_out.write(json.dumps(normalised, ensure_ascii=False) + "\n")
                    count += 1

        if count > 0:
            result_paths[task_type] = str(out_path)
            total_records += count
            logger.info("  ✓ %-30s %4d records → %s", stem, count, out_path.name)
        else:
            logger.warning("  ✗ %s: 0 valid records", stem)

    logger.info("Schema loading complete | %d total records from %d files",
                total_records, len(result_paths))
    try:
        mlflow.log_metric("data/schema_total_records", total_records)
        for task, path in result_paths.items():
            c = sum(1 for _ in open(path))
            mlflow.log_metric(f"data/schema_{task}_records", c)
    except Exception:
        pass

    return result_paths


def load_all_data_sources(
    cfg: dict,
    raw_dir: str,
    github_paths: dict[str, str],
) -> dict[str, str]:
    """
    Merge GitHub feature data + local schema JSONL files into one unified
    dict of feature_name → jsonl_path for the validator.

    Args:
        cfg:          Full config dict
        raw_dir:      Directory where raw data lives (data/raw)
        github_paths: Dict returned by github_loader.load_features()

    Returns:
        Combined dict — GitHub features + schema features, all keyed by task type.
    """
    all_paths = dict(github_paths)

    # Load local schema JSONL files
    data_cfg    = cfg.get("data", {})
    schemas_dir = data_cfg.get("local", {}).get("schemas_dir", "data/schemas")

    if Path(schemas_dir).exists():
        logger.info("Loading schema JSONL files from: %s", schemas_dir)
        schema_paths = load_schema_jsonl(schemas_dir)
        all_paths.update(schema_paths)
        logger.info("Schema sources added: %s", list(schema_paths.keys()))
    else:
        logger.warning(
            "schemas_dir not found: %s — schema data will not be included. "
            "Create data/schemas/ and place the schema JSONL files there.",
            schemas_dir,
        )

    return all_paths
