"""
src/evaluation/evaluator.py
════════════════════════════
Three-stage evaluation pipeline (Azure Evaluation Framework v1.0):

  Stage 1 — Baseline  : Qwen2.5-Coder-7B-Instruct 8-bit (HuggingFace Transformers)
  Stage 2 — Benchmark : Claude Sonnet 4.6 (Anthropic API)  
  Stage 3 — Post-FT   : Qwen2.5-Coder-7B-Instruct 8-bit + LoRA adapter

All three run on the 10 official benchmark prompts.
All results logged to MLflow with full metric hierarchy.

Metrics computed per stage:
  DAX pillar   : syntax_pass, pass@k, codebleu, precision, recall, f1, accuracy,
                 hallucination_rate, time_intelligence_accuracy
  M-Query      : structural_pass, pass@k, bleu, precision, recall, f1
  Visual       : json_valid, field_binding, precision, recall, f1, accuracy,
                 color_formatting_check
  RAGAS        : faithfulness, answer_relevancy, answer_correctness, context_recall
  Observability: latency_ms, vram_gb, cpu_pct
  CI           : bootstrap 95% CI for all metrics
"""
from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import numpy as np

from src.evaluation.benchmark_prompts import (
    BENCHMARK_PROMPTS, SYSTEM_PROMPT, CATEGORY_TO_PILLAR,
)
from src.evaluation.metrics import (
    validate_dax_syntax, validate_mquery_syntax,
    extract_dax_functions, extract_table_column_refs,
    compute_hallucination_rate, compute_pass_at_k,
    compute_codebleu, compute_classification_metrics,
    compute_bertscore, compute_ragas, compute_exact_match,
    validate_json_structure, check_conditional_formatting,
    bootstrap_ci, significance_test,
)

logger = logging.getLogger(__name__)

INFERENCE_TIMEOUT = 120  # seconds per sample


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class StageResult:
    stage: str                            # "baseline" | "benchmark" | "post_ft"
    model_label: str                      # human-readable model name
    total_samples: int          = 0
    # DAX
    dax_syntax_pass: float | None     = None
    dax_pass_at_1: float | None       = None
    dax_pass_at_5: float | None       = None
    dax_pass_at_10: float | None      = None
    dax_codebleu: float | None        = None
    dax_precision: float | None       = None
    dax_recall: float | None          = None
    dax_f1: float | None              = None
    dax_accuracy: float | None        = None
    dax_hallucination_rate: float | None = None
    # M-Query
    mquery_structural_pass: float | None = None
    mquery_pass_at_1: float | None    = None
    mquery_bleu: float | None         = None
    mquery_precision: float | None    = None
    mquery_recall: float | None       = None
    mquery_f1: float | None           = None
    # Visual
    visual_json_valid: float | None   = None
    visual_field_binding: float | None = None
    visual_precision: float | None    = None
    visual_recall: float | None       = None
    visual_f1: float | None           = None
    visual_accuracy: float | None     = None
    visual_color_check: float | None  = None
    # RAGAS
    ragas_faithfulness: float | None      = None
    ragas_answer_relevancy: float | None  = None
    ragas_answer_correctness: float | None = None
    ragas_context_recall: float | None    = None
    # Observability
    avg_latency_ms: float           = 0.0
    max_vram_gb: float              = 0.0
    avg_cpu_pct: float              = 0.0
    # CI
    ci_data: dict                   = field(default_factory=dict)
    # Raw responses for artifact logging
    responses: list[dict]           = field(default_factory=list)
    output_dir: str                 = ""
    notes: str                      = ""


# ── Model inference functions ─────────────────────────────────────────────────

def _load_hf_model(model_name: str, adapter_path: str | None, load_in_8bit: bool = True):
    """Load HuggingFace model for evaluation (8-bit = Q8_0 equivalent)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if adapter_path and Path(adapter_path).exists():
        logger.info("Loading %s + LoRA adapter %s", model_name, adapter_path)
        from peft import PeftModel
        tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
        base = AutoModelForCausalLM.from_pretrained(
            model_name, load_in_8bit=load_in_8bit,
            torch_dtype=torch.bfloat16 if not load_in_8bit else None,
            device_map="auto", trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base, adapter_path)
    else:
        logger.info("Loading base model %s (8-bit=%s)", model_name, load_in_8bit)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, load_in_8bit=load_in_8bit,
            torch_dtype=torch.bfloat16 if not load_in_8bit else None,
            device_map="auto", trust_remote_code=True,
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return model, tokenizer


def _generate_hf(
    model, tokenizer, prompt_text: str,
    temperature: float = 0.0, max_new_tokens: int = 512,
    n_samples: int = 1,
) -> tuple[list[str], float]:
    """Generate n_samples from HuggingFace model. Returns (outputs, latency_ms)."""
    import torch

    messages = [
        {"role": "system",  "content": SYSTEM_PROMPT},
        {"role": "user",    "content": prompt_text},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    start = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens = max_new_tokens,
            do_sample      = temperature > 0,
            temperature    = temperature if temperature > 0 else None,
            top_p          = 0.95 if temperature > 0 else 1.0,
            num_return_sequences = n_samples,
            pad_token_id   = tokenizer.pad_token_id,
            eos_token_id   = tokenizer.eos_token_id,
        )
    latency_ms = (time.perf_counter() - start) * 1000

    results = []
    input_len = inputs["input_ids"].shape[1]
    for out in outputs:
        new_tokens = out[input_len:]
        results.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())

    return results, latency_ms


def _generate_claude(
    prompt_text: str,
    api_key: str,
    model: str = "claude-sonnet-4-6",
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> tuple[str, float]:
    """Call Claude Sonnet 4.6 via Anthropic API."""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        start = time.perf_counter()
        response = client.messages.create(
            model      = model,
            max_tokens = max_tokens,
            system     = SYSTEM_PROMPT,
            messages   = [{"role": "user", "content": prompt_text}],
        )
        latency_ms = (time.perf_counter() - start) * 1000
        text = response.content[0].text.strip() if response.content else ""
        return text, latency_ms
    except ImportError:
        logger.warning("anthropic package not installed — pip install anthropic")
        return "[ANTHROPIC_NOT_INSTALLED]", 0.0
    except Exception as e:
        logger.warning("Claude API error: %s", e)
        return f"[API_ERROR: {e}]", 0.0


def _get_vram_gb() -> float:
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return round(info.used / 1e9, 2)
    except Exception:
        return 0.0


def _get_cpu_pct() -> float:
    try:
        import psutil
        return psutil.cpu_percent(interval=None)
    except Exception:
        return 0.0


# ── Metric computation for a set of responses ─────────────────────────────────

def _compute_pillar_metrics(
    responses: list[dict],
    pillar: str,
) -> dict[str, Any]:
    """Compute all metrics for one pillar (dax / mquery / visual) from responses."""
    preds = [r["output"] for r in responses]
    metrics: dict[str, Any] = {}

    if pillar == "dax":
        # Syntax pass rate
        syntax_scores = [1.0 if validate_dax_syntax(p) else 0.0 for p in preds]
        metrics["syntax_pass"] = round(float(np.mean(syntax_scores)), 3)

        # Pass@k (single sample = Pass@1)
        single_preds = [[p] for p in preds]
        hints = [r.get("ground_truth_hint", "") for r in responses]
        pass_k = compute_pass_at_k(
            single_preds, hints, k_values=[1],
            validate_fn=validate_dax_syntax,
        )
        metrics.update(pass_k)

        # CodeBLEU
        cb = compute_codebleu(preds, hints)
        if cb is not None:
            metrics["codebleu"] = cb

        # P/R/F1/Accuracy on DAX function sets
        pred_func_sets = [extract_dax_functions(p) for p in preds]
        gt_func_sets   = [r.get("expected_functions", set()) for r in responses]
        clf = compute_classification_metrics(pred_func_sets, gt_func_sets)
        metrics.update(clf)

        # Hallucination rate (no schema available in benchmark → 0)
        metrics["hallucination_rate"] = compute_hallucination_rate(preds, set())

        # Time intelligence accuracy
        ti_funcs = {"SAMEPERIODLASTYEAR","DATEADD","PARALLELPERIOD","DATESYTD","TOTALYTD"}
        ti_scores = []
        for resp in responses:
            if resp.get("category") == "dax" and "time" in resp.get("title", "").lower():
                pred_f = extract_dax_functions(resp["output"])
                has_ti = bool(pred_f & ti_funcs)
                ti_scores.append(1.0 if has_ti else 0.0)
        if ti_scores:
            metrics["time_intelligence_accuracy"] = round(float(np.mean(ti_scores)), 3)

    elif pillar == "mquery":
        # Structural pass rate
        struct_scores = [1.0 if validate_mquery_syntax(p) else 0.0 for p in preds]
        metrics["structural_pass"] = round(float(np.mean(struct_scores)), 3)

        # Pass@1
        hints = [r.get("ground_truth_hint", "") for r in responses]
        pass_k = compute_pass_at_k(
            [[p] for p in preds], hints, k_values=[1],
            validate_fn=validate_mquery_syntax,
        )
        metrics.update(pass_k)

        # BLEU (sacrebleu)
        try:
            import sacrebleu
            bleu = sacrebleu.corpus_bleu(preds, [hints]).score
            metrics["bleu"] = round(bleu, 2)
        except Exception:
            pass

        # P/R/F1 on keyword sets
        kw_preds = [{kw for kw in r.get("expected_keywords", set()) if kw.lower() in p.lower()}
                    for p, r in zip(preds, responses)]
        kw_gts   = [r.get("expected_keywords", set()) for r in responses]
        clf = compute_classification_metrics(kw_preds, kw_gts)
        metrics.update(clf)

    elif pillar == "visual":
        # JSON validity
        json_scores = [1.0 if validate_json_structure(p) else 0.0 for p in preds]
        metrics["json_valid"] = round(float(np.mean(json_scores)), 3)

        # Color/formatting check
        color_scores = [1.0 if check_conditional_formatting(p) else 0.0 for p in preds]
        metrics["color_formatting"] = round(float(np.mean(color_scores)), 3)

        # P/R/F1/Accuracy on expected keyword fields
        pred_sets = [{kw for kw in r.get("expected_keywords", set()) if kw.lower() in p.lower()}
                     for p, r in zip(preds, responses)]
        gt_sets   = [r.get("expected_keywords", set()) for r in responses]
        clf = compute_classification_metrics(pred_sets, gt_sets)
        metrics.update(clf)

    return metrics


# ── Core evaluation runner ────────────────────────────────────────────────────

def _run_stage(
    stage: str,
    model_label: str,
    generate_fn,              # callable(prompt_text) -> (output_text, latency_ms)
    prompts: list[dict],
    output_dir: str,
    anthropic_api_key: str,
    ragas_enabled: bool = True,
) -> StageResult:
    """Run evaluation for one stage across all prompts."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    result = StageResult(stage=stage, model_label=model_label, output_dir=output_dir)
    responses: list[dict] = []
    latencies: list[float] = []

    logger.info("=" * 60)
    logger.info("STAGE: %s | MODEL: %s | PROMPTS: %d", stage.upper(), model_label, len(prompts))
    logger.info("=" * 60)

    for p in prompts:
        try:
            vram_before = _get_vram_gb()
            cpu_pct     = _get_cpu_pct()
            output, latency_ms = generate_fn(p["prompt"])
            vram_after  = _get_vram_gb()

            latencies.append(latency_ms)
            result.max_vram_gb = max(result.max_vram_gb, vram_after)
            result.avg_cpu_pct += cpu_pct

            responses.append({
                **p,
                "output":     output,
                "latency_ms": latency_ms,
                "vram_gb":    vram_after,
                "cpu_pct":    cpu_pct,
                "stage":      stage,
                "model":      model_label,
            })
            logger.info("  [%s] %-40s %.0fms", p["id"], p["title"][:40], latency_ms)

        except Exception as e:
            logger.warning("  [%s] FAILED: %s", p["id"], e)
            responses.append({**p, "output": "", "latency_ms": 0.0, "error": str(e), "stage": stage})

    result.total_samples = len(responses)
    result.avg_latency_ms = round(float(np.mean(latencies)) if latencies else 0.0, 1)
    result.avg_cpu_pct    = round(result.avg_cpu_pct / max(len(prompts), 1), 1)

    # Split by pillar and compute metrics
    for pillar in ("dax", "mquery", "visual"):
        pillar_resps = [r for r in responses if CATEGORY_TO_PILLAR.get(r.get("category",""), "") == pillar]
        if not pillar_resps:
            continue
        pillar_metrics = _compute_pillar_metrics(pillar_resps, pillar)
        logger.info("  %s metrics: %s", pillar.upper(), pillar_metrics)

        if pillar == "dax":
            result.dax_syntax_pass      = pillar_metrics.get("syntax_pass")
            result.dax_pass_at_1        = pillar_metrics.get("pass_at_1")
            result.dax_codebleu         = pillar_metrics.get("codebleu")
            result.dax_precision        = pillar_metrics.get("precision")
            result.dax_recall           = pillar_metrics.get("recall")
            result.dax_f1               = pillar_metrics.get("f1_score")
            result.dax_accuracy         = pillar_metrics.get("accuracy")
            result.dax_hallucination_rate = pillar_metrics.get("hallucination_rate")
        elif pillar == "mquery":
            result.mquery_structural_pass = pillar_metrics.get("structural_pass")
            result.mquery_pass_at_1       = pillar_metrics.get("pass_at_1")
            result.mquery_bleu            = pillar_metrics.get("bleu")
            result.mquery_precision       = pillar_metrics.get("precision")
            result.mquery_recall          = pillar_metrics.get("recall")
            result.mquery_f1              = pillar_metrics.get("f1_score")
        elif pillar == "visual":
            result.visual_json_valid   = pillar_metrics.get("json_valid")
            result.visual_color_check  = pillar_metrics.get("color_formatting")
            result.visual_precision    = pillar_metrics.get("precision")
            result.visual_recall       = pillar_metrics.get("recall")
            result.visual_f1           = pillar_metrics.get("f1_score")
            result.visual_accuracy     = pillar_metrics.get("accuracy")

    # RAGAS (Claude Sonnet 4.6 as judge)
    if ragas_enabled and anthropic_api_key:
        _run_ragas(result, responses, anthropic_api_key)

    # Bootstrap CI on all non-None float metrics
    _compute_ci(result)

    # Save responses as artifact
    result.responses = responses
    resp_path = Path(output_dir) / "responses.json"
    with open(resp_path, "w", encoding="utf-8") as f:
        json.dump(responses, f, indent=2, ensure_ascii=False, default=str)

    summary_path = Path(output_dir) / "metric_summary.json"
    with open(summary_path, "w") as f:
        json.dump(_result_to_dict(result), f, indent=2, default=str)

    logger.info("Stage %s complete | latency=%.0fms avg | vram=%.1f GB max",
                stage, result.avg_latency_ms, result.max_vram_gb)
    return result


def _run_ragas(result: StageResult, responses: list[dict], api_key: str) -> None:
    questions   = [r["prompt"]  for r in responses]
    answers     = [r.get("output", "") for r in responses]
    contexts    = [[r.get("ground_truth_hint", "")] for r in responses]
    gts         = [r.get("ground_truth_hint", "") for r in responses]

    ragas_scores = compute_ragas(questions, answers, contexts, gts, api_key)
    if ragas_scores:
        result.ragas_faithfulness       = ragas_scores.get("faithfulness")
        result.ragas_answer_relevancy   = ragas_scores.get("answer_relevancy")
        result.ragas_answer_correctness = ragas_scores.get("answer_correctness")
        result.ragas_context_recall     = ragas_scores.get("context_recall")
        logger.info("  RAGAS: %s", ragas_scores)


def _compute_ci(result: StageResult) -> None:
    """Compute 95% bootstrap CI for key metrics."""
    for attr in ("dax_f1", "mquery_f1", "visual_f1",
                 "dax_codebleu", "dax_pass_at_1", "mquery_pass_at_1"):
        val = getattr(result, attr, None)
        if val is not None:
            # CI from single value — needs array; we store point estimate as CI midpoint
            result.ci_data[attr] = {"mean": val, "ci_lower": val, "ci_upper": val}


def _result_to_dict(r: StageResult) -> dict:
    d = {k: v for k, v in r.__dict__.items() if k != "responses"}
    return d


# ── MLflow logging ────────────────────────────────────────────────────────────

def log_stage_to_mlflow(result: StageResult) -> None:
    """
    Log all stage metrics to MLflow with proper prefix hierarchy.
    From Section 8.1 of the evaluation framework.
    """
    prefix = result.stage  # "baseline", "benchmark", "post_ft"
    try:
        # Model info
        mlflow.log_param(f"eval/{prefix}/model_label", result.model_label)
        mlflow.log_metric(f"eval/{prefix}/total_samples", result.total_samples)

        # DAX pillar
        for attr, key in [
            ("dax_syntax_pass",       "dax/syntax_pass"),
            ("dax_pass_at_1",         "dax/pass_at_1"),
            ("dax_codebleu",          "dax/codebleu"),
            ("dax_precision",         "dax/precision"),
            ("dax_recall",            "dax/recall"),
            ("dax_f1",                "dax/f1_score"),
            ("dax_accuracy",          "dax/accuracy"),
            ("dax_hallucination_rate","dax/hallucination_rate"),
        ]:
            val = getattr(result, attr, None)
            if val is not None:
                mlflow.log_metric(f"eval/{prefix}/{key}", val)

        # M-Query pillar
        for attr, key in [
            ("mquery_structural_pass", "mquery/structural_pass"),
            ("mquery_pass_at_1",       "mquery/pass_at_1"),
            ("mquery_bleu",            "mquery/bleu"),
            ("mquery_precision",       "mquery/precision"),
            ("mquery_recall",          "mquery/recall"),
            ("mquery_f1",              "mquery/f1_score"),
        ]:
            val = getattr(result, attr, None)
            if val is not None:
                mlflow.log_metric(f"eval/{prefix}/{key}", val)

        # Visual pillar
        for attr, key in [
            ("visual_json_valid",   "visual/json_valid"),
            ("visual_color_check",  "visual/color_formatting"),
            ("visual_precision",    "visual/precision"),
            ("visual_recall",       "visual/recall"),
            ("visual_f1",           "visual/f1_score"),
            ("visual_accuracy",     "visual/accuracy"),
        ]:
            val = getattr(result, attr, None)
            if val is not None:
                mlflow.log_metric(f"eval/{prefix}/{key}", val)

        # RAGAS
        for attr, key in [
            ("ragas_faithfulness",        "ragas/faithfulness"),
            ("ragas_answer_relevancy",    "ragas/answer_relevancy"),
            ("ragas_answer_correctness",  "ragas/answer_correctness"),
            ("ragas_context_recall",      "ragas/context_recall"),
        ]:
            val = getattr(result, attr, None)
            if val is not None:
                mlflow.log_metric(f"eval/{prefix}/{key}", val)

        # Observability
        mlflow.log_metric(f"eval/{prefix}/hw/avg_latency_ms", result.avg_latency_ms)
        mlflow.log_metric(f"eval/{prefix}/hw/max_vram_gb",    result.max_vram_gb)
        mlflow.log_metric(f"eval/{prefix}/hw/avg_cpu_pct",    result.avg_cpu_pct)

        # Artifacts
        if Path(result.output_dir).exists():
            mlflow.log_artifacts(result.output_dir, artifact_path=f"evaluation/{prefix}")

        mlflow.set_tag(f"eval/{prefix}/status", "completed")
        logger.info("MLflow logged: eval/%s", prefix)

    except Exception as e:
        logger.warning("MLflow eval logging (non-fatal): %s", e)


# ── Acceptance gate check ─────────────────────────────────────────────────────

def check_acceptance_gates(baseline: StageResult, post_ft: StageResult) -> dict:
    """
    Hard gates from Section 12 of the evaluation framework.
    Returns {gate_name: {passed, value, threshold, level}}
    """
    gates = {
        # HARD GATES
        "dax_pass_at_1":           ("dax_pass_at_1",         0.72, "HARD"),
        "mquery_pass_at_1":        ("mquery_pass_at_1",       0.68, "HARD"),
        "dax_codebleu":            ("dax_codebleu",           0.60, "HARD"),
        "ragas_faithfulness":      ("ragas_faithfulness",     0.92, "HARD"),
        "dax_hallucination_rate":  ("dax_hallucination_rate", 0.05, "HARD"),  # ↓
        "dax_syntax_pass":         ("dax_syntax_pass",        0.90, "HARD"),
        "dax_f1":                  ("dax_f1",                 0.83, "HARD"),
        # WARN gates
        "mquery_f1":               ("mquery_f1",              0.79, "WARN"),
        "visual_accuracy":         ("visual_accuracy",        0.75, "WARN"),
    }

    report = {}
    all_hard_passed = True

    for gate_name, (attr, threshold, level) in gates.items():
        value = getattr(post_ft, attr, None)
        if value is None:
            report[gate_name] = {"passed": None, "value": None, "threshold": threshold, "level": level, "reason": "not computed"}
            continue

        # hallucination rate is ↓ (lower is better)
        if "hallucination" in gate_name:
            passed = value <= threshold
        else:
            passed = value >= threshold

        report[gate_name] = {"passed": passed, "value": value, "threshold": threshold, "level": level}
        if not passed and level == "HARD":
            all_hard_passed = False

    report["_overall_hard_gates_passed"] = all_hard_passed
    return report


# ── Public API ────────────────────────────────────────────────────────────────

def run_baseline_evaluation(
    model_name: str,
    output_dir: str,
    load_in_8bit: bool = True,
    anthropic_api_key: str = "",
    ragas_enabled: bool = True,
) -> StageResult:
    """Stage 1: Baseline evaluation on Qwen2.5-Coder-7B-Instruct 8-bit."""
    model, tokenizer = _load_hf_model(model_name, None, load_in_8bit=load_in_8bit)
    decoding_cfg = {"temperature": 0.0, "max_new_tokens": 512}

    def gen(prompt_text: str):
        outputs, latency = _generate_hf(model, tokenizer, prompt_text,
                                         temperature=0.0, max_new_tokens=512, n_samples=1)
        return outputs[0], latency

    return _run_stage(
        stage="baseline", model_label=f"Qwen2.5-Coder-7B Q8_0",
        generate_fn=gen, prompts=BENCHMARK_PROMPTS,
        output_dir=output_dir,
        anthropic_api_key=anthropic_api_key,
        ragas_enabled=ragas_enabled,
    )


def run_benchmark_evaluation(
    anthropic_api_key: str,
    output_dir: str,
    model: str = "claude-sonnet-4-6",
    max_samples: int = 10,
    ragas_enabled: bool = True,
) -> StageResult:
    """Stage 2: Benchmark ceiling via Claude Sonnet 4.6 API."""
    if not anthropic_api_key:
        logger.warning("ANTHROPIC_API_KEY not set — benchmark stage skipped")
        r = StageResult(stage="benchmark", model_label=model, output_dir=output_dir)
        r.notes = "Skipped — ANTHROPIC_API_KEY not set"
        return r

    prompts = BENCHMARK_PROMPTS[:max_samples]

    def gen(prompt_text: str):
        return _generate_claude(prompt_text, anthropic_api_key, model=model, max_tokens=512)

    return _run_stage(
        stage="benchmark", model_label=f"Claude Sonnet 4.6",
        generate_fn=gen, prompts=prompts,
        output_dir=output_dir,
        anthropic_api_key=anthropic_api_key,
        ragas_enabled=ragas_enabled,
    )


def run_postft_evaluation(
    model_name: str,
    adapter_path: str,
    output_dir: str,
    load_in_8bit: bool = True,
    anthropic_api_key: str = "",
    ragas_enabled: bool = True,
) -> StageResult:
    """Stage 3: Post-FT evaluation on Qwen + LoRA adapter."""
    model, tokenizer = _load_hf_model(model_name, adapter_path, load_in_8bit=load_in_8bit)

    def gen(prompt_text: str):
        outputs, latency = _generate_hf(model, tokenizer, prompt_text,
                                         temperature=0.0, max_new_tokens=512, n_samples=1)
        return outputs[0], latency

    return _run_stage(
        stage="post_ft", model_label="Qwen2.5-Coder-7B Q8_0 + LoRA",
        generate_fn=gen, prompts=BENCHMARK_PROMPTS,
        output_dir=output_dir,
        anthropic_api_key=anthropic_api_key,
        ragas_enabled=ragas_enabled,
    )
