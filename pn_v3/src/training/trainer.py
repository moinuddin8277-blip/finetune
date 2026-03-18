"""
src/training/trainer.py
────────────────────────
Step 3: Fine-Tuning (PowerNativeTrainer + SFTTrainer)

Uses callbacks from src/training/callbacks.py (document Section 5 directory).
NaN/Inf abort lives in compute_loss() — callbacks are read-only observers.
"""

import logging
import os
from typing import Any

import mlflow
import torch
from datasets import DatasetDict
from transformers import EarlyStoppingCallback, TrainingArguments
from trl import SFTTrainer

from src.training.callbacks import (
    CheckpointPathCallback,
    GradientMonitorCallback,
    HardwareMetricsCallback,
    PerplexityCallback,
)

logger = logging.getLogger(__name__)


class PowerNativeTrainer(SFTTrainer):
    """
    SFTTrainer subclass with hard NaN/Inf abort in compute_loss().
    Callbacks are read-only observers — abort logic must live here.
    RuntimeError terminates the job cleanly; MLflow records the reason.
    """

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        result = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
        loss   = result[0] if return_outputs else result
        step   = self.state.global_step
        if torch.isnan(loss) or torch.isinf(loss):
            reason = f"nan_inf_loss_step_{step}"
            try:
                mlflow.log_param("abort_reason", reason)
            except Exception:
                pass
            raise RuntimeError(
                f"NaN/Inf loss at step {step} — aborting. "
                "Check learning_rate, max_grad_norm, and data quality."
            )
        return result


def build_training_args(training_cfg: dict[str, Any], output_dir: str) -> TrainingArguments:
    """Build TrainingArguments from config dict (document Section 8.3/8.4).

    NOTE: Pylance may report 'No parameter named X' on the TrainingArguments()
    constructor below. These are false positives — Pylance resolves the class
    from its own bundled stubs which lag behind the installed transformers version.
    All parameters are valid in transformers>=4.51.3 (the pinned minimum).
    The # type: ignore[call-arg] suppresses these without changing runtime behaviour.
    """
    os.makedirs(output_dir, exist_ok=True)
    return TrainingArguments(  # type: ignore[call-arg]
        output_dir=output_dir,
        num_train_epochs=training_cfg.get("num_train_epochs", 3),
        max_steps=training_cfg.get("max_steps", -1),
        per_device_train_batch_size=training_cfg.get("per_device_train_batch_size", 2),
        per_device_eval_batch_size=training_cfg.get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=training_cfg.get("gradient_accumulation_steps", 8),
        learning_rate=float(training_cfg.get("learning_rate", 1e-4)),
        optim="paged_adamw_32bit",
        lr_scheduler_type=training_cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=float(training_cfg.get("warmup_ratio", 0.03)),
        weight_decay=float(training_cfg.get("weight_decay", 0.001)),
        max_grad_norm=float(training_cfg.get("max_grad_norm", 1.0)),
        # Precision — must match dtype=torch.bfloat16 in FastLanguageModel
        bf16=training_cfg.get("bf16", True),
        tf32=training_cfg.get("tf32", True),
        # gradient_checkpointing=True required as HF feature flag; Unsloth overrides impl
        gradient_checkpointing=training_cfg.get("gradient_checkpointing", True),
        # MUST point to Blob Storage in Azure ML — never /tmp (Section 9)
        save_steps=training_cfg.get("save_steps", 500),
        save_total_limit=training_cfg.get("save_total_limit", 3),
        load_best_model_at_end=training_cfg.get("load_best_model_at_end", True),
        metric_for_best_model=training_cfg.get("metric_for_best_model", "eval_loss"),
        # eval_strategy is the current name (renamed from evaluation_strategy in transformers>=4.45)
        eval_strategy=training_cfg.get("evaluation_strategy", "epoch"),
        eval_steps=training_cfg.get("eval_steps", None),
        logging_steps=training_cfg.get("logging_steps", 25),
        # report_to='mlflow' routes to Azure ML managed MLflow workspace (Section 8.4)
        report_to=training_cfg.get("report_to", "mlflow"),
        # seed=42 and data_seed=42 REQUIRED for reproducibility (Section 8.3)
        seed=training_cfg.get("seed", 42),
        data_seed=training_cfg.get("data_seed", 42),
        dataloader_num_workers=training_cfg.get("dataloader_num_workers", 4),
        remove_unused_columns=training_cfg.get("remove_unused_columns", False),
    )


def build_trainer(
    model,
    tokenizer,
    dataset: DatasetDict,
    training_cfg: dict[str, Any],
    output_dir: str,
    max_seq_length: int = 4096,
    resume_from_checkpoint: str | None = None,
) -> PowerNativeTrainer:
    """
    Build PowerNativeTrainer with all callbacks from callbacks.py.

    packing=True + formatting_func: batch-safe workaround for messages[] datasets.
    isinstance(messages[0], list) guard handles both batch and single-sample shapes.
    """
    from src.data.dataset_builder import formatting_func as _fmt_raw

    def _fmt(example):
        return _fmt_raw(example, tokenizer)

    training_args = build_training_args(training_cfg, output_dir)
    patience   = training_cfg.get("early_stopping_patience", 3)
    log_steps  = training_cfg.get("logging_steps", 25)
    save_steps = training_cfg.get("save_steps", 500)

    callbacks = [
        PerplexityCallback(),
        HardwareMetricsCallback(log_every_n_steps=log_steps),
        GradientMonitorCallback(),
        CheckpointPathCallback(
            resume_from_checkpoint=resume_from_checkpoint,
            output_dir=output_dir,
            save_steps=save_steps,
        ),
        EarlyStoppingCallback(early_stopping_patience=patience),
    ]

    trainer = PowerNativeTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        formatting_func=_fmt,
        packing=True,
        max_seq_length=max_seq_length,
        args=training_args,
        callbacks=callbacks,
    )

    # Log all training parameters (Section 12.1)
    try:
        bs = training_cfg.get("per_device_train_batch_size", 2)
        ga = training_cfg.get("gradient_accumulation_steps", 8)
        mlflow.log_param("batch_size_per_device",       bs)
        mlflow.log_param("gradient_accumulation_steps", ga)
        mlflow.log_param("effective_batch_size",        bs * ga)
        mlflow.log_param("learning_rate",               training_cfg.get("learning_rate"))
        mlflow.log_param("num_train_epochs",            training_cfg.get("num_train_epochs"))
        mlflow.log_param("warmup_ratio",                training_cfg.get("warmup_ratio"))
        mlflow.log_param("lr_scheduler_type",           training_cfg.get("lr_scheduler_type"))
        mlflow.log_param("max_seq_length",              max_seq_length)
        mlflow.log_param("packing",                     True)
        mlflow.log_param("save_steps",                  save_steps)
        mlflow.log_param("seed",                        training_cfg.get("seed", 42))
        mlflow.log_param("data_seed",                   training_cfg.get("data_seed", 42))
        mlflow.log_param("early_stopping_patience",     patience)
    except Exception as e:
        logger.warning("MLflow training param logging (non-fatal): %s", e)

    return trainer
