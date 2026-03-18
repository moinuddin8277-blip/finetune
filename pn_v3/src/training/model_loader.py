"""
src/training/model_loader.py
─────────────────────────────
Model loading via Unsloth FastLanguageModel.

Supports:
  source = "huggingface"  → direct from HuggingFace Hub (Lightning AI / testing)
  source = "azure_blob"   → download from Azure Blob then load locally (production)

Quantisation:
  load_in_8bit=True  → 8-bit (bitsandbytes) — default for Lightning AI
  load_in_4bit=True  → 4-bit NF4 (Unsloth internal) — more aggressive compression

CRITICAL:
  - Unsloth handles BnB config internally — do NOT pass BitsAndBytesConfig
  - dtype=bfloat16 + bf16=True in TrainingArguments must match
  - use_gradient_checkpointing='unsloth' + gradient_checkpointing=True coexist safely
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import mlflow
import torch

logger = logging.getLogger(__name__)


def download_model_from_blob(blob_cfg: dict, local_dir: str) -> str:
    """Download model from Azure Blob Storage (production path)."""
    try:
        from azure.storage.blob import BlobServiceClient
        from azure.identity import DefaultAzureCredential
    except ImportError:
        raise ImportError(
            "Install: pip install azure-storage-blob azure-identity"
        )

    account_name = blob_cfg["account_name"]
    container    = blob_cfg["container_name"]
    blob_prefix  = blob_cfg.get("model_blob_prefix", "")
    account_url  = f"https://{account_name}.blob.core.windows.net"

    logger.info("Downloading model from Azure Blob: %s/%s%s", account_url, container, blob_prefix)
    os.makedirs(local_dir, exist_ok=True)

    credential       = DefaultAzureCredential()
    client           = BlobServiceClient(account_url=account_url, credential=credential)
    container_client = client.get_container_client(container)

    blobs = list(container_client.list_blobs(name_starts_with=blob_prefix))
    if not blobs:
        raise FileNotFoundError(f"No blobs found at {account_url}/{container}/{blob_prefix}")

    for blob in blobs:
        relative = blob.name[len(blob_prefix):].lstrip("/")
        if not relative:
            continue
        out_path = Path(local_dir) / relative
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            container_client.get_blob_client(blob.name).download_blob().readinto(f)

    logger.info("Model downloaded to: %s", local_dir)
    return local_dir


def load_model_and_tokenizer(
    model_cfg: dict[str, Any],
    lora_cfg: dict[str, Any],
) -> tuple:
    """
    Load Qwen2.5-Coder-7B-Instruct with Unsloth and apply QLoRA.

    8-bit mode (Lightning AI default):
      model_cfg.load_in_8bit = true
      model_cfg.load_in_4bit = false

    4-bit mode (Azure A100, more memory efficient):
      model_cfg.load_in_4bit = true
      model_cfg.load_in_8bit = false
    """
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        raise ImportError("Install: pip install unsloth[colab-new]")

    source = model_cfg.get("source", "huggingface")

    if source == "azure_blob":
        blob_cfg   = model_cfg.get("azure_blob", {})
        local_dir  = blob_cfg.get("local_download_dir", "model_cache/")
        model_path = download_model_from_blob(blob_cfg, local_dir)
        logger.info("Loading model from Azure Blob cache: %s", model_path)
    else:
        model_path = model_cfg.get("hf_model_id", "Qwen/Qwen2.5-Coder-7B-Instruct")
        logger.info("Loading model from HuggingFace Hub: %s", model_path)

    max_seq_length = model_cfg.get("max_seq_length", 4096)
    load_in_4bit   = model_cfg.get("load_in_4bit", False)
    load_in_8bit   = model_cfg.get("load_in_8bit", True)
    dtype_str      = model_cfg.get("dtype", "bfloat16")
    dtype          = torch.bfloat16 if dtype_str == "bfloat16" else torch.float16

    # If both are False, default to 8-bit
    if not load_in_4bit and not load_in_8bit:
        load_in_8bit = True

    quant_mode = "4-bit NF4" if load_in_4bit else "8-bit"
    logger.info("Quantisation mode: %s", quant_mode)

    # Unsloth handles BnB config internally — no BitsAndBytesConfig needed
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name     = model_path,
        max_seq_length = max_seq_length,
        dtype          = dtype,
        load_in_4bit   = load_in_4bit,
        trust_remote_code = True,
    )

    # Apply QLoRA
    target_modules = lora_cfg.get("target_modules", [
        "q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"
    ])
    model = FastLanguageModel.get_peft_model(
        model,
        r                         = lora_cfg["r"],
        target_modules            = target_modules,
        lora_alpha                = lora_cfg["lora_alpha"],
        lora_dropout              = lora_cfg.get("lora_dropout", 0.05),
        bias                      = lora_cfg.get("bias", "none"),
        use_gradient_checkpointing = lora_cfg.get("use_gradient_checkpointing", "unsloth"),
        random_state              = 42,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct       = trainable / total * 100
    logger.info("Model ready | %s | trainable=%s/%s (%.3f%%)",
                quant_mode, f"{trainable:,}", f"{total:,}", pct)

    try:
        mlflow.log_param("model_name",         model_path)
        mlflow.log_param("model_source",        source)
        mlflow.log_param("model_dtype",         dtype_str)
        mlflow.log_param("quantisation_mode",   quant_mode)
        mlflow.log_param("max_seq_length",      max_seq_length)
        mlflow.log_param("load_in_4bit",        load_in_4bit)
        mlflow.log_param("load_in_8bit",        load_in_8bit)
        mlflow.log_param("lora_rank",           lora_cfg["r"])
        mlflow.log_param("lora_alpha",          lora_cfg["lora_alpha"])
        mlflow.log_param("trainable_params",    trainable)
        mlflow.log_param("trainable_pct",       round(pct, 4))
        import transformers as _tf, trl as _trl, peft as _peft
        mlflow.log_param("transformers_version", _tf.__version__)
        mlflow.log_param("trl_version",          _trl.__version__)
        mlflow.log_param("peft_version",         _peft.__version__)
        try:
            import unsloth as _ul
            mlflow.log_param("unsloth_version", _ul.__version__)
        except Exception:
            pass
    except Exception as e:
        logger.warning("MLflow param logging (non-fatal): %s", e)

    return model, tokenizer


def save_lora_adapter(model, tokenizer, adapter_path: str) -> None:
    os.makedirs(adapter_path, exist_ok=True)
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    logger.info("LoRA adapter saved: %s", adapter_path)
