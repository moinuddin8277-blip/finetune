"""
src/training/callbacks.py — Training callbacks
Pylance fix: direct import without module-level re-assignment.
"""
from __future__ import annotations
import logging, math, time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

logger = logging.getLogger(__name__)

try:
    import torch; _TORCH_OK = True
except ImportError:
    _TORCH_OK = False

try:
    from transformers import (
        TrainerCallback,       # type: ignore[assignment]
        TrainerControl,        # type: ignore[assignment]
        TrainerState,          # type: ignore[assignment]
        TrainingArguments,     # type: ignore[assignment]
    ); _HF_OK = True
except ImportError:
    _HF_OK = False
    class TrainerCallback:    # type: ignore[no-redef]
        pass
    class TrainerControl:     # type: ignore[no-redef]
        pass
    class TrainerState:       # type: ignore[no-redef]
        pass
    class TrainingArguments:  # type: ignore[no-redef]
        pass

try:
    import mlflow; _MLFLOW_OK = True
except ImportError:
    _MLFLOW_OK = False

def _log_metric(key: str, value: float, step: int | None = None) -> None:
    if _MLFLOW_OK:
        try: mlflow.log_metric(key, value, step=step)
        except Exception: pass

def _log_param(key: str, value: object) -> None:
    if _MLFLOW_OK:
        try: mlflow.log_param(key, value)
        except Exception: pass

class PerplexityCallback(TrainerCallback):  # type: ignore[misc]
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or "eval_loss" not in metrics: return
        ppl = math.exp(min(metrics["eval_loss"], 20))
        _log_metric("eval/perplexity", ppl, step=state.global_step)
        logger.info("Perplexity: %.4f (step=%d)", ppl, state.global_step)

class HardwareMetricsCallback(TrainerCallback):  # type: ignore[misc]
    def __init__(self, log_every_n_steps: int = 25) -> None:
        self._n = log_every_n_steps
        self._nvml_ok = False; self._handle = None
        self._step_start_time: float | None = None
        try:
            import pynvml; pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0); self._nvml_ok = True
        except Exception as e:
            logger.warning("pynvml unavailable: %s", e)

    def on_step_begin(self, args, state, control, **kwargs) -> None:
        if state.global_step % self._n == 0:
            self._step_start_time = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs) -> None:
        if state.global_step % self._n != 0: return
        step = state.global_step
        if self._step_start_time is not None:
            elapsed = time.perf_counter() - self._step_start_time
            if elapsed > 0:
                _log_metric("hw/tokens_per_second",
                    round(args.per_device_train_batch_size * args.gradient_accumulation_steps / elapsed, 1), step=step)
            self._step_start_time = None
        try:
            import psutil
            _log_metric("hw/cpu_usage_pct", psutil.cpu_percent(), step=step)
            _log_metric("hw/ram_used_gb", round(psutil.virtual_memory().used / 1e9, 2), step=step)
        except Exception: pass
        if self._nvml_ok:
            try:
                import pynvml
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                _log_metric("hw/gpu_memory_used_gb",  round(mem.used / 1e9, 2), step=step)
                _log_metric("hw/gpu_utilisation_pct", util.gpu, step=step)
            except Exception: pass

class GradientMonitorCallback(TrainerCallback):  # type: ignore[misc]
    def on_step_end(self, args, state, control, **kwargs) -> None:
        gn = getattr(state, "grad_norm", None)
        if gn is None: return
        gn = float(gn); step = state.global_step
        _log_metric("train/grad_norm", gn, step=step)
        if gn > 10.0:
            logger.warning("Gradient explosion: %.4f at step %d", gn, step)
            _log_metric("train/grad_norm_spike", gn, step=step)

class CheckpointPathCallback(TrainerCallback):  # type: ignore[misc]
    def __init__(self, resume_from_checkpoint: str | None, output_dir: str, save_steps: int) -> None:
        self._resume = resume_from_checkpoint; self._output_dir = output_dir
        self._save_steps = save_steps; self._saved: list[str] = []

    def on_train_begin(self, args, state, control, **kwargs) -> None:
        if self._resume:
            if not Path(str(self._resume)).exists():
                _log_param("failure_reason", "checkpoint_path_missing")
                raise FileNotFoundError(f"resume_from_checkpoint='{self._resume}' not found. Use explicit path.")
            _log_param("resumed_from_checkpoint", self._resume)
        else:
            _log_param("resumed_from_checkpoint", "none_fresh_start")
        _log_param("checkpoint_save_steps", args.save_steps)
        _log_param("checkpoint_output_dir", args.output_dir)

    def on_save(self, args, state, control, **kwargs) -> None:
        step = state.global_step
        ckpt = str(Path(args.output_dir) / f"checkpoint-{step}")
        self._saved.append(ckpt)
        _log_param(f"checkpoint_saved_step_{step}", ckpt)
        _log_metric("checkpointing/last_saved_step", step, step=step)
        logger.info("Checkpoint saved → %s", ckpt)

    def on_train_end(self, args, state, control, **kwargs) -> None:
        _log_param("all_checkpoints", ",".join(self._saved))
        _log_metric("checkpointing/total_checkpoints_saved", len(self._saved))
