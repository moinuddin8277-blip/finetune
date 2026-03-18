"""
src/monitoring/hardware_monitor.py
────────────────────────────────────
pynvml + psutil hardware telemetry.
Runs as a background daemon thread during training.
All metrics logged to MLflow → visible in Azure ML Studio → Metrics.
"""

import logging
import threading
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class HardwareSnapshot:
    gpu_memory_used_gb:  float = 0.0
    gpu_memory_total_gb: float = 0.0
    gpu_utilisation_pct: float = 0.0
    gpu_temperature_c:   float = 0.0
    cpu_usage_pct:       float = 0.0
    ram_used_gb:         float = 0.0
    ram_total_gb:        float = 0.0
    tokens_per_second:   float = 0.0
    gpu_name:            str   = "N/A"


class HardwareMonitor:
    def __init__(self, gpu_index: int = 0):
        self._ok     = False
        self._handle = None
        self._name   = "N/A"
        try:
            import pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            name = pynvml.nvmlDeviceGetName(self._handle)
            self._name = name.decode() if isinstance(name, bytes) else name
            self._ok   = True
            logger.info("GPU detected: %s", self._name)
        except Exception as e:
            logger.warning("pynvml unavailable (%s) — GPU metrics will be 0", e)

    def snapshot(self) -> HardwareSnapshot:
        s = HardwareSnapshot(gpu_name=self._name)
        try:
            import psutil
            s.cpu_usage_pct = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            s.ram_used_gb  = round(vm.used  / 1e9, 2)
            s.ram_total_gb = round(vm.total / 1e9, 2)
        except Exception:
            pass
        if self._ok:
            try:
                import pynvml
                mem  = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                temp = pynvml.nvmlDeviceGetTemperature(
                    self._handle, pynvml.NVML_TEMPERATURE_GPU
                )
                s.gpu_memory_used_gb  = round(mem.used  / 1e9, 2)
                s.gpu_memory_total_gb = round(mem.total / 1e9, 2)
                s.gpu_utilisation_pct = util.gpu
                s.gpu_temperature_c   = temp
            except Exception:
                pass
        return s


def start_hw_monitor_thread(
    monitor: HardwareMonitor,
    stop_event: threading.Event,
    interval_sec: int = 30,
) -> threading.Thread:
    """
    Start a daemon thread that logs hardware metrics to MLflow every N seconds.
    Call stop_event.set() after trainer.train() returns to stop the thread.
    """
    import mlflow

    def _loop():
        step = 0
        while not stop_event.is_set():
            snap = monitor.snapshot()
            try:
                mlflow.log_metric("hw/gpu_memory_used_gb",  snap.gpu_memory_used_gb,  step=step)
                mlflow.log_metric("hw/gpu_utilisation_pct", snap.gpu_utilisation_pct, step=step)
                mlflow.log_metric("hw/cpu_usage_pct",       snap.cpu_usage_pct,       step=step)
                mlflow.log_metric("hw/ram_used_gb",         snap.ram_used_gb,         step=step)
            except Exception:
                pass
            step += 1
            stop_event.wait(interval_sec)

    t = threading.Thread(target=_loop, daemon=True, name="hw_monitor")
    t.start()
    return t
