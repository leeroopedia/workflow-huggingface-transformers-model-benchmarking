"""
GPU hardware metrics collection for benchmarking.

Monitors GPU utilization and memory usage during benchmark runs using
a separate process for minimal interference with the measured workload.
Supports NVIDIA (via pynvml), AMD (via amdsmi), and Intel (via xpu-smi).
"""

import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from enum import Enum
from logging import Logger
from multiprocessing import Pipe, Process
from multiprocessing.connection import Connection
from typing import Any

import psutil
import torch

from transformers.utils import is_torch_accelerator_available

_logger = logging.getLogger(__name__)


def _get_device_name_and_memory() -> tuple[str, float]:
    """Return the name and total memory (GB) of GPU device 0."""
    device_type = (
        torch.accelerator.current_accelerator().type
        if is_torch_accelerator_available()
        else "cuda"
    )
    module = getattr(torch, device_type, torch.cuda)
    props = module.get_device_properties(0)
    return props.name, props.total_memory / 1024**3


class HardwareInfo:
    """Collect and store hardware environment information.

    Captures GPU name, memory, Python/PyTorch/CUDA versions, and
    general system information at initialization time.
    """

    def __init__(self) -> None:
        try:
            self.gpu_name, self.gpu_memory_total_gb = _get_device_name_and_memory()
        except Exception:
            self.gpu_name, self.gpu_memory_total_gb = None, None

        self.python_version = sys.version.split()[0]
        self.torch_version = torch.__version__
        self.cuda_version = (
            torch.version.cuda
            if hasattr(torch, "cuda") and torch.cuda.is_available()
            else None
        )
        self.cpu_count = psutil.cpu_count()
        self.memory_total_mb = int(psutil.virtual_memory().total / (1024 * 1024))

    def to_dict(self) -> dict[str, Any]:
        """Serialize hardware info to a dictionary."""
        return {
            "gpu_name": self.gpu_name,
            "gpu_memory_total_gb": self.gpu_memory_total_gb,
            "python_version": self.python_version,
            "torch_version": self.torch_version,
            "cuda_version": self.cuda_version,
            "cpu_count": self.cpu_count,
            "memory_total_mb": self.memory_total_mb,
        }


class GPUMonitoringStatus(Enum):
    """Status codes for GPU monitoring outcomes."""
    SUCCESS = "success"
    FAILED = "failed"
    NO_GPUS_AVAILABLE = "no_gpus_available"
    NO_SAMPLES_COLLECTED = "no_samples_collected"


@dataclass
class GPURawMetrics:
    """Raw GPU utilization and memory samples collected during a benchmark run.

    Attributes:
        utilization: GPU utilization percentage per sample.
        memory_used: GPU memory used in GB per sample.
        timestamps: Elapsed time in seconds per sample (relative to timestamp_0).
        timestamp_0: Absolute start time of monitoring.
        monitoring_status: Outcome of the monitoring attempt.
    """
    utilization: list[float]
    memory_used: list[float]
    timestamps: list[float]
    timestamp_0: float
    monitoring_status: GPUMonitoringStatus

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "utilization": self.utilization,
            "memory_used": self.memory_used,
            "timestamps": self.timestamps,
            "timestamp_0": self.timestamp_0,
            "monitoring_status": self.monitoring_status.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GPURawMetrics":
        """Deserialize from dictionary."""
        return cls(
            utilization=data["utilization"],
            memory_used=data["memory_used"],
            timestamps=data["timestamps"],
            timestamp_0=data["timestamp_0"],
            monitoring_status=GPUMonitoringStatus(data["monitoring_status"]),
        )


def _get_nvidia_gpu_stats(device_handle: Any) -> tuple[int, float]:
    """Read utilization and memory from an NVIDIA GPU via pynvml."""
    import pynvml
    utilization = pynvml.nvmlDeviceGetUtilizationRates(device_handle).gpu
    memory_info = pynvml.nvmlDeviceGetMemoryInfo(device_handle)
    return int(utilization), float(memory_info.used / 1024**3)


def _get_amd_gpu_stats(device_handle: Any) -> tuple[int, float]:
    """Read utilization and memory from an AMD GPU via amdsmi."""
    import amdsmi
    utilization = amdsmi.amdsmi_get_gpu_activity(device_handle)["gfx_activity"]
    memory_used = amdsmi.amdsmi_get_gpu_vram_usage(device_handle)["vram_used"]
    return int(utilization), float(memory_used) / 1024**3


def _get_intel_xpu_stats() -> tuple[int, float]:
    """Read utilization and memory from an Intel XPU via xpu-smi."""
    output = subprocess.check_output(["xpu-smi", "dump", "-m", "5,18", "-n", "1"])
    lines = output.decode("utf-8").strip().split("\n")
    stats = []
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) < 4:
            continue
        util_str = parts[2].strip()
        mem_str = parts[3].strip()
        if util_str != "N/A" and mem_str != "N/A":
            stats.append((int(float(util_str)), float(mem_str) / 1024))
    if not stats:
        return 0, 0.0
    stats.sort(key=lambda x: x[0], reverse=True)
    return stats[0]


class GPUMonitor:
    """Monitor GPU utilization during benchmark execution using a separate process.

    Starts a background process that samples GPU metrics at regular intervals
    to minimize interference with the benchmarked workload.

    Args:
        sample_interval_sec: Time between samples in seconds. Default 0.05 (50ms).
        logger: Logger instance. Falls back to module logger if None.

    Example:
        >>> monitor = GPUMonitor()
        >>> monitor.start()
        >>> # ... run benchmark ...
        >>> metrics = monitor.stop_and_collect()
        >>> print(f"Collected {len(metrics.utilization)} samples")
    """

    def __init__(self, sample_interval_sec: float = 0.05, logger: Logger | None = None):
        self.sample_interval_sec = sample_interval_sec
        self.logger = logger if logger is not None else _logger
        self.gpu_type: str | None = None
        self.process: Process | None = None

        device_type = (
            torch.accelerator.current_accelerator().type
            if is_torch_accelerator_available()
            else "cuda"
        )
        module = getattr(torch, device_type, torch.cuda)
        self.num_gpus = module.device_count()
        if self.num_gpus == 0:
            self.logger.warning(f"No GPUs detected by torch.{device_type}.device_count().")
            return

        device_name, _ = _get_device_name_and_memory()
        name_lower = device_name.lower()
        if "amd" in name_lower:
            self.gpu_type = "amd"
        elif "nvidia" in name_lower:
            self.gpu_type = "nvidia"
        elif "intel" in name_lower or device_type == "xpu":
            self.gpu_type = "intel"
        else:
            self.logger.warning(f"Unsupported GPU for monitoring: {device_name}")

    @staticmethod
    def _monitor_worker(gpu_type: str, interval: float, conn: Connection) -> None:
        """Background worker that collects GPU samples until signaled to stop."""
        utilization_samples: list[float] = []
        memory_samples: list[float] = []
        time_samples: list[float] = []
        handle = None

        if gpu_type == "amd":
            import amdsmi
            amdsmi.amdsmi_init()
            handle = amdsmi.amdsmi_get_processor_handles()[0]
        elif gpu_type == "nvidia":
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)

        try:
            conn.send(0)  # Signal ready
        except Exception:
            return

        stop = False
        while not stop:
            try:
                if gpu_type == "amd":
                    util, mem = _get_amd_gpu_stats(handle)
                elif gpu_type == "nvidia":
                    util, mem = _get_nvidia_gpu_stats(handle)
                elif gpu_type == "intel":
                    util, mem = _get_intel_xpu_stats()
                else:
                    break
                utilization_samples.append(util)
                memory_samples.append(mem)
                time_samples.append(time.time())
            except Exception:
                pass
            stop = conn.poll(interval)

        if gpu_type == "amd":
            try:
                import amdsmi
                amdsmi.amdsmi_shut_down()
            except Exception:
                pass
        elif gpu_type == "nvidia":
            try:
                import pynvml
                pynvml.nvmlShutdown()
            except Exception:
                pass

        try:
            conn.send((utilization_samples, memory_samples, time_samples))
        except Exception:
            pass
        conn.close()

    def start(self) -> None:
        """Start the background GPU monitoring process."""
        if self.gpu_type is None:
            self.logger.debug("GPU monitoring skipped (no supported GPU)")
            return

        self.child_conn, self.parent_conn = Pipe()
        self.process = Process(
            target=GPUMonitor._monitor_worker,
            args=(self.gpu_type, self.sample_interval_sec, self.child_conn),
            daemon=True,
        )
        self.process.start()
        if self.process.is_alive():
            self.parent_conn.recv()  # Wait for ready signal
        self.logger.debug("GPU monitoring started")

    def stop_and_collect(self) -> GPURawMetrics:
        """Stop monitoring and return the collected metrics.

        Returns:
            GPURawMetrics with utilization, memory, and timing data.
        """
        if self.process is None:
            return GPURawMetrics(
                utilization=[], memory_used=[], timestamps=[],
                timestamp_0=0.0,
                monitoring_status=GPUMonitoringStatus.NO_GPUS_AVAILABLE,
            )

        process_failed = False
        if not self.process.is_alive():
            process_failed = True
            gpu_util, gpu_mem, timestamps = [], [], []
        else:
            self.parent_conn.send(0)  # Signal stop
            try:
                gpu_util, gpu_mem, timestamps = self.parent_conn.recv()
            except Exception:
                process_failed = True
                gpu_util, gpu_mem, timestamps = [], [], []

        self.parent_conn.close()
        self.process.join(timeout=2.0)
        if self.process.is_alive():
            self.process.terminate()

        if gpu_util:
            t0 = timestamps[0]
            return GPURawMetrics(
                utilization=gpu_util,
                memory_used=gpu_mem,
                timestamps=[t - t0 for t in timestamps],
                timestamp_0=t0,
                monitoring_status=GPUMonitoringStatus.SUCCESS,
            )
        elif process_failed:
            return GPURawMetrics(
                utilization=[], memory_used=[], timestamps=[],
                timestamp_0=0.0,
                monitoring_status=GPUMonitoringStatus.FAILED,
            )
        else:
            return GPURawMetrics(
                utilization=[], memory_used=[], timestamps=[],
                timestamp_0=0.0,
                monitoring_status=GPUMonitoringStatus.NO_SAMPLES_COLLECTED,
            )
