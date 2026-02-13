"""
Statistical aggregation and result data classes for benchmarking.

Provides:
- compute_basic_statistics: Calculate mean, std, min, median, max, p95 over measurements.
- BenchmarkMetadata: Metadata about each benchmark run (model, commit, hardware).
- BenchmarkResult: Accumulated measurements with TTFT, ITL, throughput, and GPU metrics.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .hardware_monitor import GPURawMetrics, HardwareInfo


def compute_basic_statistics(measurements: list[float]) -> dict[str, float]:
    """Compute summary statistics over a list of measurements.

    Args:
        measurements: Raw measurement values (e.g., latencies in seconds).

    Returns:
        Dictionary with keys: avg, std, min, med, max, p95.
    """
    if not measurements:
        return {"avg": 0, "std": 0, "min": 0, "med": 0, "max": 0, "p95": 0}
    return {
        "avg": float(np.mean(measurements)),
        "std": float(np.std(measurements)),
        "min": float(np.min(measurements)),
        "med": float(np.median(measurements)),
        "max": float(np.max(measurements)),
        "p95": float(np.percentile(measurements, 95)),
    }


def add_unit_to_duration(stats: dict[str, float]) -> dict[str, str]:
    """Format duration statistics with human-readable units.

    Args:
        stats: Dictionary of statistic name -> duration in seconds.

    Returns:
        Dictionary of statistic name -> formatted string (e.g., "12.50ms").
    """
    result = {}
    for key, value in stats.items():
        if value > 3600:
            result[key] = f"{value / 3600:.2f}hr"
        elif value > 60:
            result[key] = f"{value / 60:.2f}min"
        elif value > 1:
            result[key] = f"{value:.2f}s"
        elif value > 1e-3:
            result[key] = f"{value * 1e3:.2f}ms"
        elif value > 1e-6:
            result[key] = f"{value * 1e6:.2f}us"
        else:
            result[key] = f"{value * 1e9:.2f}ns"
    return result


def _equalize_and_collate(stats: dict[str, dict[str, str]]) -> dict[str, str]:
    """Align column widths and collapse stats into single-line strings for printing."""
    keys = ["avg", "std", "min", "med", "max", "p95"]
    for key in keys:
        max_len = max(len(s[key]) for s in stats.values())
        for s in stats.values():
            s[key] = s[key].ljust(max_len)
    return {
        name: " ".join(f"{k}={s[k]}" for k in keys)
        for name, s in stats.items()
    }


def pretty_print_dict(data: dict[str, str], tabs: int = 0) -> None:
    """Print a dictionary with aligned keys."""
    max_key = max(len(k) for k in data)
    for key, value in data.items():
        indent = "  " * tabs
        padded = key.ljust(max_key + 1, ".")
        print(f"{indent}{padded}: {value}")


@dataclass
class BenchmarkMetadata:
    """Metadata collected for each benchmark run.

    Attributes:
        model_id: HuggingFace model identifier.
        timestamp: ISO-format UTC timestamp.
        branch_name: Git branch name.
        commit_id: Git commit hash.
        commit_message: Git commit message.
        hardware_info: Captured hardware environment.
        success: Whether the benchmark completed successfully.
    """
    model_id: str
    timestamp: str
    branch_name: str
    commit_id: str
    commit_message: str
    hardware_info: HardwareInfo
    success: bool

    def __init__(
        self,
        model_id: str,
        commit_id: str,
        branch_name: str = "main",
        commit_message: str = "",
        success: bool = True,
    ) -> None:
        self.model_id = model_id
        self.timestamp = datetime.now(timezone.utc).isoformat()
        self.branch_name = branch_name
        self.commit_id = commit_id
        self.commit_message = commit_message
        self.hardware_info = HardwareInfo()
        self.success = success

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to dictionary."""
        return {
            "model_id": self.model_id,
            "timestamp": self.timestamp,
            "branch_name": self.branch_name,
            "commit_id": self.commit_id,
            "commit_message": self.commit_message,
            "hardware_info": self.hardware_info.to_dict(),
            "success": self.success,
        }


class BenchmarkResult:
    """Accumulated results from multiple benchmark iterations.

    Collects per-iteration measurements and computes derived metrics:
    - Time to first token (TTFT)
    - Inter-token latency (ITL)
    - Throughput (tokens/second)

    Example:
        >>> result = BenchmarkResult()
        >>> result.accumulate(1.5, [[0.1, 0.2, 0.3]], "output text", None)
        >>> stats = compute_basic_statistics(result.e2e_latency)
    """

    def __init__(self) -> None:
        self.e2e_latency: list[float] = []
        self._timestamps: list[list[float]] = []
        self.time_to_first_token: list[float] = []
        self.inter_token_latency: list[float] = []
        self.shape_and_decoded_outputs: list[str] = []
        self.gpu_metrics: list[GPURawMetrics | None] = []

    def accumulate(
        self,
        e2e_latency: float,
        timestamps: list[list[float]],
        shape_and_decoded_output: str,
        gpu_metrics: GPURawMetrics | None,
    ) -> None:
        """Add one iteration's measurements to the result.

        Args:
            e2e_latency: End-to-end wall-clock time in seconds.
            timestamps: Per-batch per-token timestamps (relative to generation start).
            shape_and_decoded_output: Shape info and decoded text for validation.
            gpu_metrics: Raw GPU metrics or None if monitoring was disabled.
        """
        self.e2e_latency.append(e2e_latency)
        self._timestamps.append(timestamps)
        self._accumulate_ttft_and_itl(timestamps)
        self.shape_and_decoded_outputs.append(shape_and_decoded_output)
        self.gpu_metrics.append(gpu_metrics)

    def _accumulate_ttft_and_itl(self, timestamps: list[list[float]]) -> None:
        """Derive TTFT and ITL from per-token timestamps."""
        ts = np.array(timestamps)
        ttft = float(np.min(ts[:, 0]))
        itl = float(np.mean(ts[:, -1] - ts[:, 0]) / (ts.shape[1] - 1))
        self.time_to_first_token.append(ttft)
        self.inter_token_latency.append(itl)

    def get_throughput(self, total_generated_tokens: int) -> list[float]:
        """Compute throughput for each iteration.

        Args:
            total_generated_tokens: batch_size * num_tokens_to_generate.

        Returns:
            List of throughput values in tokens/second.
        """
        return [total_generated_tokens / lat for lat in self.e2e_latency]

    def to_dict(self, summarized: bool = False) -> dict[str, Any]:
        """Serialize results to dictionary.

        Args:
            summarized: If True, omit raw GPU metrics and timestamps to reduce size.
        """
        if summarized or all(gm is None for gm in self.gpu_metrics):
            gpu_metrics = None
        else:
            gpu_metrics = [gm.to_dict() for gm in self.gpu_metrics]
        return {
            "e2e_latency": self.e2e_latency,
            "time_to_first_token": self.time_to_first_token,
            "inter_token_latency": self.inter_token_latency,
            "shape_and_decoded_outputs": self.shape_and_decoded_outputs,
            "gpu_metrics": gpu_metrics,
            "timestamps": None if summarized else self._timestamps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BenchmarkResult":
        """Deserialize from dictionary."""
        if data["gpu_metrics"] is None:
            gpu_metrics = [None] * len(data["e2e_latency"])
        else:
            gpu_metrics = [GPURawMetrics.from_dict(gm) for gm in data["gpu_metrics"]]
        timestamps = data["timestamps"] or [None] * len(data["e2e_latency"])

        instance = cls()
        instance.e2e_latency = data["e2e_latency"]
        instance._timestamps = timestamps
        instance.time_to_first_token = data["time_to_first_token"]
        instance.inter_token_latency = data["inter_token_latency"]
        instance.shape_and_decoded_outputs = data["shape_and_decoded_outputs"]
        instance.gpu_metrics = gpu_metrics
        return instance

    def pprint(self, batch_size: int = 0, num_generated_tokens: int = 0, tabs: int = 0) -> None:
        """Pretty-print summary statistics to stdout."""
        measurements = {
            "E2E Latency": add_unit_to_duration(compute_basic_statistics(self.e2e_latency)),
            "Time to First Token": add_unit_to_duration(
                compute_basic_statistics(self.time_to_first_token)
            ),
        }
        if self.inter_token_latency:
            measurements["Inter-Token Latency"] = add_unit_to_duration(
                compute_basic_statistics(self.inter_token_latency)
            )
        if batch_size > 0:
            throughput = compute_basic_statistics(
                self.get_throughput(batch_size * num_generated_tokens)
            )
            measurements["Throughput"] = {
                k: f"{v:.2f}tok/s" for k, v in throughput.items()
            }
        formatted = _equalize_and_collate(measurements)
        pretty_print_dict(formatted, tabs=tabs)
