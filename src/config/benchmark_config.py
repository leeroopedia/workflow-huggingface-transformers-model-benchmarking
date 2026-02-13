"""
Benchmark configuration for defining individual benchmark scenarios.

Each BenchmarkConfig specifies the input dimensions (batch size, sequence length,
tokens to generate), optimization settings (attention implementation, compilation,
kernelization), and measurement parameters (warmup/measurement iterations).

Multiple configs can be generated via coverage levels or adapted from base configs
using the Cartesian product of parameter lists.
"""

import hashlib
import itertools
import json
import logging
from typing import Any

import torch

from transformers.generation.configuration_utils import CompileConfig
from transformers.utils import is_torch_accelerator_available

logger = logging.getLogger(__name__)


def _is_flash_attn_available() -> bool:
    """Check if Flash Attention 2 is available."""
    try:
        from transformers.utils.import_utils import is_flash_attn_2_available
        return is_flash_attn_2_available()
    except ImportError:
        return False


class BenchmarkConfig:
    """Configuration for a single benchmark scenario.

    Defines the full set of parameters for one benchmark run, including input
    dimensions, attention implementation, compilation mode, and measurement
    iteration counts.

    Args:
        warmup_iterations: Number of warmup runs before measurement. Default 5.
        measurement_iterations: Number of measured runs. Default 20.
        gpu_monitoring: Whether to collect GPU utilization/memory metrics. Default True.
        continuous_batching: Use continuous batching mode instead of standard generate. Default False.
        batch_size: Number of sequences per batch. Default 1.
        sequence_length: Input prompt token count. Default 128.
        num_tokens_to_generate: Tokens to generate per sequence. Default 128.
        attn_implementation: Attention backend ("eager", "sdpa", "flash_attention_2", "flex_attention").
        compile_kwargs: Arguments for torch.compile via CompileConfig. None disables compilation.
        kernelize: Whether to enable Hub kernel optimizations. Default False.
        name: Optional human-readable name. Auto-inferred if None.
        skip_validity_check: Skip configuration compatibility checks. Default False.

    Example:
        >>> config = BenchmarkConfig(
        ...     batch_size=4,
        ...     sequence_length=256,
        ...     num_tokens_to_generate=64,
        ...     attn_implementation="sdpa",
        ... )
        >>> print(config.name)
    """

    all_attn_implementations = ["flash_attention_2", "eager", "sdpa", "flex_attention"]
    all_compiled_modes = [None, "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"]

    def __init__(
        self,
        warmup_iterations: int = 5,
        measurement_iterations: int = 20,
        gpu_monitoring: bool = True,
        continuous_batching: bool = False,
        batch_size: int = 1,
        sequence_length: int = 128,
        num_tokens_to_generate: int = 128,
        attn_implementation: str = "eager",
        compile_kwargs: dict[str, Any] | None = None,
        kernelize: bool = False,
        name: str | None = None,
        skip_validity_check: bool = False,
    ) -> None:
        self.warmup_iterations = warmup_iterations
        self.measurement_iterations = measurement_iterations
        self.gpu_monitoring = gpu_monitoring
        self.continuous_batching = continuous_batching
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.num_tokens_to_generate = num_tokens_to_generate
        self.attn_implementation = attn_implementation

        if compile_kwargs is None:
            self.compile_config = None
        else:
            compile_kwargs["fullgraph"] = compile_kwargs.get("fullgraph", True)
            self.compile_config = CompileConfig(**compile_kwargs)
        self.kernelize = kernelize

        self.dtype = "torch.bfloat16"
        self.device = (
            torch.accelerator.current_accelerator().type
            if is_torch_accelerator_available()
            else "cuda"
        )

        self.check_validity(skip_validity_check)
        self.name = name if name is not None else self.infer_name()

    def check_validity(self, skip_validity_check: bool = False) -> None:
        """Validate configuration compatibility and adjust invalid combinations."""
        if skip_validity_check:
            return

        if self.attn_implementation == "flash_attention_2" and not _is_flash_attn_available():
            logger.warning("Flash Attention 2 is not available. Defaulting to SDPA.")
            self.attn_implementation = "sdpa"

        if (
            not self.continuous_batching
            and self.attn_implementation == "flash_attention_2"
            and self.compile_config is not None
        ):
            logger.warning(
                "flash_attention_2 + compile + generate is not supported. Disabling compile."
            )
            self.compile_config = None

        if self.attn_implementation == "flex_attention" and self.continuous_batching:
            logger.warning(
                "flex_attention does not support continuous batching. Disabling continuous batching."
            )
            self.continuous_batching = False

        if (
            self.continuous_batching
            and self.compile_config is not None
            and self.compile_config.mode not in ["default", "max-autotune-no-cudagraphs"]
        ):
            logger.warning(
                f"Continuous batching with compile mode '{self.compile_config.mode}' "
                "is not supported. Changing to 'default'."
            )
            self.compile_config.mode = "default"

    @property
    def hash(self) -> str:
        """Return a unique hash for this configuration."""
        return hashlib.sha256(json.dumps(self.to_dict()).encode()).hexdigest()

    def infer_name(self, compact: bool = True) -> str:
        """Infer a human-readable name from the configuration parameters.

        Args:
            compact: Use abbreviated format if True, verbose format if False.

        Returns:
            Human-readable configuration name string.
        """
        if compact:
            iter_str = f"w{self.warmup_iterations}_i{self.measurement_iterations}"
            gpu_str = "monitored" if self.gpu_monitoring else "unmonitored"
            dims_str = f"b{self.batch_size}_s{self.sequence_length}_n{self.num_tokens_to_generate}"
            attn_str = self.attn_implementation
            compile_str = (
                f"compiled_{self.compile_config.mode}"
                if self.compile_config is not None
                else "uncompiled"
            )
            kernel_str = "kernelized" if self.kernelize else "unkernelized"
            cb_str = "cb" if self.continuous_batching else "generate"
            sep = "-"
        else:
            iter_str = f"{self.warmup_iterations} warmup, {self.measurement_iterations} iterations"
            gpu_str = ("with" if self.gpu_monitoring else "no") + " GPU monitoring"
            dims_str = (
                f"batch size {self.batch_size}, sequence length {self.sequence_length}, "
                f"{self.num_tokens_to_generate} generated tokens"
            )
            attn_str = f"{self.attn_implementation} attention"
            compile_str = "compiled" if self.compile_config is not None else "not compiled"
            kernel_str = "kernelized" if self.kernelize else "not kernelized"
            cb_str = "continuous batching" if self.continuous_batching else "regular generate"
            sep = ", "
        return sep.join([iter_str, gpu_str, dims_str, attn_str, compile_str, kernel_str, cb_str])

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a dictionary."""
        return {
            "name": self.name,
            "warmup_iterations": self.warmup_iterations,
            "measurement_iterations": self.measurement_iterations,
            "gpu_monitoring": self.gpu_monitoring,
            "continuous_batching": self.continuous_batching,
            "batch_size": self.batch_size,
            "sequence_length": self.sequence_length,
            "num_tokens_to_generate": self.num_tokens_to_generate,
            "attn_implementation": self.attn_implementation,
            "compile_kwargs": (
                self.compile_config.to_dict() if self.compile_config is not None else None
            ),
            "kernelize": self.kernelize,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], skip_validity_check: bool = False) -> "BenchmarkConfig":
        """Create a BenchmarkConfig from a dictionary.

        Args:
            data: Dictionary with configuration parameters.
            skip_validity_check: Skip compatibility validation.

        Returns:
            New BenchmarkConfig instance.
        """
        return cls(
            warmup_iterations=data.get("warmup_iterations", 5),
            measurement_iterations=data.get("measurement_iterations", 20),
            gpu_monitoring=data.get("gpu_monitoring", False),
            continuous_batching=data.get("continuous_batching", False),
            batch_size=data.get("batch_size", 1),
            sequence_length=data.get("sequence_length", 128),
            num_tokens_to_generate=data.get("num_tokens_to_generate", 128),
            attn_implementation=data.get("attn_implementation", "eager"),
            compile_kwargs=data.get("compile_kwargs"),
            kernelize=data.get("kernelize", False),
            name=data.get("name"),
            skip_validity_check=skip_validity_check,
        )


def adapt_configs(
    configs: list[BenchmarkConfig],
    warmup_iterations: int | list[int] = 5,
    measurement_iterations: int | list[int] = 20,
    batch_size: int | list[int] = 1,
    sequence_length: int | list[int] = 128,
    num_tokens_to_generate: int | list[int] = 128,
    gpu_monitoring: bool | list[bool] = True,
) -> list[BenchmarkConfig]:
    """Create new configs by applying parameter overrides as a Cartesian product.

    Takes a list of base configs and one or more parameter values. When a parameter
    is a list, all combinations are generated.

    Args:
        configs: Base configurations to adapt.
        warmup_iterations: Warmup count(s).
        measurement_iterations: Measurement count(s).
        batch_size: Batch size(s).
        sequence_length: Sequence length(s).
        num_tokens_to_generate: Token generation count(s).
        gpu_monitoring: GPU monitoring flag(s).

    Returns:
        List of adapted BenchmarkConfig instances.
    """
    parameters = (
        x if isinstance(x, list) else [x]
        for x in [
            warmup_iterations,
            measurement_iterations,
            batch_size,
            sequence_length,
            num_tokens_to_generate,
            gpu_monitoring,
        ]
    )
    iterator = itertools.product(*parameters)

    adapted_configs = []
    for warmup, measurement, bs, seqlen, ntok, monitor in iterator:
        for config in configs:
            d = config.to_dict()
            d["warmup_iterations"] = warmup
            d["measurement_iterations"] = measurement
            d["batch_size"] = bs
            d["sequence_length"] = seqlen
            d["num_tokens_to_generate"] = ntok
            d["gpu_monitoring"] = monitor
            d.pop("name", None)
            adapted_configs.append(BenchmarkConfig.from_dict(d))
    return adapted_configs


def get_config_by_level(level: int) -> list[BenchmarkConfig]:
    """Generate benchmark configurations for a given coverage level.

    Coverage levels control how many configuration combinations are tested:
        - Level 0: Minimal — flex_attention with default compile only.
        - Level 1: Standard — adds flash_attention_2, eager+compile, continuous batching.
        - Level 2: Extended — adds sdpa+compile, kernelized variants.
        - Level 3: Cross-product of all attention implementations x compile on/off.
        - Level 4: Full cross-product including all compile modes.

    Args:
        level: Coverage level from 0 (minimal) to 4 (exhaustive).

    Returns:
        List of BenchmarkConfig instances for the requested coverage level.
    """
    configs: list[BenchmarkConfig] = []

    if level >= 3:
        for attn in BenchmarkConfig.all_attn_implementations:
            compile_modes = (
                BenchmarkConfig.all_compiled_modes if level >= 4 else [None, "default"]
            )
            for mode in compile_modes:
                compile_kwargs = {"mode": mode} if mode is not None else None
                for kernelize_on in [False, True]:
                    for cb_on in [False, True]:
                        configs.append(
                            BenchmarkConfig(
                                attn_implementation=attn,
                                compile_kwargs=compile_kwargs,
                                kernelize=kernelize_on,
                                continuous_batching=cb_on,
                            )
                        )
        return configs

    if level >= 0:
        configs.append(BenchmarkConfig(attn_implementation="flex_attention", compile_kwargs={}))
    if level >= 1:
        configs.append(BenchmarkConfig(attn_implementation="flash_attention_2"))
        configs.append(BenchmarkConfig(attn_implementation="eager", compile_kwargs={}))
        configs.append(
            BenchmarkConfig(attn_implementation="flash_attention_2", continuous_batching=True)
        )
    if level >= 2:
        configs.append(BenchmarkConfig(attn_implementation="sdpa", compile_kwargs={}))
        configs.append(
            BenchmarkConfig(
                attn_implementation="flex_attention", compile_kwargs={}, kernelize=True
            )
        )
        configs.append(BenchmarkConfig(attn_implementation="flash_attention_2", kernelize=True))
        configs.append(BenchmarkConfig(attn_implementation="sdpa", continuous_batching=True))

    return configs
