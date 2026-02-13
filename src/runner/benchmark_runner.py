"""
Core benchmark runner orchestrating model loading, warmup, measurement, and result collection.

The BenchmarkRunner handles the full lifecycle of a benchmark session:
1. Load model and tokenizer with the specified configuration
2. Prepare standardized inputs for consistent measurement
3. Run warmup iterations to stabilize GPU state
4. Run measurement iterations collecting latency, per-token timestamps, and GPU metrics
5. Aggregate results and save to JSON / push to HuggingFace Hub
"""

import gc
import json
import logging
import os
import re
import tempfile
import time
from datetime import datetime
from queue import Queue
from typing import Any

import torch
from datasets import Dataset
from huggingface_hub import HfApi
from tqdm import trange

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    GenerationMixin,
)
from transformers.generation.streamers import BaseStreamer
from transformers.utils import is_torch_accelerator_available

from ..config.benchmark_config import BenchmarkConfig
from ..metrics.statistics import BenchmarkMetadata, BenchmarkResult, pretty_print_dict
from ..metrics.hardware_monitor import GPUMonitor, GPURawMetrics
from ..utils.memory import flush_memory


try:
    from kernels import Mode, kernelize  # noqa: F401
except ImportError:
    kernelize = None
    Mode = None


# A default prompt for consistent benchmarking across configurations.
DEFAULT_PROMPT = "\n".join([
    "The French Revolution was a period of political and societal change in France that began with the Estates General of 1789 and ended with the Coup of 18 Brumaire on 9 November 1799.",
    "Many of the revolution's ideas are considered fundamental principles of liberal democracy, and its values remain central to modern French political discourse.",
    "It was caused by a combination of social, political, and economic factors which the existing regime proved unable to manage.",
    "Financial crisis and widespread social distress led to the convocation of the Estates General in May 1789, its first meeting since 1614.",
    "The representatives of the Third Estate broke away and re-constituted themselves as a National Assembly in June.",
    "The Storming of the Bastille in Paris on 14 July led to a series of radical measures by the Assembly, including the abolition of feudalism, state control over the Catholic Church in France, and issuing the Declaration of the Rights of Man and of the Citizen.",
    "The next three years were dominated by a struggle for political control.",
    "King Louis XVI's attempted flight to Varennes in June 1791 further discredited the monarchy.",
])

PUSH_TO_HUB_TOKEN = os.getenv("PUSH_TO_HUB_TOKEN", None)


def _compact_json_numeric_arrays(data: dict) -> str:
    """Serialize dict to JSON with compact numeric arrays."""
    pattern = r"\[\s*\n\s*((?:\d+(?:\.\d+)?\s*,\s*)*\d+(?:\.\d+)?)\s*\n\s*\]"

    def _replace(match: re.Match) -> str:
        content = re.sub(r"\s+", " ", match.group(1)).strip()
        return f"[{content}]"

    return re.sub(
        pattern, _replace, json.dumps(data, indent=4, default=str), flags=re.DOTALL
    )


class BenchmarkStreamer(BaseStreamer):
    """Streaming callback that captures per-token generation timestamps.

    Used during model.generate() to record the wall-clock time at which
    each token is produced, enabling TTFT and ITL computation.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.timeout = kwargs.pop("timeout", 10)
        self.timestamps: list[float] = []
        self.text_queue: Queue = Queue()
        self.stop_signal = None

    def put(self, value: Any) -> None:
        """Record a timestamp when a token is generated."""
        self.timestamps.append(time.perf_counter())
        self.text_queue.put(value)

    def end(self) -> None:
        """Signal end of generation."""
        self.timestamps.append(time.perf_counter())
        self.text_queue.put(self.stop_signal)

    def __iter__(self) -> "BenchmarkStreamer":
        return self

    def __next__(self) -> Any:
        value = self.text_queue.get(timeout=self.timeout)
        if value == self.stop_signal:
            raise StopIteration()
        return value


class BenchmarkRunner:
    """Orchestrates benchmark execution for a given model across configurations.

    Manages the model lifecycle (load, benchmark, cleanup) and collects results
    with metadata for each configuration.

    Args:
        logger: Logger instance for progress and debug output.
        output_dir: Directory for saving JSON result files.
        branch_name: Git branch name for result metadata.
        commit_id: Git commit hash for result metadata.
        commit_message: Git commit message for result metadata.

    Example:
        >>> import logging
        >>> logger = logging.getLogger("benchmark")
        >>> runner = BenchmarkRunner(logger, output_dir="./results")
        >>> timestamp, results = runner.run_benchmarks(
        ...     "meta-llama/Llama-3.2-1B",
        ...     [BenchmarkConfig(batch_size=1, sequence_length=128)],
        ... )
    """

    def __init__(
        self,
        logger: logging.Logger,
        output_dir: str | None = None,
        branch_name: str | None = None,
        commit_id: str | None = None,
        commit_message: str | None = None,
    ) -> None:
        self.logger = logger
        self.output_dir = output_dir or os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "benchmark_results"
        )
        self.branch_name = branch_name
        self.commit_id = commit_id or "unknown"
        self.commit_message = commit_message
        os.makedirs(self.output_dir, exist_ok=True)

        self._setup_for = ""
        self.model: GenerationMixin | None = None
        self.device_type = (
            torch.accelerator.current_accelerator().type
            if is_torch_accelerator_available()
            else "cuda"
        )
        self.torch_module = getattr(torch, self.device_type, torch.cuda)

    def cleanup(self) -> None:
        """Delete the current model and flush GPU memory."""
        del self.model
        self.model = None
        flush_memory()

    def setup_benchmark(self, model_id: str, config: BenchmarkConfig) -> None:
        """Load model and tokenizer and prepare inputs for a benchmark configuration.

        Args:
            model_id: HuggingFace model identifier.
            config: Benchmark configuration specifying input dimensions and optimizations.
        """
        if self._setup_for != model_id:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.tokenizer.eos_token = self.tokenizer.pad_token
            self._setup_for = model_id

        self.inputs = self.tokenizer(
            [DEFAULT_PROMPT] * config.batch_size,
            return_tensors="pt",
            max_length=config.sequence_length,
            truncation=True,
            return_attention_mask=True,
        ).to(config.device)
        self.inputs["use_cache"] = True

        gen_kwargs: dict[str, Any] = {
            "do_sample": False,
            "max_new_tokens": config.num_tokens_to_generate,
        }
        if config.compile_config is not None:
            gen_kwargs["compile_config"] = config.compile_config
            if not config.continuous_batching:
                gen_kwargs["cache_implementation"] = "static"

        generation_config = GenerationConfig(**gen_kwargs)

        self.logger.debug(f"Loading model {model_id} on device {config.device}...")
        dtype = getattr(torch, config.dtype.removeprefix("torch."))
        use_kernels = config.kernelize and kernelize is not None and Mode is not None
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            attn_implementation=config.attn_implementation,
            generation_config=generation_config,
            use_kernels=use_kernels,
            device_map=config.device,
        ).eval()

    def run_benchmark(
        self, config: BenchmarkConfig, num_tokens_to_profile: int = 0
    ) -> BenchmarkResult | None:
        """Run a single benchmark scenario (warmup + measurement).

        Args:
            config: The benchmark configuration to run.
            num_tokens_to_profile: If > 0, run a profiling pass after measurement.

        Returns:
            BenchmarkResult with accumulated measurements, or None if the config failed.
        """
        with torch.no_grad():
            self.logger.info(f"Running benchmark scenario: {config.name}")

            # Validate with a single warmup run
            flush_memory()
            e2e_latency = self.time_generate(config, warmup=True)[0]
            if e2e_latency < 0:
                self.logger.warning(f"Skipping config {config.name}: invalid latency")
                return None

            # Warmup phase
            self.logger.info(f"Warming up ({config.warmup_iterations} iterations)...")
            for _ in trange(config.warmup_iterations, desc="Warmup"):
                self.time_generate(config, warmup=True)

            # Measurement phase
            result = BenchmarkResult()
            self.logger.info(f"Measuring ({config.measurement_iterations} iterations)...")
            for _ in trange(config.measurement_iterations, desc="Benchmarking"):
                e2e, timestamps, output_info, gpu_metrics = self.time_generate(
                    config, warmup=False
                )
                result.accumulate(e2e, timestamps, output_info, gpu_metrics)

            return result

    def time_generate(
        self, config: BenchmarkConfig, warmup: bool
    ) -> tuple[float, list[list[float]], str, GPURawMetrics | None]:
        """Execute a single generation pass and collect timing data.

        Args:
            config: Benchmark configuration.
            warmup: If True, skip GPU monitoring (results will be discarded).

        Returns:
            Tuple of (e2e_latency, per_token_timestamps, decoded_output, gpu_metrics).
        """
        gpu_monitor = None
        if config.gpu_monitoring and not warmup:
            gpu_monitor = GPUMonitor(logger=self.logger)
            gpu_monitor.start()

        if config.continuous_batching:
            inputs = self.inputs["input_ids"].tolist()
            t0 = time.perf_counter()
            outputs = self.model.generate_batch(
                inputs, allow_block_sharing=False, record_timestamps=True
            )
        else:
            streamer = BenchmarkStreamer()
            t0 = time.perf_counter()
            outputs = self.model.generate(**self.inputs, streamer=streamer)

        t1 = time.perf_counter()
        gpu_metrics = gpu_monitor.stop_and_collect() if gpu_monitor else None

        input_len = self.inputs["input_ids"].size(-1)
        if config.continuous_batching:
            timestamps = [o.timestamps[:] for o in outputs.values()]
            results = torch.tensor([o.generated_tokens[:] for o in outputs.values()])
        else:
            timestamps = [streamer.timestamps[1:]]  # skip input-token timestamp
            results = outputs[:, input_len:]
        outputs = None
        flush_memory(flush_compile=False)

        if results.size(-1) != config.num_tokens_to_generate:
            raise RuntimeError(
                f"Generated {results.size(-1)} tokens, expected {config.num_tokens_to_generate}"
            )

        decoded = self.tokenizer.decode(results[0], skip_special_tokens=True)
        output_info = f"{tuple(results.shape)} | {decoded}"
        e2e = t1 - t0
        timestamps = torch.tensor(timestamps).sub(t0).tolist()

        self.logger.info(
            f"Generation done in {e2e:.2f}s. "
            f"Memory: {self.torch_module.memory_allocated() / 1024**2:.2f} MB"
        )
        return e2e, timestamps, output_info, gpu_metrics

    @torch.inference_mode()
    def run_benchmarks(
        self,
        model_id: str,
        benchmark_configs: list[BenchmarkConfig],
        num_tokens_to_profile: int = 0,
        pretty_print_summary: bool = True,
        summarized: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        """Run multiple benchmark configurations for one model.

        Args:
            model_id: HuggingFace model identifier.
            benchmark_configs: List of configurations to benchmark.
            num_tokens_to_profile: If > 0, profile this many tokens per config.
            pretty_print_summary: Print a summary table after completion.
            summarized: Save summarized (compact) results.

        Returns:
            Tuple of (timestamp, results_dict) where results_dict maps config
            hashes to metadata, measurements, and config.
        """
        all_results: dict[str, Any] = {}
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        start_time = time.perf_counter()
        n_configs = len(benchmark_configs)

        for i, config in enumerate(benchmark_configs):
            if config.hash in all_results:
                self.logger.info(
                    f"Skipping duplicate config {config.name} ({i + 1}/{n_configs})"
                )
                continue

            self.setup_benchmark(model_id, config)
            self.logger.info(
                f"Running benchmark {i + 1}/{n_configs}: {config.name}"
            )

            try:
                result = self.run_benchmark(config, num_tokens_to_profile)
            except Exception as e:
                self.logger.error(f"Error in scenario {config.name}: {repr(e)}")
                result = None

            all_results[config.hash] = {
                "metadata": BenchmarkMetadata(
                    model_id=model_id,
                    branch_name=self.branch_name,
                    commit_id=self.commit_id,
                    commit_message=self.commit_message,
                    success=result is not None,
                ),
                "measurements": result if result is not None else BenchmarkResult(),
                "config": config,
            }

            self.cleanup()
            self.save_results(model_id, all_results, timestamp=timestamp, summarized=summarized)

        if not all_results:
            raise RuntimeError("No benchmarks ran successfully")

        if pretty_print_summary:
            elapsed = time.perf_counter() - start_time
            print()
            print("=" * 100)
            print(f"Finished {len(all_results)} benchmarks in {elapsed:.2f}s")
            first = next(iter(all_results.values()))
            meta = first["metadata"].to_dict()
            hw = meta.pop("hardware_info")
            pretty_print_dict(meta | hw, tabs=1)
            for entry in all_results.values():
                print("=" * 100)
                print(f"Config: {entry['config'].infer_name(compact=False)}\n")
                entry["measurements"].pprint(
                    batch_size=entry["config"].batch_size,
                    num_generated_tokens=entry["config"].num_tokens_to_generate,
                    tabs=1,
                )
            print("=" * 100)

        return timestamp, all_results

    def save_results(
        self,
        model_name: str,
        results: dict,
        timestamp: str = "",
        summarized: bool = True,
    ) -> str:
        """Save benchmark results to a JSON file.

        Args:
            model_name: Model identifier (used for directory/filename).
            results: Results dictionary from run_benchmarks.
            timestamp: Timestamp string for filename. Auto-generated if empty.
            summarized: If True, omit raw GPU metrics and timestamps.

        Returns:
            Path to the saved JSON file.
        """
        safe_name = model_name.replace("/", "_")
        model_dir = os.path.join(self.output_dir, safe_name)
        os.makedirs(model_dir, exist_ok=True)

        timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{safe_name}_benchmark_{timestamp}.json"
        filepath = os.path.join(model_dir, filename)

        converted = {}
        for cfg_hash, entry in results.items():
            converted[cfg_hash] = {
                "metadata": entry["metadata"].to_dict(),
                "measurements": entry["measurements"].to_dict(summarized=summarized),
                "config": entry["config"].to_dict(),
            }

        with open(filepath, "w") as f:
            f.write(_compact_json_numeric_arrays(converted))

        self.logger.info(f"Results saved to {filepath}")
        return filepath

    def push_results_to_hub(
        self, dataset_id: str, results: dict[str, Any], timestamp: str
    ) -> None:
        """Upload benchmark results to a HuggingFace Hub dataset.

        Args:
            dataset_id: Target dataset repository ID (e.g., "username/benchmark-results").
            results: Results dictionary from run_benchmarks.
            timestamp: Timestamp for organizing uploads.

        Raises:
            ValueError: If PUSH_TO_HUB_TOKEN environment variable is not set.
        """
        if PUSH_TO_HUB_TOKEN is None:
            raise ValueError(
                "PUSH_TO_HUB_TOKEN environment variable is required for Hub uploads."
            )

        api = HfApi()
        for summarized in [False, True]:
            self.logger.info(
                f"Pushing {len(results)} results to {dataset_id} (summarized={summarized})"
            )
            rows = []
            for cfg_hash, entry in results.items():
                rows.append({
                    "benchmark_config_hash": cfg_hash,
                    "config": entry["config"].to_dict(),
                    "measurements": entry["measurements"].to_dict(summarized=summarized),
                    "metadata": entry["metadata"].to_dict(),
                })

            ds = Dataset.from_list(rows)
            with tempfile.TemporaryDirectory() as tmp:
                label = "summarized_results" if summarized else "full_results"
                jsonl_path = os.path.join(tmp, f"{label}.jsonl")
                with open(jsonl_path, "w") as f:
                    f.write("\n".join(json.dumps(ex, ensure_ascii=False) for ex in ds))

                ts = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
                hub_path = f"{label}/benchmark_run_{ts}.jsonl"
                api.upload_file(
                    path_or_fileobj=jsonl_path,
                    path_in_repo=hub_path,
                    repo_id=dataset_id,
                    repo_type="dataset",
                    token=PUSH_TO_HUB_TOKEN,
                )
                self.logger.info(f"Uploaded to {dataset_id}/{hub_path}")
