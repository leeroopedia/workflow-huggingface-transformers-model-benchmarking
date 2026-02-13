#!/usr/bin/env python3
"""
Run inference benchmarks for HuggingFace Transformer models.

Measures end-to-end latency, time-to-first-token, inter-token latency, and
throughput across multiple configurations (attention backends, compile modes,
batch sizes, sequence lengths).

Usage:
    # Basic benchmark with a single configuration
    python scripts/run_benchmark.py \\
        --model-id meta-llama/Llama-3.2-1B \\
        --batch-size 1 \\
        --sequence-length 128 \\
        --num-tokens-to-generate 128

    # Sweep multiple input shapes
    python scripts/run_benchmark.py \\
        --model-id meta-llama/Llama-3.2-1B \\
        --batch-size 1 4 \\
        --sequence-length 128 512 \\
        --num-tokens-to-generate 64 128 \\
        --level 2

    # Load configs from a file
    python scripts/run_benchmark.py \\
        --model-id meta-llama/Llama-3.2-1B \\
        --config-file config/examples/quick_test.json \\
        --batch-size 1 \\
        --sequence-length 128 \\
        --num-tokens-to-generate 64

    # Push results to HuggingFace Hub
    python scripts/run_benchmark.py \\
        --model-id meta-llama/Llama-3.2-1B \\
        --batch-size 1 \\
        --sequence-length 128 \\
        --num-tokens-to-generate 128 \\
        --push-result-to-dataset username/benchmark-results
"""

import argparse
import json
import logging
import sys
import uuid

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from src.config.benchmark_config import BenchmarkConfig, adapt_configs, get_config_by_level
from src.runner.benchmark_runner import BenchmarkRunner

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("benchmark")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-id", type=str, required=True,
        help="HuggingFace model identifier (e.g., meta-llama/Llama-3.2-1B)",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for benchmark results (default: ./benchmark_results)",
    )
    parser.add_argument(
        "--log-level", type=str, choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="WARNING", help="Logging verbosity",
    )
    parser.add_argument(
        "--warmup", "-w", type=int, default=3,
        help="Number of warmup iterations (default: 3)",
    )
    parser.add_argument(
        "--iterations", "-i", type=int, default=10,
        help="Number of measurement iterations (default: 10)",
    )
    parser.add_argument(
        "--batch-size", "-b", type=int, nargs="+", required=True,
        help="Batch size(s) — multiple values create a parameter sweep",
    )
    parser.add_argument(
        "--sequence-length", "-s", type=int, nargs="+", required=True,
        help="Input sequence length(s)",
    )
    parser.add_argument(
        "--num-tokens-to-generate", "-n", type=int, nargs="+", required=True,
        help="Number of tokens to generate (must be > 1)",
    )
    parser.add_argument(
        "--level", type=int, default=1,
        help=(
            "Coverage level (0-4): 0=minimal, 1=standard, 2=extended, "
            "3=cross-product, 4=exhaustive. Default: 1"
        ),
    )
    parser.add_argument(
        "--config-file", type=str, default=None,
        help="Path to a JSON or JSONL config file with benchmark configurations",
    )
    parser.add_argument("--branch-name", type=str, help="Git branch name for metadata")
    parser.add_argument("--commit-id", type=str, help="Git commit ID for metadata")
    parser.add_argument("--commit-message", type=str, help="Git commit message for metadata")
    parser.add_argument(
        "--no-gpu-monitoring", action="store_true",
        help="Disable GPU utilization/memory monitoring during benchmarks",
    )
    parser.add_argument(
        "--push-result-to-dataset", type=str, default=None,
        help="HuggingFace dataset ID to upload results (requires PUSH_TO_HUB_TOKEN env var)",
    )
    args = parser.parse_args()

    # Configure logging
    logging.getLogger().setLevel(getattr(logging, args.log_level.upper()))
    run_id = str(uuid.uuid4())[:8]
    logger.info(f"Benchmark run: {run_id}")

    # Validate token generation counts
    if any(n <= 1 for n in args.num_tokens_to_generate):
        parser.error("--num-tokens-to-generate values must be > 1 (needed for ITL computation)")

    # Build configuration list
    if args.config_file is not None:
        if args.config_file.endswith(".json"):
            with open(args.config_file) as f:
                dicts = [json.load(f)]
        elif args.config_file.endswith(".jsonl"):
            with open(args.config_file) as f:
                dicts = [json.loads(line) for line in f if line.strip().startswith("{")]
        else:
            parser.error(f"Unsupported config file format: {args.config_file}")
        configs = [BenchmarkConfig.from_dict(d) for d in dicts]
    else:
        configs = get_config_by_level(args.level)

    # Adapt configs with CLI parameter sweeps
    configs = adapt_configs(
        configs,
        warmup_iterations=args.warmup,
        measurement_iterations=args.iterations,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        num_tokens_to_generate=args.num_tokens_to_generate,
        gpu_monitoring=not args.no_gpu_monitoring,
    )

    logger.info(f"Running {len(configs)} benchmark configuration(s)")

    # Execute benchmarks
    runner = BenchmarkRunner(
        logger=logger,
        output_dir=args.output_dir,
        branch_name=args.branch_name,
        commit_id=args.commit_id,
        commit_message=args.commit_message,
    )
    timestamp, results = runner.run_benchmarks(
        args.model_id,
        configs,
        pretty_print_summary=True,
    )

    # Optionally push to Hub
    if args.push_result_to_dataset and results:
        runner.push_results_to_hub(args.push_result_to_dataset, results, timestamp)


if __name__ == "__main__":
    main()
