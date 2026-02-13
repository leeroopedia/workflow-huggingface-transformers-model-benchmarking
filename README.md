# HuggingFace Transformers Model Benchmarking

> Systematically measure and compare inference performance of Transformer models across attention backends, compilation modes, and input configurations.

## Overview

### What is this?

A benchmarking framework for measuring inference performance of HuggingFace Transformers models. It runs models through controlled generation scenarios and reports latency, throughput, and GPU utilization metrics with statistical rigor.

### Why use this?

Comparing model performance across different configurations (attention backends, torch.compile modes, batch sizes) requires careful methodology: GPU warmup, repeated measurements, per-token timing, and background hardware monitoring. This framework handles all of that, producing reproducible results that can be tracked across code changes.

### When to use this?

Use this workflow when you need to:

- Evaluate which attention backend is fastest for your model and hardware
- Measure the impact of `torch.compile` on generation speed
- Compare latency across different batch sizes and sequence lengths
- Establish performance baselines for regression tracking in CI
- Collect GPU utilization data alongside inference metrics

**Example use cases:**
- Benchmarking a new model release against the previous version
- Deciding between Flash Attention 2, SDPA, and Flex Attention for production deployment
- Measuring the throughput gain from torch.compile with different optimization levels
- Tracking performance regressions across commits in a HuggingFace Transformers fork

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (or AMD/Intel GPU)
- Sufficient GPU memory for your target model

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-transformers-model-benchmarking.git
cd workflow-huggingface-transformers-model-benchmarking
pip install -r requirements.txt
```

### Basic Usage

```bash
# Benchmark a model with default settings (coverage level 1)
python scripts/run_benchmark.py \
    --model-id meta-llama/Llama-3.2-1B \
    --batch-size 1 \
    --sequence-length 128 \
    --num-tokens-to-generate 128

# Quick test with fewer iterations
python scripts/run_benchmark.py \
    --model-id meta-llama/Llama-3.2-1B \
    --batch-size 1 \
    --sequence-length 64 \
    --num-tokens-to-generate 32 \
    --warmup 2 \
    --iterations 5 \
    --level 0
```

---

## Project Structure

```
workflow-huggingface-transformers-model-benchmarking/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default parameters reference
│   └── examples/
│       ├── quick_test.json        # Fast validation config
│       └── comprehensive.json     # Thorough benchmarking config
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── benchmark_config.py    # BenchmarkConfig, coverage levels, config adaptation
│   ├── runner/
│   │   ├── __init__.py
│   │   └── benchmark_runner.py    # BenchmarkRunner, model loading, measurement loop
│   ├── metrics/
│   │   ├── __init__.py
│   │   ├── statistics.py          # Statistical aggregation, BenchmarkResult
│   │   └── hardware_monitor.py    # GPU monitoring via background process
│   └── utils/
│       ├── __init__.py
│       └── memory.py              # GPU memory flushing and cache cleanup
└── scripts/
    └── run_benchmark.py           # CLI entry point
```

**Why this structure?** Benchmarking frameworks benefit from separating configuration (what to measure), execution (how to measure), and metrics (what was measured). The `config/` module defines benchmark scenarios, `runner/` handles model lifecycle and timing, and `metrics/` manages data collection and statistical analysis. This separation allows extending any layer independently (e.g., adding new hardware monitors without touching the runner).

---

## Configuration

### CLI Parameters

| Parameter | Short | Description | Default |
|-----------|-------|-------------|---------|
| `--model-id` | | HuggingFace model identifier | *required* |
| `--batch-size` | `-b` | Batch size(s) for parameter sweep | *required* |
| `--sequence-length` | `-s` | Input prompt length(s) in tokens | *required* |
| `--num-tokens-to-generate` | `-n` | Tokens to generate per sequence (must be > 1) | *required* |
| `--warmup` | `-w` | Warmup iterations before measurement | `3` |
| `--iterations` | `-i` | Measurement iterations | `10` |
| `--level` | | Coverage level (0-4) | `1` |
| `--config-file` | | JSON/JSONL config file path | `None` |
| `--output-dir` | | Result output directory | `./benchmark_results` |
| `--log-level` | | Logging verbosity | `WARNING` |
| `--no-gpu-monitoring` | | Disable GPU metrics collection | `False` |
| `--push-result-to-dataset` | | HuggingFace dataset ID for result upload | `None` |

### Coverage Levels

Coverage levels control how many configuration combinations are tested:

| Level | Description | Configs Generated |
|-------|-------------|-------------------|
| 0 | Minimal | flex_attention + compile only |
| 1 | Standard | Adds flash_attention_2, eager+compile, continuous batching |
| 2 | Extended | Adds sdpa+compile, kernelized variants |
| 3 | Cross-product | All attention implementations x compile on/off |
| 4 | Exhaustive | All combinations including all compile modes |

### Config Files

Load custom configurations from JSON files:

```bash
python scripts/run_benchmark.py \
    --model-id meta-llama/Llama-3.2-1B \
    --config-file config/examples/quick_test.json \
    --batch-size 1 \
    --sequence-length 128 \
    --num-tokens-to-generate 64
```

Config file format:
```json
{
    "warmup_iterations": 5,
    "measurement_iterations": 20,
    "gpu_monitoring": true,
    "batch_size": 1,
    "sequence_length": 256,
    "num_tokens_to_generate": 256,
    "attn_implementation": "sdpa",
    "compile_kwargs": {"mode": "default"},
    "kernelize": false
}
```

---

## Detailed Usage

### Step-by-Step Workflow

**1. Configure Benchmark Parameters**

Define what to measure: input dimensions, iteration counts, and which optimization techniques to test. Use `--level` for preset combinations or `--config-file` for custom scenarios.

**2. Generate Configuration Matrix**

The framework expands parameters into individual test configurations. Multiple `--batch-size` or `--sequence-length` values create a Cartesian product. Invalid combinations (e.g., flash_attention_2 + compile + generate) are automatically filtered.

**3. Model and Tokenizer Loading**

For each configuration, the model is loaded fresh with the specified attention backend and compile settings. A fixed default prompt is tokenized to ensure consistent input across runs.

**4. Warmup Phase**

Warmup iterations stabilize GPU state, fill caches, and trigger lazy compilation. Results are discarded. GPU memory is cleared between configurations.

**5. Measurement Phase**

Each measurement iteration records:
- **End-to-end latency**: Wall-clock time for the full generation call
- **Per-token timestamps**: Via a streaming callback for TTFT and ITL
- **GPU metrics**: Utilization and memory sampled by a background process (50ms interval)

**6. Statistical Aggregation**

For each metric, the framework computes: mean, standard deviation, min, median, max, and 95th percentile across all measurement iterations.

**7. Results Serialization**

Results are saved as JSON organized by model name and timestamp. Optionally upload to a HuggingFace Hub dataset for historical tracking.

### Metrics Collected

| Metric | Description |
|--------|-------------|
| E2E Latency | Total wall-clock time for generation |
| Time to First Token (TTFT) | Latency until the first token is generated |
| Inter-Token Latency (ITL) | Average time between consecutive tokens |
| Throughput | Tokens per second (batch_size x num_tokens / e2e_latency) |
| GPU Utilization | Percentage GPU compute utilization (sampled) |
| GPU Memory Used | GPU memory in GB (sampled) |

### Parameter Sweeps

Pass multiple values to sweep across configurations:

```bash
python scripts/run_benchmark.py \
    --model-id meta-llama/Llama-3.2-1B \
    --batch-size 1 4 8 \
    --sequence-length 128 512 \
    --num-tokens-to-generate 64 128 256 \
    --level 1
```

This creates `3 x 2 x 3 = 18` parameter combinations, each crossed with the level-1 configuration set.

### Uploading Results to HuggingFace Hub

```bash
export PUSH_TO_HUB_TOKEN="hf_your_token_here"
python scripts/run_benchmark.py \
    --model-id meta-llama/Llama-3.2-1B \
    --batch-size 1 \
    --sequence-length 128 \
    --num-tokens-to-generate 128 \
    --push-result-to-dataset username/benchmark-results
```

Results are uploaded as JSONL in both summarized and full formats, tagged with timestamps for tracking across runs.

---

## Output Format

Results are saved as JSON with the following structure:

```json
{
    "<config_hash>": {
        "metadata": {
            "model_id": "meta-llama/Llama-3.2-1B",
            "timestamp": "2025-01-15T14:30:22+00:00",
            "branch_name": "main",
            "commit_id": "abc123...",
            "hardware_info": {
                "gpu_name": "NVIDIA A100-SXM4-80GB",
                "gpu_memory_total_gb": 79.15,
                "torch_version": "2.5.0"
            },
            "success": true
        },
        "measurements": {
            "e2e_latency": [1.52, 1.48, 1.51, ...],
            "time_to_first_token": [0.12, 0.11, 0.12, ...],
            "inter_token_latency": [0.011, 0.010, 0.011, ...]
        },
        "config": {
            "name": "w3_i10-monitored-b1_s128_n128-eager-uncompiled-unkernelized-generate",
            "batch_size": 1,
            "sequence_length": 128,
            "attn_implementation": "eager"
        }
    }
}
```

---

## References

- [HuggingFace Transformers](https://github.com/huggingface/transformers) — Source framework
- [Transformers Benchmarks Documentation](https://huggingface.co/docs/transformers/benchmarks)
- [torch.compile Documentation](https://pytorch.org/docs/stable/torch.compiler.html)
- [Flash Attention 2](https://github.com/Dao-AILab/flash-attention)

---

## License

Apache License 2.0
