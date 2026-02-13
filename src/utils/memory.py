"""
Memory management utilities for GPU benchmarking.

Provides functions to flush GPU memory, clear caches, and reset
torch.compile state between benchmark runs.
"""

import gc
import logging

import torch

logger = logging.getLogger(__name__)


def flush_memory(flush_compile: bool = True) -> None:
    """Flush GPU memory and run garbage collection.

    Clears CUDA/XPU device caches and optionally resets all torch.compile
    related state (dynamo, inductor caches) to ensure clean measurement
    between benchmark configurations.

    Args:
        flush_compile: If True, also clear torch.compile caches including
            dynamo, inductor FX graph cache, and PyCodeCache.
    """
    gc.collect()

    if flush_compile:
        torch._dynamo.reset()
        torch._dynamo.reset_code_caches()
        if hasattr(torch._inductor, "codecache"):
            if hasattr(torch._inductor.codecache, "FxGraphCache"):
                torch._inductor.codecache.FxGraphCache.clear()
            if hasattr(torch._inductor.codecache, "PyCodeCache"):
                torch._inductor.codecache.PyCodeCache.cache_clear()
            if hasattr(torch._inductor.codecache, "TritonFuture"):
                if hasattr(torch._inductor.codecache.TritonFuture, "_compile_cache"):
                    torch._inductor.codecache.TritonFuture._compile_cache.clear()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    else:
        try:
            if torch.xpu.is_available():
                torch.xpu.empty_cache()
                torch.xpu.synchronize()
        except AttributeError:
            pass

    gc.collect()
