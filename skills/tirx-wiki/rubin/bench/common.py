"""Shared timing helpers for the Rubin microbenchmarks.

Each ``b*_*.py`` benchmark compiles A/B kernel variants that differ only in
the feature under test, checks that both produce the expected result, and
times them on the active CUDA device (an SM107 GPU). Run a benchmark file
directly; it prints one JSON line per measurement.

Two timing styles:
- ``time_launches``: CUDA-event time per launch (median over repeats) for
  throughput/bandwidth benchmarks.
- in-kernel ``clock64`` deltas written to an output buffer, for latency of a
  single operation (see the individual benchmarks).
"""

from __future__ import annotations

import json
import statistics
import sys

import tvm_tirx
from tvm_tirx.script import tirx as T


def from_source(source: str):
    return tvm_tirx.script.from_source(source, extra_vars={"T": T})


def compile_kernel(prim_func, arch: str = "sm_107a"):
    target = tvm_tirx.target.Target({"kind": "cuda", "arch": arch})
    return tvm_tirx.compile(tvm_tirx.IRModule({"main": prim_func}), target=target, pipeline="tirx")


def time_launches(fn, *args, warmup: int = 10, iters: int = 50, repeats: int = 5) -> dict:
    """Median and spread of per-launch time in microseconds."""
    import torch

    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn(*args)
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / iters)
    return {
        "us_median": round(statistics.median(samples), 3),
        "us_min": round(min(samples), 3),
        "us_max": round(max(samples), 3),
    }


def device_info() -> dict:
    import torch

    props = torch.cuda.get_device_properties(0)
    return {
        "device": torch.cuda.get_device_name(),
        "cc": list(torch.cuda.get_device_capability()),
        "sms": props.multi_processor_count,
        "l2_bytes": getattr(props, "L2_cache_size", None),
    }


def emit(record: dict) -> None:
    print(json.dumps(record, default=str), flush=True)
    sys.stdout.flush()
