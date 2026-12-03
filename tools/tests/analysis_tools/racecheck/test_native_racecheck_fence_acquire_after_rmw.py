"""A ``fence.acquire`` after a returning release RMW completes an acquire pattern.

PTX 8.8/8.9: a strong read that observes a release, followed in program order by
an acquire/acq_rel fence of sufficient scope, synchronizes with that release. An
``atom.release`` reads relaxed, so it is such a read. Racecheck must accept the
pattern, and must still report it when the fence is too narrow or precedes the
observing atomic.
"""

from __future__ import annotations

import numpy as np
import pytest

from tirx_harness.numsim.checkers import _run_racecheck as racecheck
from tvm_tirx.script import tirx as T


@T.function
def fence_after_release_rmw(
    data: T.Tensor((3,), "int32"),
    count: T.Tensor((1,), "int32"),
    output: T.Tensor((1,), "int32"),
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=3, block=32))
    if T.cuda.thread_idx("x") == 0:
        data[T.cuda.block_idx("x")] = 7
        old = T.local_scalar("int32")
        T.ptx.atom.release.gpu.global_.add.s32(old, count.ptr_to([0]), T.int32(1))
        if old == 2:
            T.ptx.fence.acquire.gpu()
            output[0] = data[0] + data[1] + data[2]


@T.function
def narrow_fence_after_release_rmw(
    data: T.Tensor((3,), "int32"),
    count: T.Tensor((1,), "int32"),
    output: T.Tensor((1,), "int32"),
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=3, block=32))
    if T.cuda.thread_idx("x") == 0:
        data[T.cuda.block_idx("x")] = 7
        old = T.local_scalar("int32")
        T.ptx.atom.release.gpu.global_.add.s32(old, count.ptr_to([0]), T.int32(1))
        if old == 2:
            T.ptx.fence.acquire.cta()
            output[0] = data[0] + data[1] + data[2]


@T.function
def fence_before_release_rmw(
    data: T.Tensor((3,), "int32"),
    count: T.Tensor((1,), "int32"),
    output: T.Tensor((1,), "int32"),
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=3, block=32))
    if T.cuda.thread_idx("x") == 0:
        data[T.cuda.block_idx("x")] = 7
        T.ptx.fence.acquire.gpu()
        old = T.local_scalar("int32")
        T.ptx.atom.release.gpu.global_.add.s32(old, count.ptr_to([0]), T.int32(1))
        if old == 2:
            output[0] = data[0] + data[1] + data[2]


@pytest.fixture(scope="module")
def native_cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("native-racecheck-fence-acquire-rmw")


def _run(kernel, cache_dir):
    return racecheck(
        kernel,
        inputs={
            "data": np.zeros(3, dtype=np.int32),
            "count": np.zeros(1, dtype=np.int32),
            "output": np.zeros(1, dtype=np.int32),
        },
        cache_dir=cache_dir,
        max_workers=1,
    )


def test_acquire_fence_after_release_rmw_is_clean(native_cache_dir):
    report = _run(fence_after_release_rmw, native_cache_dir)
    assert report.verdict == "clean"


@pytest.mark.parametrize("kernel", [narrow_fence_after_release_rmw, fence_before_release_rmw])
def test_insufficient_fence_still_races(kernel, native_cache_dir):
    report = _run(kernel, native_cache_dir)
    assert report.verdict == "error"
