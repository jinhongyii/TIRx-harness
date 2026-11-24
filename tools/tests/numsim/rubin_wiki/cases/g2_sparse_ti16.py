"""Test cases for the Rubin wiki example ``kernels/g2_sparse_ti16.py``."""

import numpy as np
from kernels.g2_sparse_ti16 import KSTEPS, K, M, N, _kernel

from tests.numsim.rubin_wiki.case import RubinCase

_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _s1z4m11(values):
    values = np.asarray(values, np.int64)
    return (np.abs(values) | ((values < 0).astype(np.int64) << 15)).astype(np.uint16)


def _data():
    rng = np.random.default_rng(10716)
    a_kept = rng.integers(-2047, 2048, (M, K // 2))  # two kept values per group of four
    pairs = rng.integers(0, len(_PAIRS), (M, K // 4))
    b = rng.integers(-2047, 2048, (N, K))
    return a_kept, pairs, b


def _metadata(pairs):
    """2-bit positions -> TMEM metadata image (lane, column) for M=128 ti16/f16
    (PTX 9.7.18.10.9.4.2 layout: rows r and r+8 share a word's 16-bit halves,
    the second half of each K=32 step goes to lanes +8)."""
    image = np.zeros((128, 2 * KSTEPS), np.uint32)
    for row in range(M):
        for group in range(K // 4):
            ks, chunk = divmod(group, 8)
            first, second = _PAIRS[pairs[row, group]]
            lane = row // 32 * 32 + row % 8 + row % 32 // 16 * 16 + chunk // 4 * 8
            shift = row % 16 // 8 * 16 + chunk % 4 * 4
            image[lane, 2 * ks + 1] |= np.uint32((first | (second << 2)) << shift)
    return image


def _inputs():
    from tests.numsim.microtests.harness import PairedTensorMap

    a_kept, pairs, b = _data()
    return {
        "a_map": PairedTensorMap(
            _s1z4m11(a_kept),
            global_shape=(K // 2, M),
            global_strides=(K,),
            box_shape=(16, M),
            element_strides=(1, 1),
            swizzle="32B",
        ),
        "b_map": PairedTensorMap(
            _s1z4m11(b),
            global_shape=(K, N),
            global_strides=(2 * K,),
            box_shape=(32, N),
            element_strides=(1, 1),
            swizzle="64B",
        ),
        "meta": _metadata(pairs),
        "d": np.zeros((M, N), np.int32),
    }


def _reference(_inputs_unused):
    a_kept, pairs, b = _data()
    a = np.zeros((M, K), np.int64)
    for row in range(M):
        for group in range(K // 4):
            first, second = _PAIRS[pairs[row, group]]
            a[row, 4 * group + first] = a_kept[row, 2 * group]
            a[row, 4 * group + second] = a_kept[row, 2 * group + 1]
    exact = a @ b.T
    assert np.abs(exact).max() < 2**31
    return {"d": exact.astype(np.int32)}


CASES = [
    RubinCase(
        name="g2_sparse_ti16_gemm",
        group="G2",
        features=(
            "tcgen05.mma.sp.kind::ti16 (S1Z4M11, S32 accum)",
            "2:4 metadata in TMEM via tcgen05.st",
            "TMA 32B/64B swizzle",
        ),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("d",),
        reference=_reference,
    ),
]
