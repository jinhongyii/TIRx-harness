"""Test cases for the Rubin wiki example ``kernels/g1_tmem576.py``."""

import numpy as np
from kernels.g1_tmem576 import BK, BM, NCHUNK, K, M, N, _kernel

from tests.numsim.microtests.harness import PairedTensorMap
from tests.numsim.rubin_wiki.case import RubinCase


def _bf16_bits(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _inputs():
    rng = np.random.default_rng(576)
    a = rng.integers(-2, 3, size=(M, K)).astype(np.float32)
    b = rng.integers(-2, 3, size=(N, K)).astype(np.float32)
    c = np.full((M, N), -7, np.float32)

    def tmap(array, rows, cols, box, swizzle):
        return PairedTensorMap(
            array=array,
            global_shape=(cols, rows),
            global_strides=(cols * array.itemsize,),
            box_shape=box,
            element_strides=(1, 1),
            swizzle=swizzle,
        )

    return {
        "a_map": tmap(_bf16_bits(a), M, K, (BK, BM), "128B"),
        "b_map": tmap(_bf16_bits(b), N, K, (BK, NCHUNK), "128B"),
        "c_map": tmap(c, M, N, (64, BM), None),
    }


def _reference(inputs):
    def f32(bits):
        return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)

    a = f32(inputs["a_map"].array)
    b = f32(inputs["b_map"].array)
    return {"c_map": (a @ b.T).astype(np.float32)}


_FEATURES = (
    "tcgen05.alloc.exclusive 576 cols",
    "TMEM columns 512..575",
    "tcgen05.mma f16 SS",
    "dynamic smem >227KB (auto mode via cluster=1)",
    "TMA ring + TMA store epilogue",
)


CASES = [
    RubinCase(
        name="g1_tmem576_wide_n_gemm",
        group="G1",
        features=_FEATURES,
        kernel=_kernel,
        inputs=_inputs,
        outputs=("c_map",),
        reference=_reference,
    ),
    RubinCase(
        name="g1_tmem576_wide_n_gemm_a_above_256k",
        group="G1",
        features=(*_FEATURES, "SM107 15-bit smem descriptor start (A operand > 256 KB)"),
        kernel=lambda: _kernel(a_high=True),
        inputs=_inputs,
        outputs=("c_map",),
        reference=_reference,
        notes="Same kernel; A ring placed above 256 KB.",
    ),
]
