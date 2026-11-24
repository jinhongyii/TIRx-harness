"""Test cases for the Rubin wiki example ``kernels/g1_oversized_smem.py``."""

import numpy as np
from kernels.g1_oversized_smem import ROWS, ROWS_PER_CTA, TILE_K, K, _ring_kernel

from tests.numsim.microtests.harness import PairedTensorMap
from tests.numsim.rubin_wiki.case import RubinCase


def _inputs():
    rng = np.random.default_rng(107)
    x = rng.integers(-4, 5, size=(ROWS, K)).astype(np.float32)
    return {
        "x_map": PairedTensorMap(
            array=x,
            global_shape=(K, ROWS),
            global_strides=(K * 4,),
            box_shape=(TILE_K, ROWS_PER_CTA),
            element_strides=(1, 1),
        ),
        "w": rng.integers(-4, 5, size=K).astype(np.float32),
        "y": np.full(ROWS, -1, np.float32),
    }


def _reference(inputs):
    x = inputs["x_map"].array.astype(np.float64)
    return {"y": (x @ inputs["w"].astype(np.float64)).astype(np.float32)}


_FEATURES = (
    "dynamic smem >227KB",
    "LaunchConfig.shared_memory_mode",
    "TMA ring",
    "mbarrier full/empty",
)


CASES = [
    RubinCase(
        name=f"g1_smem_ring_321k_{mode}",
        group="G1",
        features=_FEATURES,
        kernel=lambda mode=mode: _ring_kernel(mode),
        inputs=_inputs,
        outputs=("y",),
        reference=_reference,
    )
    for mode in ("allow_oversized", "prefer_oversized")
]
