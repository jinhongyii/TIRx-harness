"""Test cases for the Rubin wiki example ``kernels/g4_tensormap_alloc_class.py``."""

import numpy as np
from kernels.g4_tensormap_alloc_class import BR, GROUP_ROWS, POOL, ROW_OFF, TOTAL, G, K, _kernel

from tests.numsim.rubin_wiki.case import RubinCase


def _inputs():
    from tests.numsim.microtests.harness import PairedTensorMap

    rng = np.random.default_rng(44)
    pool = np.full(POOL, 1000.0, np.float32)  # poison: a missing zero-fill shows up
    pool[: TOTAL * K] = rng.standard_normal(TOTAL * K).astype(np.float32)
    dummy = np.full((BR, K), -1.0, np.float32)
    return {
        # Host-encoded descriptor of a small dummy tensor (alloc class small);
        # every CTA re-points a copy of it at its expert's rows.
        "host_map": PairedTensorMap(
            array=dummy,
            global_shape=(K, BR),
            global_strides=(K * 4,),
            box_shape=(K, BR),
            element_strides=(1, 1),
        ),
        "desc_slots": np.zeros((G, 128), np.uint8),
        "pool": pool,
        "y": np.zeros((G, BR, K), np.float32),
        "large": np.full(G, 0xDEADBEEF, np.uint32),
    }


def _reference(large: int):
    def ref(inputs):
        pool = inputs["pool"]
        y = np.zeros((G, BR, K), np.float32)
        for g, (rows, off) in enumerate(zip(GROUP_ROWS, ROW_OFF)):
            n = min(rows, BR)
            y[g, :n] = pool[off * K : (off + n) * K].reshape(n, K)
        return {"y": y, "large": np.full(G, large, np.uint32)}

    return ref


CASES = [
    RubinCase(
        name="g4_tensormap_rewrite_alloc_large",
        group="G4",
        features=(
            "tensormap.replace.tile.global_address.alloc_large",
            "tensormap.replace.tile.global_dim",
            "tensormap.cp_fenceproxy + fence.proxy.tensormap::generic.acquire",
            "tensormap.query.alloc_class_large",
        ),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("y", "large"),
        reference=_reference(1),
        notes="",
    ),
]
