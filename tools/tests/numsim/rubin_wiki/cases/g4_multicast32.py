"""Test cases for the Rubin wiki example ``kernels/g4_multicast32.py``."""

import numpy as np
from kernels.g4_multicast32 import KTOT, M, N, _kernel

from tests.numsim.rubin_wiki.case import RubinCase


def _inputs(nc: int):
    from tests.numsim.microtests.harness import PairedTensorMap

    KB = nc
    rng = np.random.default_rng(40 + nc)
    a = rng.integers(-3, 4, (nc * M, KTOT)).astype(np.float32)
    b = rng.integers(-3, 4, (KTOT, N)).astype(np.float32)
    return {
        "a_map": PairedTensorMap(
            array=a,
            global_shape=(KTOT, nc * M),
            global_strides=(KTOT * 4,),
            box_shape=(KB, M),
            element_strides=(1, 1),
        ),
        "b_map": PairedTensorMap(
            array=b,
            global_shape=(N, KTOT),
            global_strides=(N * 4,),
            box_shape=(N, KB // nc),
            element_strides=(1, 1),
        ),
        "c": np.zeros((nc, M, N), np.float32),
    }


def _reference(nc: int):
    def ref(inputs):
        a = inputs["a_map"].array.reshape(nc, M, KTOT).astype(np.float64)
        b = inputs["b_map"].array.astype(np.float64)
        return {"c": (a @ b).astype(np.float32)}

    return ref


def _case(nc, nonportable=False, **kw):
    return RubinCase(
        name=f"g4_multicast32_gemm_cluster{nc}" + ("_nonportable" if nonportable else ""),
        group="G4",
        features=(
            "cp.async.bulk.tensor .multicast::cluster::32b (+ .L2::cache_hint evict_last)",
            "mbarrier.arrive.release.cluster.shared::cluster.multicast::cluster::32b",
            f"cluster size {nc}"
            + (
                " (LaunchConfig portable_cluster_size_mode=allow_non_portable)"
                if nonportable
                else ""
            ),
        ),
        kernel=lambda: _kernel(nc, nonportable=nonportable),
        inputs=lambda: _inputs(nc),
        outputs=("c",),
        reference=_reference(nc),
        **kw,
    )


CASES = [
    _case(8),
    # Clusters above 8 need the non-portable cluster function attribute, which
    # TIRx 0.1.0 does not set (apache/tvm-tirx#258). VR200 allows at most 28.
    _case(
        16,
        nonportable=True,
        gpu_xfail="TIRx 0.1.0 launch fails with CUDA_ERROR_INVALID_CLUSTER_SIZE (apache/tvm-tirx#258)",
    ),
]
