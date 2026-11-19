"""G6 topology-aware placement: locality domains.

Pattern: read-only operands (weights, KV pages) are replicated once per
locality domain (host side: ``cudaMemLocationTypeDeviceLocalityDomain``
allocations, one per domain).  Each CTA reads ``%locality_domain_id`` and
streams from its own domain's replica, so HBM/L2 traffic stays on the local
die.  The result must not depend on which domain a CTA landed in.
"""

import numpy as np

from kernels.case import RubinCase, from_source

GRID, CLUSTER, BLOCK, N, W = 8, 2, 128, 8 * 128 * 4, 256


def _kernel():
    return from_source(f"""
@T.function
def replica_scale(x: T.Tensor(({N},), "float32"),
                  w_replicas: T.Tensor((2, {W}), "float32"),
                  y: T.Tensor(({N},), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={GRID}, block={BLOCK}, cluster={CLUSTER}))
    cta = T.cuda.block_idx("x")
    tid = T.cuda.thread_idx("x")
    domain = T.cuda.mov_sreg(32, "locality_domain_id")
    for it in T.serial({N // (GRID * BLOCK)}):
        i = (it * {GRID} + cta) * {BLOCK} + tid
        y[i] = x[i] * w_replicas[domain, i % {W}]
""")


def _inputs():
    rng = np.random.default_rng(6)
    w = rng.standard_normal(W).astype(np.float32)
    return {
        "x": rng.standard_normal(N).astype(np.float32),
        "w_replicas": np.stack([w, w]),
        "y": np.zeros(N, np.float32),
    }


def _reference(inputs):
    return {"y": inputs["x"] * np.tile(inputs["w_replicas"][0], N // W)}


CASES = [
    RubinCase(
        name="g6_locality_replica_read",
        group="G6",
        features=("%locality_domain_id",),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("y",),
        reference=_reference,
    )
]
