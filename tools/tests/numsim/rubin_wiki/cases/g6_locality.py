"""Test cases for the Rubin wiki example ``kernels/g6_locality.py``."""

import numpy as np
from kernels.g6_locality import N, W, _kernel

from tests.numsim.rubin_wiki.case import RubinCase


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
