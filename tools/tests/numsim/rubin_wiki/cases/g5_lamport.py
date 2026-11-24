"""Test cases for the Rubin wiki example ``kernels/g5_lamport.py``."""

import numpy as np
from kernels.g5_lamport import N, W, _kernel

from tests.numsim.rubin_wiki.case import RubinCase


def _inputs():
    rng = np.random.default_rng(15)
    x = rng.standard_normal(N).astype(np.float32)
    x[::5] = 0.0  # 0 * -1.5 = -0.0 = the sentinel: the producer must canonicalise it
    return {
        "x": x,
        "buf": np.full(N, -0.0, np.float32),
        "out": np.zeros(N, np.float32),
    }


def _reference(inputs):
    y = (inputs["x"] * np.float32(W) + np.float32(0)).astype(np.float32)
    return {"out": y}


CASES = [
    RubinCase(
        name="g5_lamport_validity_report",
        group="G5",
        features=(
            "cp.async.bulk ... .mbarrier::report::validity::per_16bytes::80000000",
            "mbarrier.init.layout::v1",
            "mbarrier.test_wait.parity.phase_type::primary (report predicate)",
            "st.global.b128 producer, -0.0 canonicalised with + 0.0",
        ),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("out",),
        reference=_reference,
        # The protocol orders by data values, which Racecheck does not model.
        verdicts={"racecheck": "error"},
    )
]
