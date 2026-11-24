"""Test cases for the Rubin wiki example ``kernels/g5_restricted_wait.py``."""

import numpy as np
from kernels.g5_restricted_wait import (
    GRID,
    ROUNDS,
    TILE,
    TILES,
    WS,
    _epilogue_kernel,
    _handoff_kernel,
)

from tests.numsim.rubin_wiki.case import RubinCase


def _epilogue_inputs():
    rng = np.random.default_rng(5)
    return {
        "x": rng.standard_normal(GRID * TILES * TILE).astype(np.float32),
        "y": np.zeros(GRID * TILES * TILE, np.float32),
    }


def _epilogue_ref(inputs):
    x = inputs["x"]
    return {"y": (x * np.float32(2) + np.float32(1)).astype(np.float32)}


def _handoff_inputs():
    rng = np.random.default_rng(55)
    return {
        "parts": rng.integers(-8, 8, (ROUNDS, WS)).astype(np.float32),
        "ws": np.zeros(WS, np.float32),
        "full_flag": np.zeros(1, np.int32),
        "free_flag": np.zeros(1, np.int32),
        "out": np.zeros(WS, np.float32),
    }


def _handoff_ref(inputs):
    return {"out": (inputs["parts"] * 3).sum(0).astype(np.float32)}


CASES = [
    RubinCase(
        name="g5_epilogue_restricted_wait",
        group="G5",
        features=(
            "cp.async.bulk.wait_group.sync_restrict::proxy::async (store->reload WAR)",
            "double-buffered bulk load/store epilogue",
        ),
        kernel=_epilogue_kernel,
        inputs=_epilogue_inputs,
        outputs=("y",),
        reference=_epilogue_ref,
    ),
    RubinCase(
        name="g5_splitk_alias_read_release",
        group="G5",
        features=("fence.alias.sync_restrict::read.release.sys (consumer releases its reads)",),
        kernel=_handoff_kernel,
        inputs=_handoff_inputs,
        outputs=("out",),
        reference=_handoff_ref,
        # Racecheck models the read-only release as a full release plus an analysis gap.
        verdicts={"racecheck": "incomplete"},
    ),
]
