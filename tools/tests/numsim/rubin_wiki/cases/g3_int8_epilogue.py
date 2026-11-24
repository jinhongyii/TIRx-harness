"""Test cases for the Rubin wiki example ``kernels/g3_int8_epilogue.py``."""

import numpy as np
from kernels.g3_int8_epilogue import HI, LO, ROWS, WORDS, _kernel

from tests.numsim.rubin_wiki.case import RubinCase


def _inputs():
    rng = np.random.default_rng(39)
    x = rng.integers(-128, 128, (ROWS, WORDS * 4)).astype(np.int8)
    r = rng.integers(-128, 128, (ROWS, WORDS * 4)).astype(np.int8)
    # Force int8 saturation in some lanes (127 + 127, -128 + -128).
    x[:, ::37], r[:, ::37] = 127, 127
    x[:, 1::41], r[:, 1::41] = -128, -128
    return {
        "x": x.view(np.uint32).copy(),
        "res": r.view(np.uint32).copy(),
        "y": np.zeros((ROWS, WORDS), np.uint32),
        "headroom": np.zeros((ROWS, WORDS), np.uint32),
        "clamp_count": np.zeros(ROWS, np.int32),
    }


def _reference(inputs):
    x = inputs["x"].view(np.int8).astype(np.int64)
    r = inputs["res"].view(np.int8).astype(np.int64)
    acc = np.clip(x + r, -128, 127)
    yv = np.minimum(np.maximum(np.maximum(acc, LO), 0), HI)
    room = np.clip(HI - yv, 0, 255)
    return {
        "y": yv.astype(np.int8).view(np.uint32),
        "headroom": room.astype(np.uint8).view(np.uint32),
        "clamp_count": (yv == HI).sum(axis=1).astype(np.int32),
    }


CASES = [
    RubinCase(
        name="g3_int8_residual_relu6",
        group="G3",
        features=(
            "add.sat.s8x4",
            "max.relu.s8x4",
            "min.s8x4",
            "set.eq.s8x4",
            "sub.sat.u8x4",
            "popc + shfl.bfly reduction",
        ),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("y", "headroom", "clamp_count"),
        reference=_reference,
        arch="sm_107a",
    ),
]
