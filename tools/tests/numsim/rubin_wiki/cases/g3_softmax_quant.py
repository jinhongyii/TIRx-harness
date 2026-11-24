"""Test cases for the Rubin wiki example ``kernels/g3_softmax_quant.py``."""

import numpy as np
from kernels.g3_softmax_quant import (
    COLS,
    FP4_COLS,
    FP4_ROWS,
    ROWS,
    SOFTMAX_SCALE,
    _fp4_kernel,
    _softmax_kernel,
)

from tests.numsim.rubin_wiki.case import RubinCase


def _softmax_inputs():
    rng = np.random.default_rng(31)
    s = (rng.standard_normal((ROWS, COLS)) * 6.0).astype(np.float32)
    return {
        "s": s,
        "p": np.zeros((ROWS, COLS), np.float32),
        "q": np.zeros((ROWS, COLS), np.uint8),
        "q_scale": np.zeros((ROWS, COLS // 32), np.uint8),
    }


_E4M3_VALUES = None


def _e4m3_table():
    """All finite non-negative E4M3 (fn) values indexed by code 0..0x7e."""
    global _E4M3_VALUES
    if _E4M3_VALUES is None:
        vals = []
        for code in range(0x7F):
            e, m = code >> 3, code & 7
            vals.append(m / 8 * 2.0**-6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
        _E4M3_VALUES = np.array(vals)
    return _E4M3_VALUES


def _e4m3_rn_satfinite_nonneg(v: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even into E4M3 for v >= 0, saturating to 448 (0x7e)."""
    table = _e4m3_table()
    v = np.minimum(v, 448.0)
    idx = np.clip(np.searchsorted(table, v), 1, len(table) - 1)
    lo, hi = table[idx - 1], table[idx]
    pick_hi = (v - lo > hi - v) | ((v - lo == hi - v) & (idx % 2 == 0))
    return np.where(pick_hi, idx, idx - 1).astype(np.uint8)


def _softmax_reference(inputs):
    s = inputs["s"].astype(np.float64)
    logits = s * SOFTMAX_SCALE
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    p = e / e.sum(axis=1, keepdims=True)
    blocks = p.reshape(ROWS, COLS // 32, 32)
    amax = blocks.max(axis=2)
    exp = np.floor(np.log2(amax)).astype(np.int64)
    scale_code = (exp - 8 + 127).astype(np.uint8)
    codes = _e4m3_rn_satfinite_nonneg(blocks / np.exp2(exp - 8)[..., None]).reshape(ROWS, COLS)
    return {
        "p": p.astype(np.float32),
        "q": codes,
        "q_scale": scale_code,
    }


def _fp4_inputs():
    rng = np.random.default_rng(33)
    a = (rng.standard_normal((FP4_ROWS, FP4_COLS)) * 2.0).astype(np.float32)
    # Tiny negatives that truncate to zero exercise .pzo (-0 -> +0).
    a[:, 5::16] = -1e-4
    return {
        "a": a,
        "q": np.zeros((FP4_ROWS, FP4_COLS // 4), np.uint16),
        "q_scale": np.zeros((FP4_ROWS, FP4_COLS // 16), np.uint8),
    }


def _ue5m3_values():
    vals = []
    for code in range(0xFF):  # 0xff is NaN
        e, m = code >> 3, code & 7
        vals.append(m / 8 * 2.0**-14 if e == 0 else (1 + m / 8) * 2.0 ** (e - 15))
    return np.array(vals)


_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _fp4_reference(inputs):
    a = inputs["a"]
    blocks = a.reshape(FP4_ROWS, FP4_COLS // 16, 16)
    amax = np.abs(blocks).max(axis=2).astype(np.float32)
    target = (amax / np.float32(6)).astype(np.float32)  # IEEE f32 division, like the kernel
    table = _ue5m3_values()
    code = np.searchsorted(table, target.astype(np.float64), side="left")  # smallest >= target (rp)
    scale = table[code].astype(np.float32)
    v = (blocks / scale[..., None]).astype(np.float32).astype(np.float64)
    mag = np.minimum(np.abs(v), 6.0)
    idx = np.searchsorted(_E2M1, mag, side="right") - 1  # round toward zero
    sign = (v < 0) & (idx > 0)  # .pzo: a zero result is always +0
    nib = (idx | (sign.astype(np.int64) << 3)).reshape(FP4_ROWS, FP4_COLS).astype(np.uint16)
    packed = nib[:, 0::4] | (nib[:, 1::4] << 4) | (nib[:, 2::4] << 8) | (nib[:, 3::4] << 12)
    return {"q": packed.astype(np.uint16), "q_scale": code.astype(np.uint8)}


CASES = [
    RubinCase(
        name="g3_softmax_mxfp8",
        group="G3",
        features=(
            "fma.rn.ftz.f32x2",
            "add.rn.ftz.f32x2",
            "mul.rn.ftz.f32x2",
            "ex2.approx.ftz.f32",
            "shfl.sync.bfly reductions",
            "cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.f32",
        ),
        kernel=_softmax_kernel,
        inputs=_softmax_inputs,
        outputs=("p", "q", "q_scale"),
        reference=_softmax_reference,
        # ex2.approx.ftz.f32 has <= 2 ulp relative error (PTX 9.7.4.x); after the
        # sum/normalize P is within ~1e-6 relative of the exact softmax.  The
        # E4M3 codes are compared numerically: all P >= 0, so codes are monotone
        # in value and an approximate exp can move a value across a rounding
        # midpoint by at most one code.  Scales are compared bit-exact.
        tolerance={"p": (1e-9, 2e-6), "q": (1, 0)},
        arch="sm_107a",
        notes="q_scale is compared bit exact NumSim vs GPU; p and q through the reference.",
    ),
    RubinCase(
        name="g3_quant_fp4_ue5m3",
        group="G3",
        features=(
            "cvt.rp.satfinite.ue5m3x2.f32",
            "cvt.rn.bf16x2.ue5m3x2",
            "cvt.rz.satfinite.pzo.e2m1x2.f32",
            "shfl.sync.bfly reductions",
        ),
        kernel=_fp4_kernel,
        inputs=_fp4_inputs,
        outputs=("q", "q_scale"),
        reference=_fp4_reference,
        arch="sm_107a",
    ),
]
