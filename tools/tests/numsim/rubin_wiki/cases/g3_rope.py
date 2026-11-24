"""Test cases for the Rubin wiki example ``kernels/g3_rope.py``."""

import numpy as np
from kernels.g3_rope import BASE, HEAD_DIM, PAIRS, TOKENS, _kernel

from tests.numsim.rubin_wiki.case import RubinCase


def _bf16_bits(v: np.ndarray) -> np.ndarray:
    """float64 -> bf16 bits, round to nearest even."""
    import ml_dtypes

    return v.astype(ml_dtypes.bfloat16).view(np.uint16)


def _freq_turns():
    i = np.arange(PAIRS, dtype=np.float64)
    return (BASE ** (-2.0 * i / HEAD_DIM) / (2 * np.pi)).astype(np.float32)


def _inputs():
    rng = np.random.default_rng(37)
    xv = np.clip(rng.standard_normal((TOKENS, HEAD_DIM)), -4, 4)
    bits = _bf16_bits(xv).reshape(TOKENS, PAIRS, 2).astype(np.uint32)
    return {
        "x": (bits[..., 0] | (bits[..., 1] << 16)).astype(np.uint32),
        "positions": rng.integers(0, 8192, TOKENS).astype(np.int32),
        "freq_turns": _freq_turns(),
        "y": np.zeros((TOKENS, PAIRS), np.uint32),
        "y_f32": np.zeros((TOKENS, HEAD_DIM), np.float32),
    }


def _reference(inputs):
    w = inputs["x"].astype(np.uint32)
    x0 = (w << 16).view(np.float32).astype(np.float64)
    x1 = (w & 0xFFFF0000).view(np.float32).astype(np.float64)
    # The kernel's angle semantics: an f32 product, then an exact reduction.
    ang = inputs["positions"].astype(np.float32)[:, None] * inputs["freq_turns"][None, :]
    frac = (ang - np.rint(ang)).astype(np.float64)
    s, c = np.sin(2 * np.pi * frac), np.cos(2 * np.pi * frac)
    r0, r1 = x0 * c - x1 * s, x1 * c + x0 * s
    y32 = np.stack([r0, r1], axis=-1).reshape(TOKENS, HEAD_DIM)
    b0, b1 = _bf16_bits(r0).astype(np.uint32), _bf16_bits(r1).astype(np.uint32)
    return {"y_f32": y32.astype(np.float32), "y": (b0 | (b1 << 16)).astype(np.uint32)}


CASES = [
    RubinCase(
        name="g3_rope_trig_2pi",
        group="G3",
        features=(
            "sin.approx.2pi.ftz.f32",
            "cos.approx.2pi.ftz.f32",
            "fma.rn.f32x2.bf16x2.f32x2.f32x2 (mixed precision)",
            "mul.rn.f32x2",
            "cvt.rni.f32.f32",
            "cvt.rn.bf16x2.f32",
        ),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("y", "y_f32"),
        reference=_reference,
        # sin/cos.approx.2pi: |err| <= 2^-20 on [-1, 1] turns (PTX 9.5 sin/cos).
        # |x0|,|x1| <= 4, so |y_err| <= (4 + 4) * 2^-20 = 7.6e-6 from trig, plus
        # <= 3 f32 roundings of |terms| <= 8 (3 * 8 * 2^-24 = 1.4e-6): atol 1e-5.
        # The bf16 output "y" is checked against the reference only through
        # y_f32; it is compared bit-exact NumSim vs GPU (a 1-ulp bf16 flip vs the
        # exact reference is legitimate when rot lands within 1e-5 of a bf16
        # rounding midpoint). NumSim's approximate trig is within the PTX bound
        # but not bit-identical to the GPU, so y is not compared NumSim vs GPU.
        tolerance={"y_f32": (1e-5, 0)},
        skip_reference=("y",),
        arch="sm_107a",
    ),
]
