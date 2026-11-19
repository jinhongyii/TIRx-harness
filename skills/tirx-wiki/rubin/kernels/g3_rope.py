"""G3 non-MMA compute: rotary position embedding (RoPE) on bf16 Q/K.

Pattern (the RoPE prologue fused into attention / the QKV-projection
epilogue): every thread owns one interleaved (GPT-J style) pair
``(x[2i], x[2i+1])`` of one token, held as a packed ``bf16x2`` word.

* The angle is kept in *turns* (``pos * inv_freq / 2pi``, a host-side table),
  reduced to ``[-0.5, 0.5]`` with ``cvt.rni`` and fed straight to the PTX 9.5
  ``sin.approx.2pi.ftz.f32`` / ``cos.approx.2pi.ftz.f32``.  The turns form
  removes the ``* 2pi`` multiply and its rounding, and the range reduction is
  exact (``a - rint(a)``), so accuracy no longer degrades with position.
* The rotation ``(x0 c - x1 s, x1 c + x0 s)`` is one packed ``mul.rn.f32x2``
  for the cross term plus one SM107 mixed-precision
  ``fma.rn.f32x2.bf16x2.f32x2.f32x2`` that up-converts the bf16x2 input in the
  FMA itself (no separate unpack of the direct term).
* The result is rounded back with ``cvt.rn.bf16x2.f32``.  The f32 pair is also
  written out (``y_f32``) so the approximate trig can be checked against a
  float64 reference with a stated bound.

The angle multiply/subtract use explicit ``mul.rn``/``sub.rn`` so NVCC cannot
contract them into an FMA (which would change the angle bits vs NumSim/ref).
"""

import numpy as np

from kernels.case import RubinCase, from_source

TOKENS, HEAD_DIM = 32, 128
PAIRS = HEAD_DIM // 2
GRID, BLOCK = 2, 128
TOKENS_PER_ITER = BLOCK // PAIRS  # 2
ITERS = TOKENS // (GRID * TOKENS_PER_ITER)
BASE = 10000.0


def _kernel():
    return from_source(f"""
@T.function
def rope_bf16(x: T.Tensor(({TOKENS}, {PAIRS}), "uint32"),
              positions: T.Tensor(({TOKENS},), "int32"),
              freq_turns: T.Tensor(({PAIRS},), "float32"),
              y: T.Tensor(({TOKENS}, {PAIRS}), "uint32"),
              y_f32: T.Tensor(({TOKENS}, {HEAD_DIM}), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={GRID}, block={BLOCK}))
    cta = T.cuda.block_idx("x")
    tid = T.cuda.thread_idx("x")
    i = tid % {PAIRS}
    ang = T.alloc_local((1,), "float32")
    whole = T.alloc_local((1,), "float32")
    frac = T.alloc_local((1,), "float32")
    sn = T.alloc_local((1,), "float32")
    cs = T.alloc_local((1,), "float32")
    cross = T.alloc_local((2,), "float32")
    cross_u64 = cross.view("uint64")
    rot = T.alloc_local((2,), "float32")
    rot_u64 = rot.view("uint64")
    packed = T.alloc_local((1,), "uint32")
    freq: T.let = freq_turns[i]
    for it in T.serial({ITERS}):
        t = (it * {GRID} + cta) * {TOKENS_PER_ITER} + tid // {PAIRS}
        w: T.let = x[t, i]
        # angle in turns, reduced exactly to [-0.5, 0.5]
        T.ptx["mul.rn.f32"](ang[0], T.cast(positions[t], "float32"), freq)
        T.ptx["cvt.rni.f32.f32"](whole[0], ang[0])
        T.ptx["sub.rn.f32"](frac[0], ang[0], whole[0])
        T.ptx["sin.approx.2pi.ftz.f32"](sn[0], frac[0])
        T.ptx["cos.approx.2pi.ftz.f32"](cs[0], frac[0])
        x0: T.let = T.reinterpret(T.shift_left(w, T.uint32(16)), ty="float32")
        x1: T.let = T.reinterpret(w & T.uint32(0xFFFF0000), ty="float32")
        # cross = (-x1 s, x0 s)
        T.ptx.mul.rn.f32x2(cross_u64[0], T.cuda.make_float2(x1, x0),
                           T.cuda.make_float2(T.float32(0) - sn[0], sn[0]))
        # rot = bf16x2(x) * (c, c) + cross, up-converting inside the FMA
        T.ptx["fma.rn.f32x2.bf16x2.f32x2.f32x2"](rot_u64[0], w, T.cuda.make_float2(cs[0], cs[0]),
                                                 cross_u64[0])
        y_f32[t, 2 * i] = rot[0]
        y_f32[t, 2 * i + 1] = rot[1]
        T.ptx.cvt.rn.bf16x2.f32(packed[0], rot[1], rot[0])
        y[t, i] = packed[0]
""")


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
        # rounding midpoint).
        tolerance={"y_f32": (1e-5, 0)},
        known_gaps={
            "y_vs_ref": "bf16 bits may differ by 1 ulp from the exact reference (approx trig near a"
            " rounding midpoint); bit-exactness is required only NumSim vs GPU"
        },
        arch="sm_107a",
    ),
]
