"""G3 non-MMA compute: attention-softmax epilogue with block-scaled quantization.

Pattern (the "P" side of an FP8/FP4 attention kernel, or a standalone
quantize-after-softmax kernel): a CTA stages a tile of attention logits S in
shared memory, then each warp owns whole rows and

1. reduces the row maximum with a lane-local max + ``shfl.bfly`` butterfly,
2. evaluates ``x * scale_log2e - max * scale_log2e`` two elements at a time with
   packed ``fma.rn.ftz.f32x2`` (the Blackwell/Rubin FA4 trick: one FFMA2 issues
   two FMAs, halving the FMA-pipe pressure of the softmax),
3. exponentiates with ``ex2.approx.ftz.f32``,
4. sums the row with packed ``add.f32x2`` + butterfly, normalizes with packed
   ``mul.f32x2``,
5. quantizes P for the next MMA:

   * ``mxfp8`` case: OCP MX block of 32 elements (8 lanes x 4 elements).  The
     block amax is reduced over the 8 lanes, the shared UE8M0 exponent is
     ``floor(log2(amax)) - 8`` (pure integer bit math), and the data is
     converted with the SM107 ``cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.f32``,
     which divides by the UE8M0 scale inside the conversion (no separate
     multiply / reciprocal per element).
   * ``fp4_ue5m3`` case: signed activations, 16-element blocks (4 lanes) with a
     UE5M3 scale (SM107 scale type for ``tcgen05.mma ... block_scale``).  The
     scale ``amax / 6`` is rounded *up* with ``cvt.rp.satfinite.ue5m3x2.f32``
     so no element overflows E2M1, decoded back with ``cvt.rn.bf16x2.ue5m3x2``
     and the data quantized with ``cvt.rz.satfinite.pzo.e2m1x2.f32`` (SM107
     ``.rz`` to FP4 + ``.pzo`` so tiny negatives encode as +0, keeping the
     packed nibbles canonical for compression / hashing).
"""


import numpy as np
from kernels.source import from_source

def _butterfly(combine: str, offsets, indent: int = 8) -> str:
    """Unrolled xor-butterfly over ``red[0]`` (one SHFL.BFLY per offset)."""
    pad = " " * indent
    return "\n".join(
        pad + "red[0] = " + combine.format(v=f"T.cuda.__shfl_xor_sync(full, red[0], {o}, 32)")
        for o in offsets
    )


# ---------------------------------------------------------------------------
# Softmax + MXFP8
# ---------------------------------------------------------------------------
GRID, BLOCK, COLS = 2, 128, 128


ROWS_PER_CTA = 8  # 4 warps x 2 rows


ROWS = GRID * ROWS_PER_CTA


SOFTMAX_SCALE = 0.08838834764831845  # 1/sqrt(128)


LOG2E = 1.4426950408889634


SCALE_LOG2 = np.float32(SOFTMAX_SCALE * LOG2E)


def _softmax_kernel():
    return from_source(f"""
@T.function
def softmax_mxfp8(s: T.Tensor(({ROWS}, {COLS}), "float32"),
                  p: T.Tensor(({ROWS}, {COLS}), "float32"),
                  q: T.Tensor(({ROWS}, {COLS}), "uint8"),
                  q_scale: T.Tensor(({ROWS}, {COLS // 32}), "uint8")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={GRID}, block={BLOCK}))
    cta = T.cuda.block_idx("x")
    tid = T.cuda.thread_idx("x")
    warp = tid // 32
    lane = tid % 32
    full = T.uint32(0xFFFFFFFF)
    tile = T.alloc_shared(({ROWS_PER_CTA}, {COLS}), "float32", align=16)
    # Coalesced staging: thread tid copies column tid of every row.
    for r in T.serial({ROWS_PER_CTA}):
        tile[r, tid] = s[cta * {ROWS_PER_CTA} + r, tid]
    T.cuda.cta_sync()

    x = T.alloc_local((4,), "float32")
    pair = T.alloc_local((2,), "float32")
    pair_u64 = pair.view("uint64")
    red = T.alloc_local((1,), "float32")
    bits = T.alloc_local((1,), "uint32")
    q16 = T.alloc_local((2,), "uint16")
    for rr in T.serial({ROWS_PER_CTA // 4}):
        row = warp * {ROWS_PER_CTA // 4} + rr
        grow = cta * {ROWS_PER_CTA} + row
        for j in T.serial(4):
            x[j] = tile[row, lane * 4 + j]
        # 1. row max
        red[0] = T.max(T.max(x[0], x[1]), T.max(x[2], x[3]))
{_butterfly("T.max(red[0], {v})", (16, 8, 4, 2, 1))}
        neg_max: T.let = T.float32(0) - red[0] * T.float32({float(SCALE_LOG2)!r})
        # 2./3. x*scale - max*scale with packed FFMA2, then ex2.approx
        for h in T.serial(2):
            T.ptx.fma.rn.ftz.f32x2(
                pair_u64[0],
                T.cuda.make_float2(x[2 * h], x[2 * h + 1]),
                T.cuda.make_float2(T.float32({float(SCALE_LOG2)!r}), T.float32({float(SCALE_LOG2)!r})),
                T.cuda.make_float2(neg_max, neg_max),
            )
            T.ptx.ex2.approx.ftz.f32(x[2 * h], pair[0])
            T.ptx.ex2.approx.ftz.f32(x[2 * h + 1], pair[1])
        # 4. row sum (packed add) and normalize (packed mul)
        T.ptx.add.rn.ftz.f32x2(pair_u64[0], T.cuda.make_float2(x[0], x[1]), T.cuda.make_float2(x[2], x[3]))
        red[0] = pair[0] + pair[1]
{_butterfly("red[0] + {v}", (16, 8, 4, 2, 1))}
        inv: T.let = T.float32(1) / red[0]
        for h in T.serial(2):
            T.ptx.mul.rn.ftz.f32x2(pair_u64[0], T.cuda.make_float2(x[2 * h], x[2 * h + 1]),
                                   T.cuda.make_float2(inv, inv))
            x[2 * h] = pair[0]
            x[2 * h + 1] = pair[1]
            p[grow, lane * 4 + 2 * h] = pair[0]
            p[grow, lane * 4 + 2 * h + 1] = pair[1]
        # 5. MX block (32 elements = 8 lanes) amax -> UE8M0 = floor(log2 amax) - 8 (+127 bias)
        red[0] = T.max(T.max(x[0], x[1]), T.max(x[2], x[3]))
{_butterfly("T.max(red[0], {v})", (4, 2, 1))}
        bits[0] = ((T.reinterpret(red[0], ty="uint32") >> T.uint32(23)) & T.uint32(0xFF)) - T.uint32(8)
        scale8: T.let = T.cast(bits[0], "uint8")
        for h in T.serial(2):
            # operand a -> upper byte, b -> lower byte: element 2h lands at the lower address.
            T.ptx["cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.f32"](q16[h], x[2 * h + 1], x[2 * h], scale8)
            q[grow, lane * 4 + 2 * h] = T.cast(q16[h] & T.uint16(0xFF), "uint8")
            q[grow, lane * 4 + 2 * h + 1] = T.cast(q16[h] >> T.uint16(8), "uint8")
        if lane % 8 == 0:
            q_scale[grow, lane // 8] = scale8
""")


# ---------------------------------------------------------------------------
# Signed activations -> E2M1 with UE5M3 block scales (16 elements / 4 lanes)
# ---------------------------------------------------------------------------
FP4_ROWS, FP4_COLS = 8, 128


def _fp4_kernel():
    return from_source(f"""
@T.function
def quant_fp4_ue5m3(a: T.Tensor(({FP4_ROWS}, {FP4_COLS}), "float32"),
                    q: T.Tensor(({FP4_ROWS}, {FP4_COLS // 4}), "uint16"),
                    q_scale: T.Tensor(({FP4_ROWS}, {FP4_COLS // 16}), "uint8")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=2, block=128))
    cta = T.cuda.block_idx("x")
    tid = T.cuda.thread_idx("x")
    warp = tid // 32
    lane = tid % 32
    full = T.uint32(0xFFFFFFFF)
    row = cta * 4 + warp
    x = T.alloc_local((4,), "float32")
    red = T.alloc_local((1,), "float32")
    sc16 = T.alloc_local((1,), "uint16")
    dec = T.alloc_local((1,), "uint32")
    nib = T.alloc_local((2,), "uint8")
    for j in T.serial(4):
        x[j] = a[row, lane * 4 + j]
    red[0] = T.max(T.max(T.fabs(x[0]), T.fabs(x[1])), T.max(T.fabs(x[2]), T.fabs(x[3])))
{_butterfly("T.max(red[0], {v})", (2, 1), indent=4)}
    target: T.let = red[0] / T.float32(6)
    # Round the scale up so |x| / scale <= 6 (no E2M1 saturation).
    T.ptx["cvt.rp.satfinite.ue5m3x2.f32"](sc16[0], target, target)
    # Decode the low UE5M3 byte back to f32 (exact through bf16).
    T.ptx["cvt.rn.bf16x2.ue5m3x2"](dec[0], sc16[0])
    scale: T.let = T.reinterpret(T.shift_left(dec[0] & T.uint32(0xFFFF), T.uint32(16)), ty="float32")
    for h in T.serial(2):
        T.ptx["cvt.rz.satfinite.pzo.e2m1x2.f32"](nib[h], x[2 * h + 1] / scale, x[2 * h] / scale)
    q[row, lane] = T.cast(nib[0], "uint16") | T.shift_left(T.cast(nib[1], "uint16"), T.uint16(8))
    if lane % 4 == 0:
        q_scale[row, lane // 4] = T.cast(sc16[0] & T.uint16(0xFF), "uint8")
""")
