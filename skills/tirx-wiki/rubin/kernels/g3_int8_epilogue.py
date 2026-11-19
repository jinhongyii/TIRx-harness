"""G3 non-MMA compute: int8 residual + clamped-ReLU epilogue with packed SIMD ints.

Pattern (the epilogue of an int8-quantized inference layer, e.g. a quantized
ResNet/MobileNet block or an int8 MLP with a requantized residual): activations
and the residual branch are already requantized to the same int8 scale, so the
epilogue is pure lane-wise int8 math on 4 values per 32-bit register:

* ``add.sat.s8x4``      residual add with int8 saturation,
* ``max.relu.s8x4``     ReLU fused with a lower clamp (zero-point floor),
* ``min.s8x4``          upper clamp (quantized ReLU6: 6.0 / scale),
* ``set.eq.s8x4``       per-lane "hit the clamp" mask (0xff / 0x00 lanes),
  popcounted and reduced across the warp with ``shfl.bfly`` to give a per-row
  saturation counter that a calibration pass / overflow monitor consumes,
* ``sub.sat.u8x4``      the same rows re-emitted as an asymmetric uint8 tensor
  ``hi - y`` (a "headroom" map, saturating at 0).

All of these packed integer forms are sm_107f (PTX 9.2 / 9.4); before SM107 they
lower to byte-wise ``prmt``/``vmin``-style sequences.  One warp owns a 512-byte
row (each lane 4 words = one 16-byte vector).
"""

import numpy as np

from kernels.case import RubinCase, from_source

ROWS, WORDS = 8, 128  # 512 int8 per row
GRID, BLOCK = 2, 128
LO, HI = 0, 48  # quantized ReLU6 bounds in int8 units


def _bytes4(v: int) -> int:
    v &= 0xFF
    return v | (v << 8) | (v << 16) | (v << 24)


def _kernel():
    return from_source(f"""
@T.function
def int8_residual_relu6(x: T.Tensor(({ROWS}, {WORDS}), "uint32"),
                        res: T.Tensor(({ROWS}, {WORDS}), "uint32"),
                        y: T.Tensor(({ROWS}, {WORDS}), "uint32"),
                        headroom: T.Tensor(({ROWS}, {WORDS}), "uint32"),
                        clamp_count: T.Tensor(({ROWS},), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={GRID}, block={BLOCK}))
    cta = T.cuda.block_idx("x")
    tid = T.cuda.thread_idx("x")
    warp = tid // 32
    lane = tid % 32
    full = T.uint32(0xFFFFFFFF)
    row = cta * 4 + warp
    lo4 = T.uint32({_bytes4(LO)})
    hi4 = T.uint32({_bytes4(HI)})
    acc = T.alloc_local((1,), "uint32")
    clamped = T.alloc_local((1,), "uint32")
    mask = T.alloc_local((1,), "uint32")
    room = T.alloc_local((1,), "uint32")
    cnt = T.alloc_local((1,), "int32")
    cnt[0] = 0
    for j in T.serial(4):
        col = lane * 4 + j
        T.ptx["add.sat.s8x4"](acc[0], x[row, col], res[row, col])
        T.ptx["max.relu.s8x4"](clamped[0], acc[0], lo4)
        T.ptx["min.s8x4"](clamped[0], clamped[0], hi4)
        y[row, col] = clamped[0]
        T.ptx["set.eq.s8x4"](mask[0], clamped[0], hi4)
        cnt[0] = cnt[0] + T.popcount(mask[0]) // 8
        T.ptx["sub.sat.u8x4"](room[0], hi4, clamped[0])
        headroom[row, col] = room[0]
{chr(10).join(f"    cnt[0] = cnt[0] + T.cuda.__shfl_xor_sync(full, cnt[0], {o}, 32)" for o in (16, 8, 4, 2, 1))}
    if lane == 0:
        clamp_count[row] = cnt[0]
""")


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
        features=("add.sat.s8x4", "max.relu.s8x4", "min.s8x4", "set.eq.s8x4", "sub.sat.u8x4",
                  "popc + shfl.bfly reduction"),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("y", "headroom", "clamp_count"),
        reference=_reference,
        arch="sm_107a",
    ),
]
