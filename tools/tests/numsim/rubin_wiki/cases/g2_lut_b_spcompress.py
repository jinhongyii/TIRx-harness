"""Test cases for the Rubin wiki example ``kernels/g2_lut_b_spcompress.py``."""

import numpy as np
from kernels.g2_lut_b_spcompress import META_WORDS, VALUES, K, M, N, _kernel

from tests.numsim.rubin_wiki.case import RubinCase

# E4M3 codes for 0..7 (sign bit 0x80), and for the halves 0.5/1.5/2.5/3.5.
_E4M3 = {
    0: 0x00,
    0.5: 0x30,
    1: 0x38,
    1.5: 0x3C,
    2: 0x40,
    2.5: 0x42,
    3: 0x44,
    3.5: 0x46,
    4: 0x48,
    5: 0x4A,
    6: 0x4C,
    7: 0x4E,
}


def _e4m3(values):
    return np.array(
        [_E4M3[abs(float(v))] | (0x80 if v < 0 else 0) for v in np.ravel(values)], np.uint8
    ).reshape(np.shape(values))


def _data():
    rng = np.random.default_rng(1073)
    act = rng.integers(-3, 4, (M, K)).astype(np.float64)
    choices = np.array(sorted(_E4M3))
    codebooks = np.stack(
        [rng.choice(choices, 8, replace=False) * rng.choice([-1, 1], 8) for _ in range(N // 8)]
    )  # (N/8, 8)
    indices = rng.integers(0, 8, (N, K))
    # Bias with a distinct sub-1/2 fraction per column position in each group
    # of four: |y| can then never tie inside a 2:4 group (y - bias is a
    # multiple of 1/2), so the top-2 choice is unambiguous.
    bias = (rng.integers(-8, 9, (M, N)) + (np.arange(N) % 4 + 1) / 16.0).astype(np.float64)
    return act, codebooks, indices, bias


def _inputs():
    from tests.numsim.microtests.harness import PairedTensorMap

    act, codebooks, indices, bias = _data()
    b_idx = np.zeros((N, 64), np.uint8)
    for n in range(N):
        packed = sum(int(ix) << (3 * k) for k, ix in enumerate(indices[n]))  # little-endian 3-bit
        b_idx[n, :48] = np.frombuffer(packed.to_bytes(48, "little"), np.uint8)
    atom = np.zeros((32, 16), np.uint8)
    atom[: N // 8, :8] = _e4m3(codebooks)  # codebook g lives in lane g (cols 0-1)
    return {
        "a_map": PairedTensorMap(
            _e4m3(act),
            global_shape=(K, M),
            global_strides=(K,),
            box_shape=(64, M),
            element_strides=(1, 1),
            swizzle="64B",
        ),
        "b_map": PairedTensorMap(
            b_idx,
            global_shape=(64, N),
            global_strides=(64,),
            box_shape=(64, N),
            element_strides=(1, 1),
            swizzle="64B",
        ),
        "lut": atom.reshape(-1),
        "bias": bias.astype(np.float32),
        "y": np.full((M, N), np.nan, np.float32),
        "y_sparse": np.full((M, VALUES), np.nan, np.float32),
        "y_meta": np.zeros((M, META_WORDS), np.uint32),
    }


def _reference(_inputs_unused):
    act, codebooks, indices, bias = _data()
    w = codebooks[np.arange(N)[:, None] // 8, indices]  # dequantized (N, K)
    y = act @ w.T + bias
    assert np.array_equal(y.astype(np.float32), y)
    sparse = np.zeros((M, VALUES), np.float32)
    meta = np.zeros((M, META_WORDS), np.uint32)
    for r in range(M):
        for g in range(N // 4):
            vals = y[r, 4 * g : 4 * g + 4]
            keep = sorted(np.argsort(-np.abs(vals), kind="stable")[:2])
            assert abs(vals[keep[1]]) != abs(vals[next(i for i in range(4) if i not in keep)])
            for j, idx in enumerate(keep):
                e = 2 * g + j
                sparse[r, e] = vals[idx]
                meta[r, e // 16] |= np.uint32(idx << (2 * (e % 16)))
    return {"y": y.astype(np.float32), "y_sparse": sparse, "y_meta": meta}


CASES = [
    RubinCase(
        name="g2_lut_b_codebook_gemm_spcompress",
        group="G2",
        features=(
            "tcgen05.mma.kind::f8f6f4.decompress::lut::b (segment bit 53)",
            "tcgen05.cp.32x128b.warpx4 (LUT replication)",
            "tcgen05.ld.spcompress.max.sp::2:4.abs",
            "tcgen05.st bias preload",
            "TMA 64B swizzle",
        ),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("y", "y_sparse", "y_meta"),
        reference=_reference,
    ),
]
