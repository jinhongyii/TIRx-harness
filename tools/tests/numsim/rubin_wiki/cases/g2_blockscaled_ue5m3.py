"""Test cases for the Rubin wiki example ``kernels/g2_blockscaled_ue5m3.py``."""

import numpy as np
from kernels.g2_blockscaled_ue5m3 import KT, SFA_BYTES, SFB_BYTES, K, M, N, _kernel

from tests.numsim.rubin_wiki.case import RubinCase

_E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float64)


def _e2m1_decode(codes):
    return np.where(codes & 8, -1.0, 1.0) * _E2M1[codes & 7]


def _ue5m3_decode(code):
    """Unsigned E5M3, bias 15, subnormals at exponent field 0, 0xff NaN."""
    code = np.asarray(code, np.int64)
    exp, man = code >> 3, code & 7
    return np.where(exp == 0, man / 8.0 * 2.0**-14, (1 + man / 8.0) * 2.0 ** (exp - 15))


def _ue5m3_encode(exponent, mantissa3):
    return ((np.asarray(exponent) + 15) << 3 | np.asarray(mantissa3)).astype(np.uint8)


def _pack_fp4(codes):
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)


def _sf_atom(scales_128x4):
    """128 rows x 4 block scales -> the 512-byte 32x16B atom (row r -> lane r%32, word r//32)."""
    atom = np.zeros((32, 4, 4), np.uint8)
    for r in range(scales_128x4.shape[0]):
        atom[r % 32, r // 32] = scales_128x4[r]
    return atom.reshape(-1)


def _operands():
    rng = np.random.default_rng(2107)
    a_codes = rng.integers(0, 16, (M, K), dtype=np.uint8)
    b_codes = rng.integers(0, 16, (N, K), dtype=np.uint8)
    # Scale = 2^(row exponent + {0,1}) * {1, 1.25}: wide per-row range (beyond
    # UE4M3) but a narrow per-row spread so every FP32 partial sum is exact.
    a_row_exp = rng.choice(np.array([-12, -6, 0, 5, 10]), M)
    b_row_exp = rng.choice(np.array([-4, 0, 3]), N)
    a_sf = _ue5m3_encode(
        a_row_exp[:, None] + rng.integers(0, 2, (M, K // 16)),
        rng.choice(np.array([0, 2]), (M, K // 16)),
    )
    b_sf = _ue5m3_encode(
        b_row_exp[:, None] + rng.integers(0, 2, (N, K // 16)),
        rng.choice(np.array([0, 2]), (N, K // 16)),
    )
    return a_codes, b_codes, a_sf, b_sf


def _inputs():
    from tests.numsim.microtests.harness import PairedTensorMap

    a_codes, b_codes, a_sf, b_sf = _operands()
    sfa = np.zeros((KT, SFA_BYTES), np.uint8)
    sfb = np.zeros((KT, SFB_BYTES), np.uint8)
    for kt in range(KT):
        cols = slice(kt * 4, kt * 4 + 4)
        sfa[kt, :512] = _sf_atom(a_sf[:128, cols])
        sfa[kt, 512:] = _sf_atom(a_sf[128:, cols])
        padded = np.zeros((128, 4), np.uint8)
        padded[:N] = b_sf[:, cols]
        sfb[kt] = _sf_atom(padded)

    def fp4_map(codes, rows):
        return PairedTensorMap(
            _pack_fp4(codes),
            global_shape=(K // 2, rows),
            global_strides=(K // 2,),
            box_shape=(32, rows),
            element_strides=(1, 1),
            swizzle="32B",
        )

    return {
        "a_map": fp4_map(a_codes, M),
        "b_map": fp4_map(b_codes, N),
        "sfa": sfa,
        "sfb": sfb,
        "d": np.full((M, N), np.nan, np.float32),
    }


def _reference(_inputs_unused):
    a_codes, b_codes, a_sf, b_sf = _operands()
    a = _e2m1_decode(a_codes) * np.repeat(_ue5m3_decode(a_sf), 16, axis=1)
    b = _e2m1_decode(b_codes) * np.repeat(_ue5m3_decode(b_sf), 16, axis=1)
    exact = a @ b.T  # float64; operands chosen so FP32 accumulation is exact
    assert np.array_equal(exact.astype(np.float32).astype(np.float64), exact)
    return {"d": exact.astype(np.float32)}


_FEATURES = (
    "tcgen05.mma.kind::mxf4nvf4.block_scale.block16 (UE5M3 idesc)",
    "collector::b::fill/lastuse",
    "tcgen05.cp.32x128b.warpx4",
    "tcgen05.alloc.exclusive",
    "TMA 32B swizzle",
    "mbarrier ring",
)


CASES = [
    RubinCase(
        name="g2_nvfp4_ue5m3_collector_b_gemm",
        group="G2",
        features=_FEATURES,
        kernel=_kernel,
        inputs=_inputs,
        outputs=("d",),
        reference=_reference,
    ),
    RubinCase(
        name="g2_nvfp4_ue5m3_no_collector_gemm",
        group="G2",
        features=("baseline without collector::b (same result expected)",),
        kernel=lambda: _kernel(collector=False),
        inputs=_inputs,
        outputs=("d",),
        reference=_reference,
        notes="Baseline: each MMA re-reads B from shared; must equal the collector variant.",
    ),
]
