"""TIRx float `Max`/`Min` follow the CUDA codegen's NaN-preserving ternary.

`CodeGenCUDA::PrintMinMaxNanPreservingImpl` (float16, bfloat16, float32, float64) emits
`((a > b) || (a != a)) ? a : b` for Max and `((a < b) || (a != a)) ? a : b` for Min: any NaN
operand gives NaN, and equal operands (including +0/-0) select the second operand. That is
different from PTX `max.f32`/`min.f32`, which return the non-NaN operand of a single NaN.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

from tirx_harness import numsim
from tvm_tirx.script import tirx as T


def _kernel(dtype: str):
    @T.function
    def minmax(
        lhs: T.Tensor((8,), dtype),
        rhs: T.Tensor((8,), dtype),
        maximum: T.Tensor((8,), dtype),
        minimum: T.Tensor((8,), dtype),
    ):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
        lane = T.cuda.lane_id()
        if lane < 8:
            maximum[lane] = T.max(lhs[lane], rhs[lane])
            minimum[lane] = T.min(lhs[lane], rhs[lane])

    return minmax


@T.function
def ptx_minmax_f32(
    lhs: T.Tensor((8,), "float32"),
    rhs: T.Tensor((8,), "float32"),
    maximum: T.Tensor((8,), "float32"),
    minimum: T.Tensor((8,), "float32"),
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    if lane < 8:
        T.ptx.max.f32(maximum[lane], lhs[lane], rhs[lane])
        T.ptx.min.f32(minimum[lane], lhs[lane], rhs[lane])


NAN = np.nan
LHS = [1.0, NAN, NAN, 0.0, -0.0, 1.0, 2.0, -3.0]
RHS = [NAN, 1.0, NAN, -0.0, 0.0, 2.0, 1.0, -3.0]
# Pair index: (1,NaN) (NaN,1) (NaN,NaN) (0,-0) (-0,0) (1,2) (2,1) (-3,-3)
EXPECT_MAX = [NAN, NAN, NAN, -0.0, 0.0, 2.0, 2.0, -3.0]
EXPECT_MIN = [NAN, NAN, NAN, -0.0, 0.0, 1.0, 1.0, -3.0]


_NUMPY_DTYPES = {
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
    "bfloat16": ml_dtypes.bfloat16,
}


def _run(func, dtype, tmp_path):
    np_dtype = _NUMPY_DTYPES[dtype]
    inputs = {
        "lhs": np.array(LHS, dtype=np_dtype),
        "rhs": np.array(RHS, dtype=np_dtype),
        "maximum": np.zeros(8, dtype=np_dtype),
        "minimum": np.zeros(8, dtype=np_dtype),
    }
    module = numsim.transpile(func, cache_dir=tmp_path)
    return numsim.Engine().run(module, inputs, outputs=["maximum", "minimum"])


def _assert_bits(actual, expected):
    actual = np.asarray(actual).astype(np.float64)
    expected = np.array(expected, dtype=np.float64)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    # Signed zeros must match too; NaN payloads are checked separately.
    finite = ~np.isnan(expected)
    np.testing.assert_array_equal(np.signbit(actual[finite]), np.signbit(expected[finite]))
    np.testing.assert_array_equal(actual[finite], expected[finite])


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_tirx_float_minmax_preserves_nan_and_selects_second_on_ties(dtype, tmp_path):
    result = _run(_kernel(dtype), dtype, tmp_path)
    _assert_bits(result.outputs["maximum"], EXPECT_MAX)
    _assert_bits(result.outputs["minimum"], EXPECT_MIN)


def test_tirx_float_minmax_nan_payload_is_first_nan_operand(tmp_path):
    nan_a = np.uint32(0x7FC00001).view(np.float32)
    nan_b = np.uint32(0xFFC00002).view(np.float32)
    lhs = np.array([nan_a, 1.0, nan_b, nan_a, 0, 0, 0, 0], dtype=np.float32)
    rhs = np.array([nan_b, nan_b, nan_a, 1.0, 0, 0, 0, 0], dtype=np.float32)
    module = numsim.transpile(_kernel("float32"), cache_dir=tmp_path)
    zeros = np.zeros(8, dtype=np.float32)
    result = numsim.Engine().run(
        module,
        {"lhs": lhs, "rhs": rhs, "maximum": zeros.copy(), "minimum": zeros.copy()},
        outputs=["maximum", "minimum"],
    )
    expected_bits = [0x7FC00001, 0xFFC00002, 0xFFC00002, 0x7FC00001]
    for name in ("maximum", "minimum"):
        np.testing.assert_array_equal(
            result.outputs[name].view(np.uint32)[:4], np.array(expected_bits, dtype=np.uint32)
        )


def test_ptx_minmax_f32_still_discards_a_single_nan(tmp_path):
    """Positive control: explicit PTX max.f32/min.f32 keeps the non-NaN operand."""
    result = _run(ptx_minmax_f32, "float32", tmp_path)
    maximum = result.outputs["maximum"]
    minimum = result.outputs["minimum"]
    np.testing.assert_array_equal(maximum[:2], np.array([1.0, 1.0], dtype=np.float32))
    np.testing.assert_array_equal(minimum[:2], np.array([1.0, 1.0], dtype=np.float32))
    assert np.isnan(maximum[2]) and np.isnan(minimum[2])
