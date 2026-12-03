"""Scalar E4M3FN/E8M0FNU values reinterpret to and from their one-byte payload.

NumSim holds a logical FP8 scalar as the decoded ``f32``. A ``cast`` followed by
an 8-bit store (or a byte load followed by a reinterpret) must see the exact
storage byte, including the sign of an E4M3FN NaN.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

from tirx_harness import numsim
from tirx_harness.numsim.checkers import _run_racecheck as racecheck
from tirx_harness.numsim.checkers import _run_synccheck as synccheck
from tvm_tirx.script import tirx as T


@T.function
def cast_then_store_byte(output: T.Tensor((32,), "uint8")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    q = T.cast(T.cast(lane, "float32") * T.float32(0.5) - T.float32(4), "float8_e4m3fn")
    T.ptx.st.global_.b8(output.ptr_to([lane]), T.call_intrin("tirx.reinterpret", q, ty="uint8"))


@T.function
def e4m3_byte_round_trip(source: T.Tensor((256,), "uint8"), output: T.Tensor((256,), "uint8")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=256))
    index = T.cuda.warp_id() * 32 + T.cuda.lane_id()
    value = T.call_intrin("tirx.reinterpret", source[index], ty="float8_e4m3fn")
    output[index] = T.call_intrin("tirx.reinterpret", value, ty="uint8")


@T.function
def e8m0_byte_round_trip(source: T.Tensor((256,), "uint8"), output: T.Tensor((256,), "uint8")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=256))
    index = T.cuda.warp_id() * 32 + T.cuda.lane_id()
    value = T.call_intrin("tirx.reinterpret", source[index], ty="float8_e8m0fnu")
    output[index] = T.call_intrin("tirx.reinterpret", value, ty="uint8")


@T.function
def e8m0_cast_then_byte(output: T.Tensor((32,), "uint8")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    q = T.cast(T.cast(lane + 1, "float32"), "float8_e8m0fnu")
    output[lane] = T.call_intrin("tirx.reinterpret", q, ty="uint8")


def test_e4m3_cast_then_byte_store_is_the_encoded_payload(tmp_path):
    module = numsim.transpile(cast_then_store_byte, cache_dir=tmp_path)
    result = numsim.Engine().run(module, {"output": np.zeros(32, dtype=np.uint8)})

    lane = np.arange(32, dtype=np.float32)
    expected = (lane * np.float32(0.5) - np.float32(4)).astype(ml_dtypes.float8_e4m3fn)
    np.testing.assert_array_equal(result.outputs["output"], expected.view(np.uint8))


@pytest.mark.parametrize("kernel", [e4m3_byte_round_trip, e8m0_byte_round_trip])
def test_byte_to_float8_to_byte_preserves_all_256_payloads(kernel, tmp_path):
    source = np.arange(256, dtype=np.uint8)

    module = numsim.transpile(kernel, cache_dir=tmp_path)
    result = numsim.Engine().run(module, {"source": source, "output": np.zeros(256, np.uint8)})

    np.testing.assert_array_equal(result.outputs["output"], source)


def test_e8m0_cast_then_byte_is_the_biased_exponent(tmp_path):
    module = numsim.transpile(e8m0_cast_then_byte, cache_dir=tmp_path)
    result = numsim.Engine().run(module, {"output": np.zeros(32, dtype=np.uint8)})

    lane = np.arange(1, 33, dtype=np.float64)
    np.testing.assert_array_equal(
        result.outputs["output"], (np.round(np.log2(lane)) + 127).astype(np.uint8)
    )


@pytest.mark.parametrize("check", [synccheck, racecheck], ids=["synccheck", "racecheck"])
def test_checkers_complete_on_scalar_e4m3_cast_then_byte_store(check, tmp_path):
    report = check(
        cast_then_store_byte, {"output": np.zeros(32, dtype=np.uint8)}, cache_dir=tmp_path
    )

    report.require_clean()
