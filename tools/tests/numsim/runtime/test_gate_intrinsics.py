from __future__ import annotations

import numpy as np

from tirx_harness import numsim
from tvm_tirx.script import tirx as T


@T.function
def gate_intrinsics(
    source: T.Tensor((32,), "float32"),
    output: T.Tensor((32, 5), "float32"),
):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    value: T.float32 = source[lane]
    output[lane, 0] = T.abs(value)
    output[lane, 1] = T.log1p(value)
    output[lane, 2] = T.sigmoid(value)
    output[lane, 3] = T.exp2(value)
    output[lane, 4] = T.tanh(value)


def test_gate_intrinsics_match_float32_semantics(tmp_path):
    source = np.linspace(-0.875, 8.0, 32, dtype=np.float32)
    output = np.zeros((32, 5), dtype=np.float32)
    expected = np.stack(
        (
            np.abs(source),
            np.log1p(source),
            np.float32(1) / (np.float32(1) + np.exp(-source)),
            np.exp2(source),
            np.tanh(source),
        ),
        axis=1,
    )

    module = numsim.transpile(gate_intrinsics, cache_dir=tmp_path)
    result = numsim.Engine().run(module, {"source": source, "output": output})

    np.testing.assert_allclose(result.outputs["output"], expected, rtol=2e-6, atol=2e-6)
    assert ".abs()" in module.rust_source
    assert ".ln_1p()" in module.rust_source
    assert "1.0_f32 / (1.0_f32 + (-(" in module.rust_source
    assert ".exp2()" in module.rust_source
    assert ".tanh()" in module.rust_source
