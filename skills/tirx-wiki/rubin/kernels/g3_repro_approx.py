"""G3 minimal repro: which f32 ops of the G3 kernels are not NumSim==GPU bit-exact.

Not a representative kernel: it isolates the per-instruction behaviour behind
the NumSim-vs-GPU differences seen in ``g3_softmax_mxfp8`` (P) and
``g3_rope_trig_2pi`` (y_f32).  Inputs are the exact operand ranges those kernels
feed: softmax exponents in [-30, 0], reduction-sum divisors, and turns in
[-0.5, 0.5].  Each output is checked against float64 with the PTX error bound;
NumSim vs GPU is reported by the runner byte for byte.
"""

import numpy as np

from kernels.case import RubinCase, from_source

N = 256


def _kernel():
    return from_source(f"""
@T.function
def approx_ops(e_in: T.Tensor(({N},), "float32"), d_in: T.Tensor(({N},), "float32"),
               t_in: T.Tensor(({N},), "float32"),
               ex2_out: T.Tensor(({N},), "float32"), div_out: T.Tensor(({N},), "float32"),
               sin_out: T.Tensor(({N},), "float32"), cos_out: T.Tensor(({N},), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={N // 128}, block=128))
    i = T.cuda.block_idx("x") * 128 + T.cuda.thread_idx("x")
    T.ptx.ex2.approx.ftz.f32(ex2_out[i], e_in[i])
    div_out[i] = T.float32(1) / d_in[i]
    T.ptx["sin.approx.2pi.ftz.f32"](sin_out[i], t_in[i])
    T.ptx["cos.approx.2pi.ftz.f32"](cos_out[i], t_in[i])
""")


def _inputs():
    rng = np.random.default_rng(41)
    z = np.zeros(N, np.float32)
    return {
        "e_in": rng.uniform(-30, 0, N).astype(np.float32),
        "d_in": rng.uniform(1, 40, N).astype(np.float32),
        "t_in": rng.uniform(-0.5, 0.5, N).astype(np.float32),
        "ex2_out": z.copy(), "div_out": z.copy(), "sin_out": z.copy(), "cos_out": z.copy(),
    }


def _reference(inputs):
    e = inputs["e_in"].astype(np.float64)
    t = inputs["t_in"].astype(np.float64)
    return {
        "ex2_out": np.exp2(e).astype(np.float32),
        "div_out": (np.float32(1) / inputs["d_in"]).astype(np.float32),  # IEEE f32 div
        "sin_out": np.sin(2 * np.pi * t).astype(np.float32),
        "cos_out": np.cos(2 * np.pi * t).astype(np.float32),
    }


CASES = [
    RubinCase(
        name="g3_repro_approx_ops",
        group="G3",
        features=("ex2.approx.ftz.f32", "f32 '/' (div.rn)", "sin/cos.approx.2pi.ftz.f32"),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("ex2_out", "div_out", "sin_out", "cos_out"),
        reference=_reference,
        # ex2.approx.ftz.f32: max rel error 2^-22.5 (2 ulp); sin/cos.2pi: 2^-20 abs on [-1, 1].
        tolerance={"ex2_out": (0, 2.0**-21), "sin_out": (2.0**-20, 0), "cos_out": (2.0**-20, 0)},
        arch="sm_107a",
        notes="diagnostic repro for findings/g3.md, not a representative kernel",
    ),
]
