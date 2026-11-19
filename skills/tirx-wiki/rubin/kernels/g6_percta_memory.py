"""G6 topology-aware placement: per-CTA global memory (PTX 9.4
``.minperctamemory`` + ``%perctamemoryoffset`` / ``%perctamemorysize``).

Pattern: a kernel that needs more scratch than smem (e.g. a spill area for a
large per-CTA reduction tree or a staging buffer for a split-K partial) asks
the driver for a per-CTA global slice with ``.entry k .minperctamemory N``
instead of allocating a ``grid * N`` workspace on the host and indexing it by
``blockIdx``. Each CTA reads its slice's base from ``%perctamemoryoffset``
(64-bit address) and the pitch from ``%perctamemorysize``.

Kernel: each CTA stages x[cta] * 2 into its per-CTA slice, then reads it back
reversed (lane i reads slot 31 - i, a cross-lane dependency through the
scratch) and writes y.

TIRx status: ``T.cuda.mov_sreg`` takes any register name, so the special
registers can be *spelled*; there is no way to attach the ``.minperctamemory``
directive to the ``.entry`` (TIRx emits CUDA C++, ``KernelAttributes`` has no
such field, and CUDA C++ has no attribute for it), so ptxas should reject the
register use. The case records what each stage does with it.
"""

import numpy as np

import tvm_tirx
from tvm_tirx.ir import PtrType
from tvm_tirx.ir.type import PrimType
from tvm_tirx.script import tirx as T

from kernels.case import RubinCase

GRID = 4


def _kernel():
    return tvm_tirx.script.from_source(
        f"""
@T.function
def percta_scratch(x: T.Tensor(({GRID}, 32), "float32"), y: T.Tensor(({GRID}, 32), "float32"),
                   sizes: T.Tensor(({GRID},), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={GRID}, block=32))
    cta = T.cuda.block_idx("x")
    lane = T.cuda.lane_id()
    base = T.cuda.mov_sreg(64, "perctamemoryoffset")
    pitch = T.cuda.mov_sreg(32, "perctamemorysize")
    scratch = T.decl_tensor(
        T.reinterpret(base, ty=PtrType(PrimType("float32"), "global")),
        ty_args=[T.Tensor((32,), "float32", scope="global")],
    )
    scratch[lane] = x[cta, lane] * T.float32(2)
    T.cuda.warp_sync()
    T.ptx["fence.acq_rel.cta"]()
    y[cta, lane] = scratch[31 - lane]
    if lane == 0:
        sizes[cta] = pitch
""",
        extra_vars={"T": T, "PtrType": PtrType, "PrimType": PrimType},
    )


def _inputs():
    rng = np.random.default_rng(66)
    return {
        "x": rng.standard_normal((GRID, 32)).astype(np.float32),
        "y": np.zeros((GRID, 32), np.float32),
        "sizes": np.zeros(GRID, np.uint32),
    }


def _reference(inputs):
    return {"y": (inputs["x"][:, ::-1] * np.float32(2)).astype(np.float32)}


CASES = [
    RubinCase(
        name="g6_percta_memory_scratch",
        group="G6",
        features=("%perctamemoryoffset", "%perctamemorysize", ".minperctamemory (not expressible)"),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("y",),
        reference=_reference,
        notes="sizes (pitch) is not compared: driver-dependent (>= .minperctamemory, multiple of 1 KiB)",
    )
]
