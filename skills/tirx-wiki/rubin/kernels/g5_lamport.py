"""G5 sync latency: hardware Lamport hand-off with a TMA validity report.

Pattern (Lamport-style one-shot communication, e.g. all-reduce / MoE dispatch
buffers): the receive buffer is pre-filled with a sentinel (-0.0f). The
producer writes its payload with single 16-byte stores and never writes the
sentinel (``+ 0.0f`` canonicalises -0.0 to +0.0), so no flag is needed. The
consumer bulk-copies the buffer into smem with
``.mbarrier::report::validity::per_16bytes::80000000`` on a ``layout::v1``
mbarrier; once the phase completes it reads the report predicate with
``mbarrier.test_wait.parity.phase_type::primary`` and simply re-issues the
copy until no 16-byte chunk carried the sentinel.

CTA 1 = producer, CTA 0 = consumer (grid 2, both resident). The harness's
modelling of this cross-CTA data-as-flag protocol is a known limitation; the
case only records the verdicts.
"""

import numpy as np

from kernels.case import RubinCase, from_source

N = 64  # fp32 -> 16 chunks of 16 B
W = -1.5


def _kernel(ptx_add: bool = True):
    canon = "True" if ptx_add else "False"
    return from_source(f"""
@T.function
def lamport(x: T.Tensor(({N},), "float32"), buf: T.Tensor(({N},), "float32"),
            out: T.Tensor(({N},), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=2, block=32))
    cta = T.cuda.block_idx("x")
    lane = T.cuda.lane_id()
    smem = T.alloc_shared(({N},), "float32", align=128)
    bar = T.alloc_shared((1,), "uint64", align=8)
    packed = T.alloc_local((1,), "uint128")
    vals = T.alloc_local((4,), "float32")
    ready = T.alloc_local((1,), "uint32")
    report = T.alloc_local((1,), "uint32")
    phase = T.alloc_local((1,), "uint32")
    done = T.alloc_local((1,), "uint32")
    if cta == 1:
        if lane < {N // 4}:
            for i in T.serial(4):
                if {canon}:
                    # TVMScript 0.1.0 folds `v + 0.0f` to `v` (apache/tvm-tirx#255), so
                    # canonicalise -0.0 with an explicit PTX add.
                    T.ptx["add.rn.f32"](vals[i], x[lane * 4 + i] * T.float32({W}), T.float32(0))
                else:
                    vals[i] = x[lane * 4 + i] * T.float32({W}) + T.float32(0)
            T.ptx.mov.b128(
                packed[0],
                T.reinterpret(vals[0], ty="uint32"), T.reinterpret(vals[1], ty="uint32"),
                T.reinterpret(vals[2], ty="uint32"), T.reinterpret(vals[3], ty="uint32"),
            )
            T.ptx["st.global.b128"](buf.ptr_to([lane * 4]), packed[0])
    else:
        if lane == 0:
            T.ptx["mbarrier.init.layout::v1.shared.b64"](bar.ptr_to([0]), 1)
        T.ptx.fence.mbarrier_init.release.cluster()
        T.cuda.warp_sync()
        if lane == 0:
            phase[0] = T.uint32(0)
            done[0] = T.uint32(0)
            while done[0] == T.uint32(0):
                T.ptx.mbarrier.arrive.expect_tx.shared.b64(bar.ptr_to([0]), {N * 4})
                T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.mbarrier::report::validity::per_16bytes::80000000"](
                    smem.ptr_to([0]), buf.ptr_to([0]), T.uint32({N * 4}), bar.ptr_to([0]))
                T.cuda.mbarrier_wait(bar.ptr_to([0]), phase[0])
                T.ptx["mbarrier.test_wait.parity.phase_type::primary.shared.b64"](
                    ready[0], report[0], bar.ptr_to([0]), phase[0])
                if report[0] == T.uint32(0):
                    done[0] = T.uint32(1)
                phase[0] = phase[0] ^ T.uint32(1)
        T.cuda.warp_sync()
        for j in T.serial({N // 32}):
            out[j * 32 + lane] = smem[j * 32 + lane]
""")


def _inputs():
    rng = np.random.default_rng(15)
    x = rng.standard_normal(N).astype(np.float32)
    x[::5] = 0.0  # 0 * -1.5 = -0.0 = the sentinel: the producer must canonicalise it
    return {
        "x": x,
        "buf": np.full(N, -0.0, np.float32),
        "out": np.zeros(N, np.float32),
    }


def _reference(inputs):
    y = (inputs["x"] * np.float32(W) + np.float32(0)).astype(np.float32)
    return {"out": y}


CASES = [
    RubinCase(
        name="g5_lamport_validity_report",
        group="G5",
        features=(
            "cp.async.bulk ... .mbarrier::report::validity::per_16bytes::80000000",
            "mbarrier.init.layout::v1",
            "mbarrier.test_wait.parity.phase_type::primary (report predicate)",
            "st.global.b128 producer, -0.0 canonicalised with + 0.0",
        ),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("out",),
        reference=_reference,
        notes="hardware-Lamport protocol; harness limitation known, verdicts recorded only",
    )
]
