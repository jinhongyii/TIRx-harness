"""G2 implicit-GEMM 1-D convolution with ``.ashift`` and ``tcgen05.shift``.

Pattern (temporal / causal 1-D convolution, e.g. the short depthwise-free
conv of Mamba/Hyena blocks or an audio front-end, run as implicit GEMM):
y[p, co] = sum_t sum_ci x[p + dil*t, ci] * W[t, co, ci].

The activation tile (128 positions x 16 channels, FP16) is loaded once by TMA
into shared memory and copied into Tensor Memory with
``tcgen05.cp.128x256b``; it is the TMEM ("TS") A operand.  The tap weights
W[t] (64 x 16) are TMA-loaded into shared memory as B operands.  One thread
issues one ``tcgen05.mma.kind::f16`` per tap into the same accumulator.

Bottleneck relieved: without row shifting, every tap needs its own A operand
(x shifted by t rows), i.e. T re-loads/re-copies of the activation tile, or an
im2col tile T times larger, multiplying shared-memory/TMEM fill traffic by T.
``tcgen05.mma ... .ashift`` multiplies and *then* shifts the TMEM A rows down
by one (lane r <- lane r+1 inside every 32-lane sub-partition; lane 31 keeps
its value), so the next tap sees x[p+1] for free.  Because the shift stays
inside a 32-lane sub-partition, each warp's 32 lanes are loaded as an
overlapping window (halo of span-1 rows) and only lanes 0..32-span produce
outputs -- the per-warp equivalent of a conv halo.

For a dilated convolution (dil=2) the extra shift between taps has no MMA to
ride on; the standalone ``tcgen05.shift.cta_group::1.down`` (8 TMEM columns =
the K=16 FP16 A row) supplies it asynchronously, ordered in the tcgen05 pipe
with the surrounding MMAs (PTX 9.7.18.6.2: mma A-read -> shift and shift ->
mma A-read are implicitly pipelined), so no wait is needed between them.
"""

import numpy as np

from kernels.case import RubinCase, from_source

CI, CO, GRID = 16, 64, 2
IDESC = (1 << 4) | ((CO >> 3) << 17) | ((128 >> 4) << 24)  # F32 accum, F16 A/B, M=128


def _geometry(taps, dil):
    span = dil * (taps - 1) + 1
    out_part = 32 - (span - 1)  # valid lanes per 32-lane sub-partition
    out_cta = 4 * out_part
    x_rows = GRID * out_cta + span - 1
    return span, out_part, out_cta, x_rows


def _kernel(taps, dil, *, ashift_suffix=".ashift.collector::b::discard", skip_acc_wait=False):
    span, out_part, out_cta, x_rows = _geometry(taps, dil)
    plain = "tcgen05.mma.cta_group::1.kind::f16"
    shifted = plain + ashift_suffix
    issue = []
    for t in range(taps):
        last = t == taps - 1
        issue.append(
            f'T.ptx["{plain if last else shifted}"](tmem[0], tmem[0] + T.uint32(64), desc_w{t}, '
            f"T.uint32({IDESC}), T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0), "
            f"T.ptx.pred(T.uint32({int(t > 0)})))"
        )
        if not last:
            issue += ['T.ptx["tcgen05.shift.cta_group::1.down"](tmem[0] + T.uint32(64))'] * (dil - 1)
    descs = "\n".join(
        f"        T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_w{t}), "
        f"w_s.ptr_to([{t * CO * CI}]), ldo=1, sdo=16, swizzle=1)"
        for t in range(taps)
    )
    decls = "\n".join(f"    desc_w{t}: T.uint64" for t in range(taps))
    body = "\n".join("        " + line for line in issue)
    acc_wait = "" if skip_acc_wait else "T.cuda.mbarrier_wait(bars.ptr_to([1]), 0)"
    return from_source(f"""
@T.function
def conv1d_ashift(x_map: T.Ptr(T.TensorMap), w_map: T.Ptr(T.TensorMap),
                  y: T.Tensor(({GRID * out_cta}, {CO}), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={GRID}, block=128))
    cta = T.cuda.block_idx("x")
    warp = T.cuda.warp_in_warpgroup()
    lane = T.cuda.lane_id()
    x_s = T.alloc_shared((128 * {CI},), "float16", align=1024)
    w_s = T.alloc_shared(({taps * CO * CI},), "float16", align=1024)
    bars = T.alloc_shared((2,), "uint64")
    tmem = T.alloc_shared((1,), "uint32")
    regs = T.alloc_local(({CO},), "float32")
    desc_x: T.uint64
{decls}
    if warp == 0:
        T.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](tmem.ptr_to([0]), 128)
        if lane == 0:
            T.ptx.mbarrier.init.shared.b64(bars.ptr_to([0]), 1)
            T.ptx.mbarrier.init.shared.b64(bars.ptr_to([1]), 1)
        T.ptx.tcgen05.fence__before_thread_sync()
    T.ptx.fence.proxy.async_.shared__cta()
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    T.ptx.tcgen05.fence__after_thread_sync()

    if warp == 0 and lane == 0:
        # TMA producer: each warp's 32 TMEM lanes get an overlapping 32-row window.
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(bars.ptr_to([0]), {128 * CI * 2 + taps * CO * CI * 2})
        for q in T.unroll(4):
            T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
                x_s.ptr_to([q * 32 * {CI}]), T.address_of(x_map), 0, cta * {out_cta} + q * {out_part}, bars.ptr_to([0]))
        T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
            w_s.ptr_to([0]), T.address_of(w_map), 0, 0, bars.ptr_to([0]))
    elif warp == 1 and lane == 0:
        T.cuda.mbarrier_wait(bars.ptr_to([0]), 0)
        T.ptx.tcgen05.fence__after_thread_sync()
        T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_x), x_s.ptr_to([0]), ldo=1, sdo=16, swizzle=1)
        T.ptx["tcgen05.cp.cta_group::1.128x256b"](tmem[0] + T.uint32(64), desc_x)
{descs}
{body}
        T.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](bars.ptr_to([1]))

    {acc_wait}
    T.ptx.tcgen05.fence__after_thread_sync()
    T.ptx["tcgen05.ld.sync.aligned.32x32b.x{CO}.b32"](
        *[regs[i] for i in range({CO})], tmem[0] + T.uint32(warp * 32 << 16))
    T.ptx.tcgen05.wait__ld.sync.aligned()
    if lane < {out_part}:
        for i in T.unroll({CO}):
            y[cta * {out_cta} + warp * {out_part} + lane, i] = regs[i]
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    if warp == 0:
        T.ptx.tcgen05.fence__after_thread_sync()
        T.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem[0], 128)
        T.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
""")


def _data(taps, dil):
    *_, x_rows = _geometry(taps, dil)
    rng = np.random.default_rng(1070 + 10 * taps + dil)
    x = rng.integers(-4, 5, (x_rows, CI)).astype(np.float16)
    w = rng.integers(-3, 4, (taps, CO, CI)).astype(np.float16)
    return x, w


def _inputs(taps, dil):
    from tests.numsim.microtests.harness import PairedTensorMap

    span, out_part, out_cta, x_rows = _geometry(taps, dil)
    x, w = _data(taps, dil)
    return {
        "x_map": PairedTensorMap(x, global_shape=(CI, x_rows), global_strides=(CI * 2,),
                                 box_shape=(CI, 32), element_strides=(1, 1), swizzle="32B"),
        "w_map": PairedTensorMap(w.reshape(taps * CO, CI), global_shape=(CI, taps * CO),
                                 global_strides=(CI * 2,), box_shape=(CI, taps * CO),
                                 element_strides=(1, 1), swizzle="32B"),
        "y": np.full((GRID * out_cta, CO), np.nan, np.float32),
    }


def _reference(taps, dil):
    span, out_part, out_cta, x_rows = _geometry(taps, dil)
    x, w = (a.astype(np.float64) for a in _data(taps, dil))
    p = GRID * out_cta
    y = sum(x[dil * t : dil * t + p] @ w[t].T for t in range(taps))
    return {"y": y.astype(np.float32)}


def _case(name, taps, dil, features, **kw):
    expect = "error" if kw.get("skip_acc_wait") else "clean"
    return RubinCase(
        name=name,
        group="G2",
        features=features,
        kernel=lambda: _kernel(taps, dil, **kw),
        inputs=lambda: _inputs(taps, dil),
        outputs=("y",),
        reference=lambda _i: _reference(taps, dil),
        expect_verdict=expect,
    )


CASES = [
    _case("g2_conv1d_ashift_4tap", 4, 1,
          ("tcgen05.mma.kind::f16 TS .ashift", "tcgen05.cp.128x256b", "TMA halo windows")),
    _case("g2_conv1d_dilated_shift", 3, 2,
          ("tcgen05.shift.cta_group::1.down", "tcgen05.mma .ashift", "tcgen05.cp.128x256b")),
    _case("g2_conv1d_neg_missing_acc_wait", 4, 1,
          ("negative control: epilogue tcgen05.ld without waiting for the MMA commit",),
          skip_acc_wait=True),
]
