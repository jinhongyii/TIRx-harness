"""G2 2:4-sparse exact int16 GEMM: ``tcgen05.mma.sp.kind::ti16``.

Pattern (structured-sparse integer layer, e.g. a 2:4-pruned int16 fixed-point
weight matrix times int16 activations with an exact 32-bit result, as used by
quantized DSP/audio and recommendation layers that need more than 8 bits).
A = pruned weights (M=128 output channels), stored compressed (two kept
values of every four along K) as S1Z4M11; its 2-bit position metadata lives in
Tensor Memory.  B = activations (N=64), K=64 dense, i.e. two K=32 sparse
MMAs.  TMA loads both compressed-A K-steps (32B swizzle) and both B K-steps
(64B swizzle) on one mbarrier; every warp writes its lanes of the metadata
with ``tcgen05.st``; one thread issues the two ``tcgen05.mma.sp`` and commits;
the epilogue drains the S32 accumulator with ``tcgen05.ld``.

Bottlenecks relieved:

* ``.sp`` (2:4 structured sparsity): A occupies half the shared memory and
  half the shared-memory read bandwidth, and each MMA covers twice the K of a
  dense one, doubling effective tensor throughput for pruned weights.
* ``kind::ti16`` (sm_107f): S1Z4M11 operands (|v| <= 2047, i.e. 12-bit signed)
  with exact S32 accumulation.  Integer GEMMs wider than 8 bit otherwise need
  to be split into several ``kind::i8`` passes (and ``kind::i8`` is not
  accepted by ptxas for sm_107a), or run in FP32, which is not exact once
  partial sums exceed 2^24 -- the inputs below produce sums up to ~2^27.
"""

import numpy as np

from kernels.case import RubinCase, from_source

M, N, K = 128, 64, 64
KSTEPS = K // 32
META_COL = N  # TMEM: S32 accumulator [0, N), metadata pairs [N, N + 2*KSTEPS)
# PTX Table 51: sparse selector (bits 0-1) = 1, sparse (bit 2), S32 accum (bits 4-5 = 2),
# S1Z4M11 A/B (bits 7-9, 10-12 = 3), N>>3 (17-22), M>>4 (24-28).
IDESC = 1 | (1 << 2) | (2 << 4) | (3 << 7) | (3 << 10) | ((N >> 3) << 17) | ((M >> 4) << 24)
TX = KSTEPS * (M * 32 + N * 64)


def _kernel():
    return from_source(f"""
@T.function
def sparse_ti16_gemm(a_map: T.Ptr(T.TensorMap), b_map: T.Ptr(T.TensorMap),
                     meta: T.Tensor((128, {2 * KSTEPS}), "uint32"),
                     d: T.Tensor(({M}, {N}), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))
    warp = T.cuda.warp_in_warpgroup()
    lane = T.cuda.lane_id()
    a_s = T.alloc_shared(({KSTEPS}, {M * 16}), "uint16", align=1024)
    b_s = T.alloc_shared(({KSTEPS}, {N * 32}), "uint16", align=1024)
    bars = T.alloc_shared((2,), "uint64")
    tmem = T.alloc_shared((1,), "uint32")
    regs = T.alloc_local(({N},), "int32")
    m_regs = T.alloc_local(({2 * KSTEPS},), "uint32")
    desc_a: T.uint64
    desc_b: T.uint64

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
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(bars.ptr_to([0]), {TX})
        for ks in T.unroll({KSTEPS}):
            T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
                a_s.ptr_to([ks, 0]), T.address_of(a_map), ks * 16, 0, bars.ptr_to([0]))
            T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
                b_s.ptr_to([ks, 0]), T.address_of(b_map), ks * 32, 0, bars.ptr_to([0]))

    # Sparsity metadata (pre-arranged in the hardware lane layout) -> TMEM.
    for i in T.unroll({2 * KSTEPS}):
        m_regs[i] = meta[warp * 32 + lane, i]
    T.ptx["tcgen05.st.sync.aligned.32x32b.x{2 * KSTEPS}.b32"](
        tmem[0] + T.uint32(warp * 32 << 16) + T.uint32({META_COL}), *[m_regs[i] for i in range({2 * KSTEPS})])
    T.ptx.tcgen05.wait__st.sync.aligned()
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    T.ptx.tcgen05.fence__after_thread_sync()

    if warp == 1 and lane == 0:
        T.cuda.mbarrier_wait(bars.ptr_to([0]), 0)
        T.ptx.tcgen05.fence__after_thread_sync()
        for ks in T.unroll({KSTEPS}):
            T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_a), a_s.ptr_to([ks, 0]), ldo=0, sdo=16, swizzle=1)
            T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_b), b_s.ptr_to([ks, 0]), ldo=0, sdo=32, swizzle=2)
            T.ptx["tcgen05.mma.sp.cta_group::1.kind::ti16"](
                tmem[0], desc_a, desc_b, tmem[0] + T.uint32({META_COL}) + T.uint32(ks * 2),
                T.uint32({IDESC}), T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0),
                T.ptx.pred(ks > 0))
        T.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](bars.ptr_to([1]))

    T.cuda.mbarrier_wait(bars.ptr_to([1]), 0)
    T.ptx.tcgen05.fence__after_thread_sync()
    T.ptx["tcgen05.ld.sync.aligned.32x32b.x{N}.b32"](
        *[regs[i] for i in range({N})], tmem[0] + T.uint32(warp * 32 << 16))
    T.ptx.tcgen05.wait__ld.sync.aligned()
    for i in T.unroll({N}):
        d[warp * 32 + lane, i] = regs[i]
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    if warp == 0:
        T.ptx.tcgen05.fence__after_thread_sync()
        T.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem[0], 128)
        T.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
""")


# ---------------------------------------------------------------- reference

_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _s1z4m11(values):
    values = np.asarray(values, np.int64)
    return (np.abs(values) | ((values < 0).astype(np.int64) << 15)).astype(np.uint16)


def _data():
    rng = np.random.default_rng(10716)
    a_kept = rng.integers(-2047, 2048, (M, K // 2))  # two kept values per group of four
    pairs = rng.integers(0, len(_PAIRS), (M, K // 4))
    b = rng.integers(-2047, 2048, (N, K))
    return a_kept, pairs, b


def _metadata(pairs):
    """2-bit positions -> TMEM metadata image (lane, column) for M=128 ti16/f16
    (PTX 9.7.18.10.9.4.2 layout: rows r and r+8 share a word's 16-bit halves,
    the second half of each K=32 step goes to lanes +8)."""
    image = np.zeros((128, 2 * KSTEPS), np.uint32)
    for row in range(M):
        for group in range(K // 4):
            ks, chunk = divmod(group, 8)
            first, second = _PAIRS[pairs[row, group]]
            lane = row // 32 * 32 + row % 8 + row % 32 // 16 * 16 + chunk // 4 * 8
            shift = row % 16 // 8 * 16 + chunk % 4 * 4
            image[lane, 2 * ks + 1] |= np.uint32((first | (second << 2)) << shift)
    return image


def _inputs():
    from tests.numsim.microtests.harness import PairedTensorMap

    a_kept, pairs, b = _data()
    return {
        "a_map": PairedTensorMap(_s1z4m11(a_kept), global_shape=(K // 2, M), global_strides=(K,),
                                 box_shape=(16, M), element_strides=(1, 1), swizzle="32B"),
        "b_map": PairedTensorMap(_s1z4m11(b), global_shape=(K, N), global_strides=(2 * K,),
                                 box_shape=(32, N), element_strides=(1, 1), swizzle="64B"),
        "meta": _metadata(pairs),
        "d": np.zeros((M, N), np.int32),
    }


def _reference(_inputs_unused):
    a_kept, pairs, b = _data()
    a = np.zeros((M, K), np.int64)
    for row in range(M):
        for group in range(K // 4):
            first, second = _PAIRS[pairs[row, group]]
            a[row, 4 * group + first] = a_kept[row, 2 * group]
            a[row, 4 * group + second] = a_kept[row, 2 * group + 1]
    exact = a @ b.T
    assert np.abs(exact).max() < 2**31
    return {"d": exact.astype(np.int32)}


CASES = [
    RubinCase(
        name="g2_sparse_ti16_gemm",
        group="G2",
        features=("tcgen05.mma.sp.kind::ti16 (S1Z4M11, S32 accum)", "2:4 metadata in TMEM via tcgen05.st",
                  "TMA 32B/64B swizzle"),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("d",),
        reference=_reference,
    ),
]
