"""G2 block-scaled NVFP4 GEMM with UE5M3 scale factors and collector::b reuse.

Pattern (NVFP4 weight/activation GEMM, the FP4 inference GEMM of a Rubin LLM):
a warp-specialized K-loop.  Warp 0 is the TMA producer: per K-tile it loads an
A tile (two M=128 sub-tiles, FP4, 32B-swizzled), a B tile and the two
scale-factor atoms into a 2-stage shared-memory ring guarded by full/empty
mbarriers.  Warp 1 is the single MMA issuer: it moves the scale factors from
shared into Tensor Memory with ``tcgen05.cp.32x128b.warpx4`` and issues two
``tcgen05.mma.kind::mxf4nvf4.block_scale.block16`` per K-tile, then frees the
stage with ``tcgen05.commit``.  All four warps run the epilogue
(``tcgen05.ld`` -> global) once the accumulator mbarrier fires.

Bottlenecks the SM107 features relieve:

* UE5M3 scale factors (idesc bits 23-24 = 2, sm_107f only): an 8-bit scale
  with 5 exponent bits *and* 3 mantissa bits.  UE4M3 (the NVFP4 default) only
  spans 2^-9..448, so per-block scales of tensors with large dynamic range
  saturate/flush and need an extra per-tensor FP32 scale pass; UE8M0 has range
  but no mantissa (power-of-two scales, larger quantization error).  UE5M3
  gives both, so the quantizer needs no global rescale.  The inputs use row
  exponents 2^-12..2^10 (outside UE4M3) combined with 1.25 mantissas (not
  representable in UE8M0).
* ``collector::b::fill`` / ``collector::b::lastuse``: both M sub-tiles
  multiply the same B tile.  The first MMA latches B into the tensor-core
  collector, the second re-uses it instead of re-reading B from shared memory,
  halving the B shared-memory read bandwidth of the 256-row CTA tile (the
  shared-memory read port, not the tensor core, bounds small-N FP4 GEMMs).
* ``tcgen05.alloc.exclusive``: a non-power-of-two allocation (160 columns:
  2x64 accumulator + 2 stages x 12 scale columns) that does not round up to
  256 columns.
"""


from kernels.source import from_source

M, N, K = 256, 64, 256


KT = K // 64  # K-tiles (one block16 MMA K=64 each)


STAGES = 2


A_BYTES = M * 32  # one K=64 FP4 tile: 32 bytes per row


B_BYTES = N * 32


SFA_BYTES = 2 * 512  # two 128x4 scale atoms (one per M sub-tile)


SFB_BYTES = 512  # one 128x4 atom, rows N..127 zero


TX_BYTES = A_BYTES + B_BYTES + SFA_BYTES + SFB_BYTES


SF_COL = 2 * N  # scale columns start after the two accumulators


TMEM_COLS = SF_COL + STAGES * 12  # 152 -> exclusive allocations round to 32


TMEM_ALLOC = (TMEM_COLS + 31) // 32 * 32


# Instruction descriptor, PTX Table 53 (.kind::mxf4nvf4):
# atype/btype E2M1 = 1 (bits 7-9 / 10-11), sparsity version v1 on sm_107a
# (bit 12), N>>3 (bits 17-22), scale type (bits 23-24), M>>7 (bits 27-28).
UE4M3, UE8M0, UE5M3 = 0, 1, 2


def _idesc(scale_type):
    return (1 << 7) | (1 << 10) | (1 << 12) | ((N >> 3) << 17) | (scale_type << 23) | ((128 >> 7) << 27)


def _kernel(scale_type=UE5M3, *, collector=True):
    fill = ".collector::a::discard.collector::b::fill" if collector else ".collector::a::discard"
    last = ".collector::a::discard.collector::b::lastuse" if collector else ".collector::a::discard"
    mma = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16"
    return from_source(f"""
@T.function
def nvfp4_ue5m3_gemm(a_map: T.Ptr(T.TensorMap), b_map: T.Ptr(T.TensorMap),
                     sfa: T.Tensor(({KT}, {SFA_BYTES}), "uint8"),
                     sfb: T.Tensor(({KT}, {SFB_BYTES}), "uint8"),
                     d: T.Tensor(({M}, {N}), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))
    warp = T.cuda.warp_in_warpgroup()
    lane = T.cuda.lane_id()
    a_s = T.alloc_shared(({STAGES}, {A_BYTES}), "uint8", align=1024)
    b_s = T.alloc_shared(({STAGES}, {B_BYTES}), "uint8", align=1024)
    sfa_s = T.alloc_shared(({STAGES}, {SFA_BYTES}), "uint8", align=128)
    sfb_s = T.alloc_shared(({STAGES}, {SFB_BYTES}), "uint8", align=128)
    full = T.alloc_shared(({STAGES},), "uint64")
    empty = T.alloc_shared(({STAGES},), "uint64")
    acc_full = T.alloc_shared((1,), "uint64")
    tmem = T.alloc_shared((1,), "uint32")
    regs = T.alloc_local(({N},), "float32")
    desc_a0: T.uint64
    desc_a1: T.uint64
    desc_b: T.uint64
    desc_sfa0: T.uint64
    desc_sfa1: T.uint64
    desc_sfb: T.uint64

    if warp == 0:
        T.ptx["tcgen05.alloc.exclusive.cta_group::1.sync.aligned.shared::cta.b32"](tmem.ptr_to([0]), {TMEM_ALLOC})
        if lane == 0:
            for i in T.unroll({STAGES}):
                T.ptx.mbarrier.init.shared.b64(full.ptr_to([i]), 1)
                T.ptx.mbarrier.init.shared.b64(empty.ptr_to([i]), 1)
            T.ptx.mbarrier.init.shared.b64(acc_full.ptr_to([0]), 1)
        T.ptx.tcgen05.fence__before_thread_sync()
    T.ptx.fence.proxy.async_.shared__cta()
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    T.ptx.tcgen05.fence__after_thread_sync()

    if warp == 0 and lane == 0:
        # TMA producer.
        for kt in T.serial({KT}):
            s = kt % {STAGES}
            ph = (kt // {STAGES}) % 2
            if kt >= {STAGES}:
                T.cuda.mbarrier_wait(empty.ptr_to([s]), ph ^ 1)
            T.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([s]), {TX_BYTES})
            T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
                a_s.ptr_to([s, 0]), T.address_of(a_map), kt * 32, 0, full.ptr_to([s]))
            T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
                b_s.ptr_to([s, 0]), T.address_of(b_map), kt * 32, 0, full.ptr_to([s]))
            T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                sfa_s.ptr_to([s, 0]), sfa.ptr_to([kt, 0]), {SFA_BYTES}, full.ptr_to([s]))
            T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                sfb_s.ptr_to([s, 0]), sfb.ptr_to([kt, 0]), {SFB_BYTES}, full.ptr_to([s]))
    elif warp == 1 and lane == 0:
        # Single-thread MMA issuer.
        for kt in T.serial({KT}):
            s = kt % {STAGES}
            ph = (kt // {STAGES}) % 2
            T.cuda.mbarrier_wait(full.ptr_to([s]), ph)
            T.ptx.tcgen05.fence__after_thread_sync()
            sf = tmem[0] + T.uint32({SF_COL}) + T.Cast("uint32", s * 12)
            T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_sfa0), sfa_s.ptr_to([s, 0]), ldo=0, sdo=8, swizzle=0)
            T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_sfa1), sfa_s.ptr_to([s, 512]), ldo=0, sdo=8, swizzle=0)
            T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_sfb), sfb_s.ptr_to([s, 0]), ldo=0, sdo=8, swizzle=0)
            T.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](sf, desc_sfa0)
            T.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](sf + T.uint32(4), desc_sfa1)
            T.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](sf + T.uint32(8), desc_sfb)
            T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_a0), a_s.ptr_to([s, 0]), ldo=0, sdo=16, swizzle=1)
            T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_a1), a_s.ptr_to([s, {A_BYTES // 2}]), ldo=0, sdo=16, swizzle=1)
            T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_b), b_s.ptr_to([s, 0]), ldo=0, sdo=16, swizzle=1)
            T.ptx["{mma}{fill}"](
                tmem[0], desc_a0, desc_b, T.uint32({_idesc(scale_type)}),
                sf, sf + T.uint32(8), T.ptx.pred(kt > 0))
            T.ptx["{mma}{last}"](
                tmem[0] + T.uint32({N}), desc_a1, desc_b, T.uint32({_idesc(scale_type)}),
                sf + T.uint32(4), sf + T.uint32(8), T.ptx.pred(kt > 0))
            T.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](empty.ptr_to([s]))
        T.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](acc_full.ptr_to([0]))

    # Epilogue: every warp drains its 32 TMEM lanes of both accumulators.
    T.cuda.mbarrier_wait(acc_full.ptr_to([0]), 0)
    T.ptx.tcgen05.fence__after_thread_sync()
    for sub in T.unroll(2):
        T.ptx["tcgen05.ld.sync.aligned.32x32b.x{N}.b32"](
            *[regs[i] for i in range({N})],
            tmem[0] + T.uint32(warp * 32 << 16) + T.uint32(sub * {N}))
        T.ptx.tcgen05.wait__ld.sync.aligned()
        for i in T.unroll({N}):
            d[sub * 128 + warp * 32 + lane, i] = regs[i]
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    if warp == 0:
        T.ptx.tcgen05.fence__after_thread_sync()
        T.ptx["tcgen05.dealloc.exclusive.cta_group::1.sync.aligned.b32"](tmem[0], {TMEM_ALLOC})
        T.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
""")
