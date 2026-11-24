"""G2 codebook-compressed weights (LUT-B) GEMM with a 2:4-compressing epilogue.

Pattern (weight-only codebook quantization, e.g. 3-bit "lookup" quantized LLM
weights, followed by activation sparsification for the next layer):
y = act @ dequant(Wq)^T + bias, then keep the two largest-|y| of every four
outputs (2:4 structured sparsity) and emit them with their 2-bit metadata, the
operand format of a following ``tcgen05.mma.sp``.

Pipeline: TMA loads the FP8 (E4M3) activation tile (two K=64 halves,
64B-swizzled) and the *index* tile of the weights; a bulk copy brings the
per-8-output-channel codebooks, which ``tcgen05.cp.32x128b.warpx4`` replicates
into all four 32-lane TMEM sub-partitions.  The bias is preloaded into the
accumulator with ``tcgen05.st``.  One thread issues two
``tcgen05.mma.kind::f8f6f4.decompress::lut::b`` (K=64 each, enable_input_d=1),
commits to an mbarrier, and the epilogue drains TMEM with both a dense
``tcgen05.ld`` and ``tcgen05.ld.spcompress ... .max.sp::2:4.abs``.

Bottlenecks relieved:

* LUT-B: B is stored as packed 3-bit codebook indices (48 bytes encode 128 K
  values per row) and decompressed inside the tensor core.  Compared with FP8
  weights this cuts weight HBM/L2 traffic, TMA bytes and shared-memory
  capacity/read bandwidth for B by 62.5%, with no software dequantization
  pass through registers.  One 48-byte row serves two K=64 MMAs: descriptor
  bit 53 selects the 24-byte segment.
* ``tcgen05.ld.spcompress``: the 2:4 selection and metadata packing happen in
  the TMEM->register load, so the epilogue does not spend ALU work on
  top-2-of-4 sorting and halves the bytes it writes.
"""


from kernels.source import from_source

M, N, K = 128, 64, 128


LUT_COL = N  # TMEM columns: accumulator [0, N), codebooks [N, N+4)


IDESC = (1 << 4) | ((N >> 3) << 17) | ((M >> 4) << 24) | (1 << 29)  # F32 accum, E4M3 A/B, K=64


TX = 2 * M * 64 + N * 64 + 512


META_WORDS, VALUES = (N + 31) // 32, N // 2


SPCOMPRESS = f"tcgen05.ld.spcompress.sync.aligned.32x32b.x{N}.max.sp::2:4.abs.f32.b2"


def _kernel():
    return from_source(f"""
@T.function
def lut_b_gemm(a_map: T.Ptr(T.TensorMap), b_map: T.Ptr(T.TensorMap),
               lut: T.Tensor((512,), "uint8"), bias: T.Tensor(({M}, {N}), "float32"),
               y: T.Tensor(({M}, {N}), "float32"),
               y_sparse: T.Tensor(({M}, {VALUES}), "float32"),
               y_meta: T.Tensor(({M}, {META_WORDS}), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))
    warp = T.cuda.warp_in_warpgroup()
    lane = T.cuda.lane_id()
    a_s = T.alloc_shared((2, {M * 64}), "uint8", align=1024)
    b_s = T.alloc_shared(({N * 64},), "uint8", align=1024)
    lut_s = T.alloc_shared((512,), "uint8", align=128)
    bars = T.alloc_shared((2,), "uint64")
    tmem = T.alloc_shared((1,), "uint32")
    regs = T.alloc_local(({N},), "float32")
    packed = T.alloc_local(({META_WORDS + VALUES},), "uint32")
    desc_a0: T.uint64
    desc_a1: T.uint64
    desc_b: T.uint64
    desc_lut: T.uint64
    row = warp * 32 + lane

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
        for kh in T.unroll(2):
            T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
                a_s.ptr_to([kh, 0]), T.address_of(a_map), kh * 64, 0, bars.ptr_to([0]))
        T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
            b_s.ptr_to([0]), T.address_of(b_map), 0, 0, bars.ptr_to([0]))
        T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
            lut_s.ptr_to([0]), lut.ptr_to([0]), 512, bars.ptr_to([0]))

    # Bias preload: the accumulator starts at bias, MMAs run with enable_input_d.
    for i in T.unroll({N}):
        regs[i] = bias[row, i]
    T.ptx["tcgen05.st.sync.aligned.32x32b.x{N}.b32"](tmem[0] + T.uint32(warp * 32 << 16), *[regs[i] for i in range({N})])
    T.ptx.tcgen05.wait__st.sync.aligned()
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    T.ptx.tcgen05.fence__after_thread_sync()

    if warp == 1 and lane == 0:
        T.cuda.mbarrier_wait(bars.ptr_to([0]), 0)
        T.ptx.tcgen05.fence__after_thread_sync()
        T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_lut), lut_s.ptr_to([0]), ldo=0, sdo=8, swizzle=0)
        T.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](tmem[0] + T.uint32({LUT_COL}), desc_lut)
        T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_a0), a_s.ptr_to([0, 0]), ldo=0, sdo=32, swizzle=2)
        T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_a1), a_s.ptr_to([1, 0]), ldo=0, sdo=32, swizzle=2)
        T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_b), b_s.ptr_to([0]), ldo=0, sdo=32, swizzle=2)
        # Same B tile for both K halves; descriptor bit 53 picks the 24-byte index segment.
        T.ptx["tcgen05.mma.cta_group::1.kind::f8f6f4.decompress::lut::b"](
            tmem[0], desc_a0, desc_b, tmem[0] + T.uint32({LUT_COL}), T.uint32({IDESC}),
            T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0), T.ptx.pred(T.uint32(1)))
        T.ptx["tcgen05.mma.cta_group::1.kind::f8f6f4.decompress::lut::b"](
            tmem[0], desc_a1, desc_b | T.uint64({1 << 53}), tmem[0] + T.uint32({LUT_COL}), T.uint32({IDESC}),
            T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0), T.ptx.pred(T.uint32(1)))
        T.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](bars.ptr_to([1]))

    T.cuda.mbarrier_wait(bars.ptr_to([1]), 0)
    T.ptx.tcgen05.fence__after_thread_sync()
    T.ptx["tcgen05.ld.sync.aligned.32x32b.x{N}.b32"](*[regs[i] for i in range({N})], tmem[0] + T.uint32(warp * 32 << 16))
    T.ptx["{SPCOMPRESS}"](*[packed[i] for i in range({META_WORDS + VALUES})], tmem[0] + T.uint32(warp * 32 << 16))
    T.ptx.tcgen05.wait__ld.sync.aligned()
    for i in T.unroll({N}):
        y[row, i] = regs[i]
    for i in T.unroll({META_WORDS}):
        y_meta[row, i] = packed[i]
    for i in T.unroll({VALUES}):
        y_sparse[row, i] = T.reinterpret(packed[{META_WORDS} + i], ty="float32")
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    if warp == 0:
        T.ptx.tcgen05.fence__after_thread_sync()
        T.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem[0], 128)
        T.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
""")
