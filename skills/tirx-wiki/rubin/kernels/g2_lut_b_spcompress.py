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

import numpy as np

from kernels.case import RubinCase, from_source

M, N, K = 128, 64, 128
LUT_COL = N  # TMEM columns: accumulator [0, N), codebooks [N, N+4)
IDESC = (1 << 4) | ((N >> 3) << 17) | ((M >> 4) << 24) | (1 << 29)  # F32 accum, E4M3 A/B, K=64
TX = 2 * M * 64 + N * 64 + 512
META_WORDS, VALUES = (N + 31) // 32, N // 2
SPCOMPRESS = f"tcgen05.ld.spcompress.sync.aligned.32x32b.x{N}.max.sp::2:4.abs.f32.b2"


def _kernel(*, skip_bias_wait=False):
    bias_wait = "" if skip_bias_wait else "T.ptx.tcgen05.wait__st.sync.aligned()"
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
    {bias_wait}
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


# ---------------------------------------------------------------- reference

# E4M3 codes for 0..7 (sign bit 0x80), and for the halves 0.5/1.5/2.5/3.5.
_E4M3 = {0: 0x00, 0.5: 0x30, 1: 0x38, 1.5: 0x3C, 2: 0x40, 2.5: 0x42, 3: 0x44, 3.5: 0x46,
         4: 0x48, 5: 0x4A, 6: 0x4C, 7: 0x4E}


def _e4m3(values):
    return np.array([_E4M3[abs(float(v))] | (0x80 if v < 0 else 0) for v in np.ravel(values)],
                    np.uint8).reshape(np.shape(values))


def _data():
    rng = np.random.default_rng(1073)
    act = rng.integers(-3, 4, (M, K)).astype(np.float64)
    choices = np.array(sorted(_E4M3))
    codebooks = np.stack([rng.choice(choices, 8, replace=False) * rng.choice([-1, 1], 8)
                          for _ in range(N // 8)])  # (N/8, 8)
    indices = rng.integers(0, 8, (N, K))
    # Bias with a distinct sub-1/2 fraction per column position in each group
    # of four: |y| can then never tie inside a 2:4 group (y - bias is a
    # multiple of 1/2), so the top-2 choice is unambiguous.
    bias = (rng.integers(-8, 9, (M, N)) + (np.arange(N) % 4 + 1) / 16.0).astype(np.float64)
    return act, codebooks, indices, bias


def _inputs():
    from tests.numsim.microtests.harness import PairedTensorMap

    act, codebooks, indices, bias = _data()
    b_idx = np.zeros((N, 64), np.uint8)
    for n in range(N):
        packed = sum(int(ix) << (3 * k) for k, ix in enumerate(indices[n]))  # little-endian 3-bit
        b_idx[n, :48] = np.frombuffer(packed.to_bytes(48, "little"), np.uint8)
    atom = np.zeros((32, 16), np.uint8)
    atom[: N // 8, :8] = _e4m3(codebooks)  # codebook g lives in lane g (cols 0-1)
    return {
        "a_map": PairedTensorMap(_e4m3(act), global_shape=(K, M), global_strides=(K,),
                                 box_shape=(64, M), element_strides=(1, 1), swizzle="64B"),
        "b_map": PairedTensorMap(b_idx, global_shape=(64, N), global_strides=(64,),
                                 box_shape=(64, N), element_strides=(1, 1), swizzle="64B"),
        "lut": atom.reshape(-1),
        "bias": bias.astype(np.float32),
        "y": np.full((M, N), np.nan, np.float32),
        "y_sparse": np.full((M, VALUES), np.nan, np.float32),
        "y_meta": np.zeros((M, META_WORDS), np.uint32),
    }


def _reference(_inputs_unused):
    act, codebooks, indices, bias = _data()
    w = codebooks[np.arange(N)[:, None] // 8, indices]  # dequantized (N, K)
    y = act @ w.T + bias
    assert np.array_equal(y.astype(np.float32), y)
    sparse = np.zeros((M, VALUES), np.float32)
    meta = np.zeros((M, META_WORDS), np.uint32)
    for r in range(M):
        for g in range(N // 4):
            vals = y[r, 4 * g : 4 * g + 4]
            keep = sorted(np.argsort(-np.abs(vals), kind="stable")[:2])
            assert abs(vals[keep[1]]) != abs(vals[[i for i in range(4) if i not in keep][0]])
            for j, idx in enumerate(keep):
                e = 2 * g + j
                sparse[r, e] = vals[idx]
                meta[r, e // 16] |= np.uint32(idx << (2 * (e % 16)))
    return {"y": y.astype(np.float32), "y_sparse": sparse, "y_meta": meta}


CASES = [
    RubinCase(
        name="g2_lut_b_codebook_gemm_spcompress",
        group="G2",
        features=("tcgen05.mma.kind::f8f6f4.decompress::lut::b (segment bit 53)",
                  "tcgen05.cp.32x128b.warpx4 (LUT replication)",
                  "tcgen05.ld.spcompress.max.sp::2:4.abs", "tcgen05.st bias preload", "TMA 64B swizzle"),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("y", "y_sparse", "y_meta"),
        reference=_reference,
    ),
    RubinCase(
        name="g2_lut_b_neg_missing_st_wait",
        group="G2",
        features=("negative control: bias tcgen05.st not waited (wait::st) before the MMA reads the accumulator",),
        kernel=lambda: _kernel(skip_bias_wait=True),
        inputs=_inputs,
        outputs=("y", "y_sparse", "y_meta"),
        reference=_reference,
        expect_verdict="error",
    ),
]
