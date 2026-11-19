"""G1 larger on-chip working set: SM107's 576-column Tensor Memory + >256 KB shared operands.

Pattern: a wide-N tcgen05 GEMM tile.  SM100 TMEM has 512 fp32 columns per lane,
so one CTA can keep at most a 128 x 512 fp32 accumulator resident.  SM107 TMEM
has 576 columns, reachable only through an *exclusive* allocation
(``tcgen05.alloc.exclusive`` with nCols a multiple of 32 up to 576, PTX 9.4
section 9.7.18.7.1).  A 128 x 576 tile means each A tile loaded from HBM is
reused across 576 output columns instead of 512 (12.5% fewer A re-reads for
very wide N, e.g. an MLP up-projection or an LM head), and the accumulator
for columns 512..575 lives in TMEM that SM100 does not have.

The kernel is the usual warp-specialized structure:
  * warp 5 allocates 576 TMEM columns exclusively, then issues the MMAs
    (M=128, N=192 x 3, K=16 bf16 -> fp32), committing each consumed ring
    slot to its ``empty`` mbarrier and the finished tile to ``acc_full``;
  * warp 4 is the TMA producer: per k-tile one 128x64 A box and three 192x64
    B boxes (128B swizzle) into a 3-stage ring, ``full`` mbarrier with tx;
  * warps 0..3 are the epilogue: tcgen05.ld 32x32b.x16 from all 576 columns
    (third MMA's D spans columns 384..575, i.e. across the 512 boundary),
    stage 128x64 fp32 chunks in shared memory and TMA-store them.
The shared arena is ~296 KB (oversized, see g1_oversized_smem.py).  The main
case orders it A ring | B ring | C staging, so every UMMA operand starts below
256 KB.  Variant ``a_high`` orders it C staging | B ring | A ring, so A stages
1 and 2 start above 256 KB and their shared-memory descriptors need SM107's
15-bit start-address field (bit 14 set).  TIRx's
``T.cuda.tcgen05.encode_matrix_descriptor`` writes a 14-bit field, so the
kernel patches bits [0,15) with ``cvta_generic_to_shared(ptr) >> 4``
(``patch_desc=False`` keeps the stock encoder to show the truncation).

The launch uses ``cluster=1`` and no explicit ``shared_memory_mode``: the TIRx
runtime then selects ``allow_oversized`` itself, and the checkers (which
reject the explicit ``shared_memory_mode`` launch field) can analyze it.
"""

import numpy as np

from kernels.case import RubinCase, from_source
from tests.numsim.microtests.harness import PairedTensorMap

GRID = 2
BM, BK = 128, 64
N = 576  # TMEM columns used by the fp32 accumulator (> SM100's 512)
NCHUNK = 192  # per-MMA N; 3 MMAs cover 576 columns
STAGES = 3
NT = 4  # k-tiles: the 3-stage ring wraps once
K = NT * BK
M = GRID * BM
A_STAGE = BM * BK * 2  # 16 KB
B_STAGE = N * BK * 2  # 72 KB
STAGING_BYTES = BM * 64 * 4  # 32 KB epilogue staging
BAR_OFF = STAGING_BYTES + STAGES * (A_STAGE + B_STAGE)  # 303104
SMEM = BAR_OFF + 128  # 303232 B = 296 KB (> 227 KB)


def _layout(a_high: bool):
    """Byte offsets (staging, B ring, A ring) inside the dynamic arena."""
    if a_high:
        # staging | B ring | A ring: A stages 1, 2 start at 270336 / 286720 (> 256 KB).
        b_off = STAGING_BYTES
        a_off = b_off + STAGES * B_STAGE
        return 0, b_off, a_off
    # A ring | B ring | staging: every UMMA operand starts below 256 KB;
    # only the TMA-store staging buffer lives above it.
    a_off = 0
    b_off = STAGES * A_STAGE
    return b_off + STAGES * B_STAGE, b_off, a_off


def _desc(var, ptr, patch, indent):
    enc = f"""T.cuda.tcgen05.encode_matrix_descriptor(T.address_of({var}), T.address_of({ptr}), ldo=1, sdo=64, swizzle=3)"""
    if not patch:
        return enc
    fix = (
        f"{var} = T.bitwise_or(T.bitwise_and({var}, T.bitwise_not(T.uint64(0x7FFF))), "
        f"T.cast(T.shift_right(T.cuda.cvta_generic_to_shared(T.address_of({ptr})), T.uint32(4)), \"uint64\"))"
    )
    return enc + "\n" + " " * indent + fix


def _kernel(patch_desc: bool = True, a_high: bool = False, exclusive: bool = True):
    excl = ".exclusive" if exclusive else ""
    st_off, b_off, a_off = _layout(a_high)
    regs = ", ".join(f"r[{i}]" for i in range(16))
    return from_source(f"""
@T.function
def wide_n_tmem576_gemm(a_map: T.Ptr(T.TensorMap), b_map: T.Ptr(T.TensorMap),
                        c_map: T.Ptr(T.TensorMap)):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={GRID}, block=192, cluster=1,
                                              dynamic_smem_bytes={SMEM}))
    cta = T.cuda.block_idx("x")
    tid = T.cuda.thread_idx("x")
    warp = tid // 32
    lane = tid % 32
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    staging = T.decl_tensor(
        T.ptr_byte_offset(pool.data, {st_off}, ty=T.Ptr("float32", "shared.dyn")),
        ty_args=[T.Tensor(({BM}, 64), "float32", scope="shared.dyn")])
    ring_b = T.decl_tensor(
        T.ptr_byte_offset(pool.data, {b_off}, ty=T.Ptr("uint16", "shared.dyn")),
        ty_args=[T.Tensor(({STAGES}, {N}, {BK}), "uint16", scope="shared.dyn")])
    ring_a = T.decl_tensor(
        T.ptr_byte_offset(pool.data, {a_off}, ty=T.Ptr("uint16", "shared.dyn")),
        ty_args=[T.Tensor(({STAGES}, {BM}, {BK}), "uint16", scope="shared.dyn")])
    bars = T.decl_tensor(
        T.ptr_byte_offset(pool.data, {BAR_OFF}, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor(({2 * STAGES + 1},), "uint64", scope="shared.dyn")])
    tslot = T.decl_tensor(
        T.ptr_byte_offset(pool.data, {BAR_OFF + 64}, ty=T.Ptr("uint32", "shared.dyn")),
        ty_args=[T.Tensor((1,), "uint32", scope="shared.dyn")])
    r = T.alloc_local((16,), "uint32")
    idesc: T.uint32
    desc_a: T.uint64
    desc_b: T.uint64

    if tid == 0:
        for s in T.serial({STAGES}):
            T.ptx.mbarrier.init.shared.b64(T.address_of(bars[s]), 1)
            T.ptx.mbarrier.init.shared.b64(T.address_of(bars[{STAGES} + s]), 1)
        T.ptx.mbarrier.init.shared.b64(T.address_of(bars[{2 * STAGES}]), 1)
    if warp == 5:
        # 576 columns: only legal as an exclusive allocation, and only on SM107.
        T.ptx.tcgen05.alloc.cta_group__1{excl}.sync.aligned.shared__cta.b32(
            T.address_of(tslot[0]), {N})
    T.ptx.fence.mbarrier_init.release.cluster()
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    T.ptx.tcgen05.fence__after_thread_sync()
    tmem = tslot[0]

    if warp == 4:
        if lane == 0:
            for k in T.serial({NT}):
                s = k % {STAGES}
                if k >= {STAGES}:
                    T.cuda.mbarrier_wait(T.address_of(bars[{STAGES} + s]), (k // {STAGES} - 1) % 2)
                T.ptx.mbarrier.arrive.expect_tx.shared.b64(T.address_of(bars[s]), {A_STAGE + B_STAGE})
                T.evaluate(T.ptx[
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1"
                ](T.address_of(ring_a[s, 0, 0]), T.address_of(a_map), k * {BK}, cta * {BM},
                  T.address_of(bars[s])))
                for j in T.serial(3):
                    T.evaluate(T.ptx[
                        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1"
                    ](T.address_of(ring_b[s, j * {NCHUNK}, 0]), T.address_of(b_map), k * {BK}, j * {NCHUNK},
                      T.address_of(bars[s])))
    elif warp == 5:
        if lane == 0:
            T.cuda.tcgen05.encode_instr_descriptor(
                T.address_of(idesc), d_dtype="float32", a_dtype="bfloat16", b_dtype="bfloat16",
                M={BM}, N={NCHUNK}, K=16, trans_a=False, trans_b=False, n_cta_groups=1)
            for k in T.serial({NT}):
                s = k % {STAGES}
                T.cuda.mbarrier_wait(T.address_of(bars[s]), (k // {STAGES}) % 2)
                T.ptx.tcgen05.fence__after_thread_sync()
                for kk in T.serial({BK // 16}):
                    {_desc("desc_a", "ring_a[s, 0, kk * 16]", patch_desc, 20)}
                    for j in T.serial(3):
                        {_desc("desc_b", "ring_b[s, j * " + str(NCHUNK) + ", kk * 16]", patch_desc, 24)}
                        T.ptx["tcgen05.mma.cta_group::1.kind::f16"](
                            tmem + T.cast(j * {NCHUNK}, "uint32"), desc_a, desc_b, idesc, 0, 0, 0, 0,
                            T.ptx.pred(T.cast(T.if_then_else(k + kk > 0, 1, 0), "uint32")))
                # Free the ring slot once these MMAs have read it.
                T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
                    T.address_of(bars[{STAGES} + s]))
            T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
                T.address_of(bars[{2 * STAGES}]))
    else:
        # Epilogue warpgroup: warp w owns TMEM lanes / tile rows 32w..32w+31.
        T.cuda.mbarrier_wait(T.address_of(bars[{2 * STAGES}]), 0)
        T.ptx.tcgen05.fence__after_thread_sync()
        for c in T.serial({N // 64}):
            for h in T.serial(4):
                T.ptx["tcgen05.ld.sync.aligned.32x32b.x16.b32"](
                    {regs}, tmem + T.shift_left(T.cast(warp * 32, "uint32"), T.uint32(16))
                    + T.cast(c * 64 + h * 16, "uint32"))
                T.ptx.tcgen05.wait__ld.sync.aligned()
                for i in T.unroll(16):
                    staging[tid, h * 16 + i] = T.reinterpret(r[i], ty="float32")
            T.ptx.fence.proxy.async_.shared__cta()
            T.ptx.bar.sync(T.uint32(1), T.uint32(128))
            if tid == 0:
                T.evaluate(T.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"](
                    T.address_of(c_map), c * 64, cta * {BM}, T.address_of(staging[0, 0])))
                T.ptx.cp.async_.bulk.commit_group()
                T.ptx.cp.async_.bulk.wait_group.read(0)
            T.ptx.bar.sync(T.uint32(1), T.uint32(128))
        T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    if warp == 5:
        T.ptx.tcgen05.fence__after_thread_sync()
        T.ptx.tcgen05.dealloc.cta_group__1{excl}.sync.aligned.b32(tmem, {N})
        T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
""")


def _bf16_bits(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _inputs():
    rng = np.random.default_rng(576)
    a = rng.integers(-2, 3, size=(M, K)).astype(np.float32)
    b = rng.integers(-2, 3, size=(N, K)).astype(np.float32)
    c = np.full((M, N), -7, np.float32)

    def tmap(array, rows, cols, box, swizzle):
        return PairedTensorMap(
            array=array,
            global_shape=(cols, rows),
            global_strides=(cols * array.itemsize,),
            box_shape=box,
            element_strides=(1, 1),
            swizzle=swizzle,
        )

    return {
        "a_map": tmap(_bf16_bits(a), M, K, (BK, BM), "128B"),
        "b_map": tmap(_bf16_bits(b), N, K, (BK, NCHUNK), "128B"),
        "c_map": tmap(c, M, N, (64, BM), None),
    }


def _reference(inputs):
    def f32(bits):
        return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)

    a = f32(inputs["a_map"].array)
    b = f32(inputs["b_map"].array)
    return {"c_map": (a @ b.T).astype(np.float32)}


_FEATURES = (
    "tcgen05.alloc.exclusive 576 cols",
    "TMEM columns 512..575",
    "tcgen05.mma f16 SS",
    "dynamic smem >227KB (auto mode via cluster=1)",
    "TMA ring + TMA store epilogue",
)

CASES = [
    RubinCase(
        name="g1_tmem576_wide_n_gemm",
        group="G1",
        features=_FEATURES,
        kernel=_kernel,
        inputs=_inputs,
        outputs=("c_map",),
        reference=_reference,
    ),
    RubinCase(
        name="g1_tmem576_wide_n_gemm_a_above_256k",
        group="G1",
        features=_FEATURES + ("SM107 15-bit smem descriptor start (A operand > 256 KB)",),
        kernel=lambda: _kernel(a_high=True),
        inputs=_inputs,
        outputs=("c_map",),
        reference=_reference,
        notes="Same kernel; A ring placed above 256 KB, descriptor start patched to 15 bits.",
        known_gaps={
            "numsim": "kind::f16 SS MMA descriptors are decoded with the SM100 14-bit layout "
            "even on sm_107a (engine-rs runtime/tcgen_ops.rs decode_raw_tcgen_matrix_descriptor)",
        },
    ),
    RubinCase(
        name="g1_tmem576_wide_n_gemm_a_above_256k_stock_encoder",
        group="G1",
        features=_FEATURES + ("stock T.cuda.tcgen05.encode_matrix_descriptor above 256 KB",),
        kernel=lambda: _kernel(patch_desc=False, a_high=True),
        inputs=_inputs,
        outputs=("c_map",),
        reference=_reference,
        expect_verdict="error",
        notes="Negative control: the stock TIRx encoder truncates the start address to "
        "14 bits, so A stages above 256 KB alias lower shared memory (wrong result).",
    ),
    RubinCase(
        name="g1_tmem576_wide_n_gemm_nonexclusive_alloc",
        group="G1",
        features=("tcgen05.alloc (non-exclusive) 576 cols",),
        kernel=lambda: _kernel(exclusive=False),
        inputs=_inputs,
        outputs=("c_map",),
        reference=_reference,
        expect_verdict="error",
        notes="Negative control: a non-exclusive allocation must be a power of two <= 512 "
        "columns; 576 is only legal with .exclusive.",
    ),
]
