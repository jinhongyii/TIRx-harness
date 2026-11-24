"""G1 larger on-chip working set: oversized (>227 KB) dynamic shared memory on SM107.

Pattern: a memory-bound streaming kernel (GEMV / row reduction, the same shape
as the A-operand stream of a decode-time GEMM or a norm/reduction over a long
row) hides HBM latency with a deep TMA -> mbarrier software pipeline.  A
single producer thread issues ``cp.async.bulk.tensor`` loads into a ring of
STAGES x 32 KB shared-memory slots; consumer warps wait on the slot's ``full``
mbarrier, reduce it, and release it on its ``empty`` mbarrier.  Bytes in
flight per SM = STAGES x 32 KB, so the pipeline depth is bounded by shared
memory.  SM100's 227 KB opt-in limit allows 6 such stages; SM107 accepts up to
327 KB per block when the launch carries ``cudaLaunchAttributeSharedMemoryMode``
(TIRx: ``LaunchConfig(shared_memory_mode="allow_oversized"|"prefer_oversized")``),
so a 10-stage ring (320 KB + barriers) fits.

The ring wraps several times (NT k-tiles over 10 slots) so the full/empty phase
parity logic is exercised, not just the first fill.  Values are small integers
so the fp32 dot products are exact in any summation order (bit-exact reference).

``_ring_kernel(mode)`` takes ``"allow_oversized"`` or ``"prefer_oversized"``.
"""


from kernels.source import from_source

GRID = 2  # CTAs; each owns 128 rows


ROWS_PER_CTA = 128


TILE_K = 64  # fp32 columns per stage -> 128 x 64 x 4 B = 32 KB per stage


STAGES = 10  # 320 KB ring: only possible with oversized shared memory


NT = 24  # k-tiles per CTA -> 2.4 ring wraps


K = NT * TILE_K


ROWS = GRID * ROWS_PER_CTA


STAGE_BYTES = ROWS_PER_CTA * TILE_K * 4


BARRIER_OFFSET = STAGES * STAGE_BYTES


RING_SMEM = BARRIER_OFFSET + 1024  # 321 KB = 328704 B (< 327 KB = 334848 B)


def _ring_kernel(mode: str):
    launch = f'grid={GRID}, block=160, dynamic_smem_bytes={RING_SMEM}, shared_memory_mode="{mode}"'
    return from_source(f"""
@T.function
def oversized_smem_gemv(x_map: T.Ptr(T.TensorMap),
                        w: T.Tensor(({K},), "float32"),
                        y: T.Tensor(({ROWS},), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig({launch}))
    cta = T.cuda.block_idx("x")
    tid = T.cuda.thread_idx("x")
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    ring = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 0, ty=T.Ptr("float32", "shared.dyn")),
        ty_args=[T.Tensor(({STAGES}, {ROWS_PER_CTA}, {TILE_K}), "float32", scope="shared.dyn")],
    )
    full = T.decl_tensor(
        T.ptr_byte_offset(pool.data, {BARRIER_OFFSET}, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor(({STAGES},), "uint64", scope="shared.dyn")],
    )
    empty = T.decl_tensor(
        T.ptr_byte_offset(pool.data, {BARRIER_OFFSET + 8 * STAGES}, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor(({STAGES},), "uint64", scope="shared.dyn")],
    )
    acc = T.alloc_local((1,), "float32")

    if tid == 0:
        for s in T.serial({STAGES}):
            T.ptx.mbarrier.init.shared.b64(T.address_of(full[s]), 1)
            T.ptx.mbarrier.init.shared.b64(T.address_of(empty[s]), {ROWS_PER_CTA})
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()

    if tid == {ROWS_PER_CTA}:
        # Producer: one elected thread of warp 4 keeps STAGES TMA loads in flight.
        T.ptx.prefetch.tensormap(T.address_of(x_map))
        for k in T.serial({NT}):
            s = k % {STAGES}
            if k >= {STAGES}:
                T.cuda.mbarrier_wait(T.address_of(empty[s]), (k // {STAGES} - 1) % 2)
            T.ptx.mbarrier.arrive.expect_tx.shared.b64(T.address_of(full[s]), {STAGE_BYTES})
            T.evaluate(
                T.ptx[
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1"
                ](T.address_of(ring[s, 0, 0]), T.address_of(x_map), k * {TILE_K}, cta * {ROWS_PER_CTA},
                  T.address_of(full[s]))
            )
    elif tid < {ROWS_PER_CTA}:
        # Consumers: one row per thread, dot product with w over every stage.
        acc[0] = T.float32(0)
        for k in T.serial({NT}):
            s = k % {STAGES}
            T.cuda.mbarrier_wait(T.address_of(full[s]), (k // {STAGES}) % 2)
            for j in T.serial({TILE_K}):
                acc[0] = acc[0] + ring[s, tid, j] * w[k * {TILE_K} + j]
            # Order this slot's generic-proxy reads before the producer's next
            # async-proxy (TMA) write into it (PTX memory model, WAR across proxies).
            T.ptx.fence.proxy.async_.shared__cta()
            T.ptx.mbarrier.arrive.shared.b64(T.address_of(empty[s]))
        y[cta * {ROWS_PER_CTA} + tid] = acc[0]
""")
