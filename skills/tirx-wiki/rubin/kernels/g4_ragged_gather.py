"""G4 data-movement efficiency: MoE / grouped-GEMM "ragged gather" with SM107
instruction-local TMA overrides and L2 cache hints.

Pattern: in a grouped GEMM or MoE layer each expert (group) owns a ragged slab
of token rows inside one packed activation pool. Before SM107 a kernel either
kept one TensorMap per group (host encodes G descriptors) or rewrote a
descriptor in smem/global with ``tensormap.replace`` + a proxy fence per group.
SM107's ``.override::global_address`` / ``.override::global_dim_stride`` let a
single TensorMap serve every group: each ``cp.async.bulk.tensor`` names the
group's tile base address and its remaining row count in registers, and TMA
zero-fills the rows past the group's end (no reads of the next expert's rows).

Kernel: one CTA per group (expert). Warp 0 is the TMA producer, warp 1 the
consumer; a 2-stage full/empty mbarrier ring carries (16 x 8) fp32 tiles.
The consumer scales each row by the expert's per-column weight and writes the
tile to a double-buffered smem staging area that a TMA store (address
override only, into a tile-padded per-expert output slab) drains; staging
reuse is guarded with ``cp.async.bulk.wait_group.read 1``.

Cache hints (numerically transparent, here to check the checkers accept them):
- streamed activations: TMA loads carry an ``L2::cache_hint`` evict_first
  policy (``createpolicy.fractional.L2::evict_first``) and the producer issues
  ``cp.async.bulk.prefetch.tensor ... override`` for the next tile;
- reused expert weights: ``cp.async.bulk.prefetch.L2 ... L2::evict_last`` up
  front, ``ld.global.L2::cache_hint`` with an evict_last policy in the
  consumer, ``prefetch.L1::32B.valid_addr`` of the weight row, and a final
  ``applypriority.async.bulk ... L2::evict_normal`` that un-pins the weights.

Negative controls: ``g4_ragged_gather_neg_staging_reuse`` drops the
``wait_group.read 1`` before refilling a staging buffer;
``g4_ragged_gather_neg_store_dim_override_packed`` stores into a packed (not
tile-padded) output with ``.override::global_dim_stride`` on the store, hoping
it clips the ragged tail. On SM107 attribute overrides do not clip stores (the
full box is written), so the tail tile overwrites the next expert's rows
(cross-CTA WAW). Its reference is the intended clipped result.
"""

import numpy as np

from kernels.case import RubinCase, from_source

K = 16  # columns (fp32) -> 64-byte rows
BR = 8  # rows per TMA box
GROUP_ROWS = (5, 19, 8)
G = len(GROUP_ROWS)
MAXT = max((r + BR - 1) // BR for r in GROUP_ROWS)
ROW_OFF = tuple(int(v) for v in np.cumsum((0,) + GROUP_ROWS[:-1]))
TOTAL_ROWS = sum(GROUP_ROWS)
PAD = 32768  # TMA overrides need 128 KiB accessible after the override address
X_ELEMS = TOTAL_ROWS * K + PAD
Y_ELEMS = G * MAXT * BR * K + PAD
TILE_BYTES = K * BR * 4
WROW = 32  # weight rows padded to 128 B: applypriority.async.bulk needs a 128-byte aligned address


def _kernel(store_dim_override: bool = False, staging_wait: bool = True):
    load_spelling = (
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
        ".L2::cache_hint.override::global_address.override::global_dim_stride"
    )
    prefetch_spelling = (
        "cp.async.bulk.prefetch.tensor.2d.L2.global"
        ".override::global_address.override::global_dim_stride"
    )
    store_spelling = "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.override::global_address"
    store_extra = ""
    if store_dim_override:
        store_spelling += ".override::global_dim_stride"
        store_extra = 'T.cast(15, "uint8"), T.cast(rows - 1, "uint8"), T.uint32(4), T.uint16(0), '
        # Packed output: tile t of group g starts at the group's own row offset.
        store_offset = f"(base_row + t * {BR}) * {K}"
    else:
        # Tile-padded per-expert output slab.
        store_offset = f"(g * {MAXT} + t) * {BR * K}"
    wait_read = "T.ptx.cp.async_.bulk.wait_group.read(1)" if staging_wait else "T.evaluate(0)"
    return from_source(f"""
@T.function
def ragged_gather(in_map: T.Ptr(T.TensorMap),
                  x_pool: T.Tensor(({X_ELEMS},), "float32"),
                  w: T.Tensor(({G}, {WROW}), "float32"),
                  group_rows: T.Tensor(({G},), "int32"),
                  row_off: T.Tensor(({G},), "int32"),
                  y_pool: T.Tensor(({Y_ELEMS},), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={G}, block=64))
    g = T.cuda.block_idx("x")
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    stage_in = T.alloc_shared((2, {BR * K}), "float32", align=128)
    stage_out = T.alloc_shared((2, {BR * K}), "float32", align=128)
    full = T.alloc_shared((2,), "uint64", align=8)
    empty = T.alloc_shared((2,), "uint64", align=8)
    policy = T.alloc_local((1,), "uint64")
    wpol = T.alloc_local((1,), "uint64")
    wv = T.alloc_local((4,), "float32")
    n_rows = group_rows[g]
    n_tiles = (n_rows + {BR - 1}) // {BR}
    base_row = row_off[g]
    if warp == 0 and lane == 0:
        for s in T.serial(2):
            T.ptx.mbarrier.init.shared.b64(full.ptr_to([s]), 1)
            T.ptx.mbarrier.init.shared.b64(empty.ptr_to([s]), 1)
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    if warp == 0:
        if lane == 0:
            # Pin this expert's weights in L2 (reused by every tile).
            T.ptx["cp.async.bulk.prefetch.L2.global.L2::evict_last"](w.ptr_to([g, 0]), T.uint32({K * 4}))
            T.ptx["createpolicy.fractional.L2::evict_first.b64"](policy[0])
            for t in T.serial({MAXT}):
                if t < n_tiles:
                    s = t % 2
                    rows = T.min(n_rows - t * {BR}, {BR})
                    if t >= 2:
                        T.cuda.mbarrier_wait(empty.ptr_to([s]), ((t // 2) - 1) % 2)
                    T.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([s]), {TILE_BYTES})
                    T.ptx["{load_spelling}"](
                        stage_in.ptr_to([s, 0]), T.address_of(in_map),
                        T.reinterpret(x_pool.ptr_to([(base_row + t * {BR}) * {K}]), ty="uint64"),
                        T.cast({K - 1}, "uint8"), T.cast(rows - 1, "uint8"), T.uint32({K * 4 // 16}), T.uint16(0),
                        T.int32(0), T.int32(0), full.ptr_to([s]), policy[0])
                    if t + 1 < n_tiles:
                        T.ptx["{prefetch_spelling}"](
                            T.address_of(in_map),
                            T.reinterpret(x_pool.ptr_to([(base_row + (t + 1) * {BR}) * {K}]), ty="uint64"),
                            T.cast({K - 1}, "uint8"), T.cast(T.min(n_rows - (t + 1) * {BR}, {BR}) - 1, "uint8"),
                            T.uint32({K * 4 // 16}), T.uint16(0), T.int32(0), T.int32(0))
    else:
        col = lane % {K}
        T.ptx["prefetch.L1::32B.valid_addr"](w.ptr_to([g, 0]), pred=lane == 0)
        T.ptx["createpolicy.fractional.L2::evict_last.b64"](wpol[0])
        for j in T.serial(4):
            T.ptx["ld.global.L2::cache_hint.f32"](wv[j], w.ptr_to([g, col]), wpol[0])
        for t in T.serial({MAXT}):
            if t < n_tiles:
                s = t % 2
                rows = T.min(n_rows - t * {BR}, {BR})
                T.cuda.mbarrier_wait(full.ptr_to([s]), (t // 2) % 2)
                if lane == 0:
                    {wait_read}
                T.cuda.warp_sync()
                for j in T.serial(4):
                    e = j * 32 + lane
                    stage_out[s, e] = stage_in[s, e] * wv[j]
                T.ptx.fence.proxy.async_.shared__cta()
                T.cuda.warp_sync()
                if lane == 0:
                    T.ptx.mbarrier.arrive.shared.b64(empty.ptr_to([s]))
                    T.ptx["{store_spelling}"](
                        T.address_of(in_map),
                        T.reinterpret(y_pool.ptr_to([{store_offset}]), ty="uint64"),
                        {store_extra}T.int32(0), T.int32(0), stage_out.ptr_to([s, 0]))
                    T.ptx.cp.async_.bulk.commit_group()
        if lane == 0:
            T.ptx["applypriority.async.bulk.global.bulk_group.L2::evict_normal"](
                w.ptr_to([g, 0]), T.uint32({K * 4}))
            T.ptx.cp.async_.bulk.commit_group()
            T.ptx.cp.async_.bulk.wait_group(0)
""")


def _inputs():
    from tests.numsim.microtests.harness import PairedTensorMap

    rng = np.random.default_rng(4)
    x = np.zeros(X_ELEMS, np.float32)
    x[: TOTAL_ROWS * K] = rng.standard_normal(TOTAL_ROWS * K).astype(np.float32)
    # Poison the pad so a missing zero-fill (reading the next rows) is visible.
    x[TOTAL_ROWS * K :] = np.float32(1000.0)
    return {
        # The descriptor's own base/dims are dummies: every access overrides them.
        "in_map": PairedTensorMap(
            array=np.full((BR, K), -1.0, np.float32),
            global_shape=(K, BR),
            global_strides=(K * 4,),
            box_shape=(K, BR),
            element_strides=(1, 1),
        ),
        "x_pool": x,
        "w": rng.standard_normal((G, WROW)).astype(np.float32),
        "group_rows": np.array(GROUP_ROWS, np.int32),
        "row_off": np.array(ROW_OFF, np.int32),
        "y_pool": np.full(Y_ELEMS, 7.0, np.float32),
    }


def _reference(inputs):
    x, w = inputs["x_pool"], inputs["w"]
    y = inputs["y_pool"].copy()
    for g, (rows, off) in enumerate(zip(GROUP_ROWS, ROW_OFF)):
        n_tiles = (rows + BR - 1) // BR
        slab = np.zeros((n_tiles * BR, K), np.float32)
        slab[:rows] = x[off * K : (off + rows) * K].reshape(rows, K)
        out = (slab * w[g, :K][None, :]).astype(np.float32)
        start = g * MAXT * BR * K
        y[start : start + out.size] = out.ravel()
    return {"y_pool": y}


def _reference_packed_clipped(inputs):
    """What the author of the packed-output variant intended (clipped stores)."""
    x, w = inputs["x_pool"], inputs["w"]
    y = inputs["y_pool"].copy()
    for g, (rows, off) in enumerate(zip(GROUP_ROWS, ROW_OFF)):
        rows_x = x[off * K : (off + rows) * K].reshape(rows, K)
        y[off * K : (off + rows) * K] = (rows_x * w[g, :K][None, :]).astype(np.float32).ravel()
    return {"y_pool": y}


CASES = [
    RubinCase(
        name="g4_ragged_gather_tma_override",
        group="G4",
        features=(
            "cp.async.bulk.tensor .override::global_address/.override::global_dim_stride (load)",
            "cp.async.bulk.tensor store .override::global_address",
            "cp.async.bulk.prefetch.tensor .override",
            "TMA load .L2::cache_hint + createpolicy evict_first",
            "cp.async.bulk.prefetch.L2 .L2::evict_last",
            "ld.global.L2::cache_hint",
            "prefetch.L1::32B.valid_addr",
            "applypriority.async.bulk .L2::evict_normal",
        ),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("y_pool",),
        reference=_reference,
        notes="ragged per-expert row counts 5/19/8; zero-fill of the ragged tail is checked "
        "against a 1000.0-poisoned pool",
    ),
    RubinCase(
        name="g4_ragged_gather_neg_staging_reuse",
        group="G4",
        features=("negative control: TMA-store staging buffer reused without wait_group.read",),
        kernel=lambda: _kernel(staging_wait=False),
        inputs=_inputs,
        outputs=("y_pool",),
        reference=_reference,
        expect_verdict="error",
        notes="expert 1 has 3 tiles, so tile 2 overwrites stage_out[0] while tile 0's TMA store may still read it",
    ),
    RubinCase(
        name="g4_ragged_gather_neg_store_dim_override_packed",
        group="G4",
        features=(
            "negative control: TMA store .override::global_dim_stride into a packed ragged output",
        ),
        kernel=lambda: _kernel(store_dim_override=True),
        inputs=_inputs,
        outputs=("y_pool",),
        reference=_reference_packed_clipped,
        expect_verdict="error",
        notes="SM107 does not clip stores by overridden dims: each ragged tail tile writes the full "
        "8-row box into the next expert's rows (cross-CTA WAW). Reference = the intended clipped result.",
    ),
]
