"""G4 data-movement efficiency: device-side TensorMap rewrite with the PTX 9.5
allocation class (``tensormap.replace ... .alloc_large`` / ``tensormap.query``).

Pattern: the pre-override way to serve ragged groups (grouped GEMM / MoE /
paged KV) from one host descriptor is to rewrite a per-CTA copy on device:
copy the 128-byte descriptor into smem, ``tensormap.replace`` its base address
and the group's row count, publish it to a global slot with
``tensormap.cp_fenceproxy`` and acquire it with
``fence.proxy.tensormap::generic.acquire`` before the TMA load. SM107 adds an
allocation class to the descriptor: an address replacement resets it to
"small" unless the replacement says ``.alloc_large`` / ``.alloc_same``; a
"large" descriptor lets TMA assume 128 KiB (LARGE_ALLOC_MIN_SIZE) accessible
from the base. Here the experts live in one large packed pool, so each CTA
replaces with ``.alloc_large`` and records ``tensormap.query.alloc_class_large``.
The ragged row count (5/19/8 rows, only the first 8-row box is loaded) makes
TMA zero-fill rows past the group's end.
"""

import numpy as np

import tvm_tirx
from tvm_tirx.ir import PtrType
from tvm_tirx.ir.type import PrimType
from tvm_tirx.script import tirx as T

from kernels.case import RubinCase

K, BR = 16, 8
GROUP_ROWS = (5, 19, 8)
G = len(GROUP_ROWS)
ROW_OFF = tuple(int(v) for v in np.cumsum((0,) + GROUP_ROWS[:-1]))
TOTAL = sum(GROUP_ROWS)
POOL = TOTAL * K + 32768  # >= 128 KiB from every group's base


def _kernel(qualifier: str = "alloc_large"):
    qual = f"{qualifier}." if qualifier else ""
    return tvm_tirx.script.from_source(f"""
@T.function
def rewrite_load(host_map: T.Ptr(T.TensorMap),
                 desc_slots: T.Tensor(({G}, 128), "uint8"),
                 pool: T.Tensor(({POOL},), "float32"),
                 y: T.Tensor(({G}, {BR}, {K}), "float32"),
                 large: T.Tensor(({G},), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={G}, block=32))
    g = T.cuda.block_idx("x")
    lane = T.cuda.lane_id()
    image = T.alloc_shared((16,), "uint64", align=128)
    host_words = T.decl_tensor(
        T.reinterpret(T.address_of(host_map), ty=PtrType(PrimType("uint64"), "global")),
        ty_args=[T.Tensor((16,), "uint64", scope="global")],
    )
    tile = T.alloc_shared(({BR * K},), "float32", align=128)
    barrier = T.alloc_shared((1,), "uint64", align=8)
    rows = T.if_then_else(g == 0, {GROUP_ROWS[0]}, T.if_then_else(g == 1, {GROUP_ROWS[1]}, {GROUP_ROWS[2]}))
    first = T.if_then_else(g == 0, {ROW_OFF[0]}, T.if_then_else(g == 1, {ROW_OFF[1]}, {ROW_OFF[2]}))
    if lane < 16:
        image[lane] = host_words[lane]
    T.cuda.warp_sync()
    if lane == 0:
        T.ptx["tensormap_replace.tile.global_address.{qual}shared::cta.b1024.b64"](
            image.ptr_to([0]), T.reinterpret(pool.ptr_to([first * {K}]), ty="uint64"))
        T.ptx["tensormap_replace.tile.global_dim.shared::cta.b1024.b32"](image.ptr_to([0]), 1, T.uint32(rows))
    T.cuda.warp_sync()
    T.ptx["tensormap_cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned"](
        desc_slots.ptr_to([g, 0]), image.ptr_to([0]))
    if lane == 0:
        T.ptx.fence.proxy.tensormap__generic.acquire.gpu(desc_slots.ptr_to([g, 0]))
        T.ptx["tensormap_query.alloc_class_large.global.b1024"](large[g], desc_slots.ptr_to([g, 0]))
        T.ptx.mbarrier.init.shared.b64(barrier.ptr_to([0]), 1)
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.warp_sync()
    if lane == 0:
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(barrier.ptr_to([0]), {BR * K * 4})
        T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"](
            tile.ptr_to([0]), desc_slots.ptr_to([g, 0]), 0, 0, barrier.ptr_to([0]))
    T.cuda.mbarrier_wait(barrier.ptr_to([0]), 0)
    for i in T.serial({BR * K // 32}):
        e = i * 32 + lane
        y[g, e // {K}, e % {K}] = tile[e]
""", extra_vars={"T": T, "PtrType": PtrType, "PrimType": PrimType})


def _inputs():
    from tests.numsim.microtests.harness import PairedTensorMap

    rng = np.random.default_rng(44)
    pool = np.full(POOL, 1000.0, np.float32)  # poison: a missing zero-fill shows up
    pool[: TOTAL * K] = rng.standard_normal(TOTAL * K).astype(np.float32)
    dummy = np.full((BR, K), -1.0, np.float32)
    return {
        # Host-encoded descriptor of a small dummy tensor (alloc class small);
        # every CTA re-points a copy of it at its expert's rows.
        "host_map": PairedTensorMap(
            array=dummy, global_shape=(K, BR), global_strides=(K * 4,), box_shape=(K, BR),
            element_strides=(1, 1),
        ),
        "desc_slots": np.zeros((G, 128), np.uint8),
        "pool": pool,
        "y": np.zeros((G, BR, K), np.float32),
        "large": np.full(G, 0xDEADBEEF, np.uint32),
    }


def _reference(large: int):
    def ref(inputs):
        pool = inputs["pool"]
        y = np.zeros((G, BR, K), np.float32)
        for g, (rows, off) in enumerate(zip(GROUP_ROWS, ROW_OFF)):
            n = min(rows, BR)
            y[g, :n] = pool[off * K : (off + n) * K].reshape(n, K)
        return {"y": y, "large": np.full(G, large, np.uint32)}

    return ref


CASES = [
    RubinCase(
        name="g4_tensormap_rewrite_alloc_large",
        group="G4",
        features=(
            "tensormap.replace.tile.global_address.alloc_large",
            "tensormap.replace.tile.global_dim",
            "tensormap.cp_fenceproxy + fence.proxy.tensormap::generic.acquire",
            "tensormap.query.alloc_class_large",
        ),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("y", "large"),
        reference=_reference(1),
        notes="",
    ),
]
