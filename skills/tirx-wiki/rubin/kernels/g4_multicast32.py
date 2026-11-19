"""G4 data-movement efficiency: wide-cluster TMA multicast with
``.multicast::cluster::32b`` (SM107).

Pattern: in a GEMM-like K loop every CTA of a cluster needs the same B (weight)
tile. Instead of each CTA fetching it from L2, the B tile is split into
NC row slices; CTA r TMA-loads slice r once and multicasts it into the same
smem offset of all NC CTAs (each CTA's full barrier receives NC complete_tx
contributions). Pre-SM107 the multicast mask was 16 bits, so a cluster could
broadcast to at most 16 CTAs; SM107's ``multicast::cluster::32b`` takes a
32-bit CTA mask. Releasing a stage back to the NC producers uses the
SM107 multicast mbarrier arrive (``mbarrier.arrive...multicast::cluster::32b``),
one instruction per consumer instead of NC remote arrives.

Kernel: cluster of NC CTAs (one cluster), warp 0 = TMA producer, warp 1 =
consumer, 2-stage full/empty mbarrier ring over KT k-steps. Per CTA:
C[r] (8 x 32) = A[r] (8 x 64) @ B (64 x 32), k-step KB = NC rows, fp32 scalar FMAs on small
integers (bit exact on any accumulation order). B loads carry an
``L2::cache_hint`` evict_last policy (B is shared by every cluster).
"""

import numpy as np

from kernels.case import RubinCase, from_source

M, N, KTOT = 8, 32, 64  # B rows are 128 B: a multicast TMA destination must be 128-byte aligned
PER_LANE = M * N // 32


def _kernel(nc: int, *, release_all: bool = True, nonportable: bool = False):
    mask = (1 << nc) - 1
    KB, KT = nc, KTOT // nc  # one 128-byte B row per CTA per k-step
    a_bytes = M * KB * 4
    b_bytes = KB * N * 4
    # Negative control (release_all=False): the consumer arrives NC times on
    # its own CTA's empty barrier only, so a peer producer can multicast the
    # next k-step into a stage this CTA is still reading.
    release = (
        f'T.ptx["mbarrier.arrive.release.cluster.shared::cluster.multicast::cluster::32b.b64"]'
        f"(empty.ptr_to([s]), T.uint32(1), T.uint32({mask}))"
        if release_all
        else f"T.ptx.mbarrier.arrive.shared.b64(st[0], empty.ptr_to([s]), T.uint32({nc}))"
    )
    launch_extra = ', portable_cluster_size_mode="allow_non_portable"' if nonportable else ""
    return from_source(f"""
@T.function
def mc_gemm(a_map: T.Ptr(T.TensorMap), b_map: T.Ptr(T.TensorMap),
            c: T.Tensor(({nc}, {M}, {N}), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={nc}, block=64, cluster={nc}{launch_extra}))
    r = T.cuda.cluster_cta_id("x")
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    a_st = T.alloc_shared((2, {M * KB}), "float32", align=128)
    b_st = T.alloc_shared((2, {KB * N}), "float32", align=128)
    full = T.alloc_shared((2,), "uint64", align=8)
    empty = T.alloc_shared((2,), "uint64", align=8)
    policy = T.alloc_local((1,), "uint64")
    acc = T.alloc_local(({PER_LANE},), "float32")
    st = T.alloc_local((1,), "uint64")
    if warp == 0 and lane == 0:
        for s in T.serial(2):
            T.ptx.mbarrier.init.shared.b64(full.ptr_to([s]), 1)
            T.ptx.mbarrier.init.shared.b64(empty.ptr_to([s]), {nc})
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cluster_sync()
    if warp == 0:
        if lane == 0:
            T.ptx["createpolicy.fractional.L2::evict_last.b64"](policy[0])
            for kt in T.serial({KT}):
                s = kt % 2
                if kt >= 2:
                    T.cuda.mbarrier_wait(empty.ptr_to([s]), ((kt // 2) - 1) % 2)
                T.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([s]), {a_bytes + b_bytes})
                T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"](
                    a_st.ptr_to([s, 0]), T.address_of(a_map), kt * {KB}, r * {M}, full.ptr_to([s]))
                T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster::32b.L2::cache_hint"](
                    b_st.ptr_to([s, r * {KB * N // nc}]), T.address_of(b_map), 0, kt * {KB} + r * {KB // nc},
                    full.ptr_to([s]), T.uint32({mask}), policy[0])
    else:
        for j in T.serial({PER_LANE}):
            acc[j] = T.float32(0)
        for kt in T.serial({KT}):
            s = kt % 2
            T.cuda.mbarrier_wait(full.ptr_to([s]), (kt // 2) % 2)
            for j in T.serial({PER_LANE}):
                e = j * 32 + lane
                for k in T.serial({KB}):
                    acc[j] = acc[j] + a_st[s, (e // {N}) * {KB} + k] * b_st[s, k * {N} + e % {N}]
            # Generic reads of the stage must be ordered before the next TMA
            # (async-proxy) writes into it; racecheck requires this fence.
            T.ptx.fence.proxy.async_.shared__cta()
            T.cuda.warp_sync()
            if lane == 0:
                {release}
        for j in T.serial({PER_LANE}):
            e = j * 32 + lane
            c[r, e // {N}, e % {N}] = acc[j]
    T.cuda.cluster_sync()
""")


def _inputs(nc: int):
    from tests.numsim.microtests.harness import PairedTensorMap

    KB = nc
    rng = np.random.default_rng(40 + nc)
    a = rng.integers(-3, 4, (nc * M, KTOT)).astype(np.float32)
    b = rng.integers(-3, 4, (KTOT, N)).astype(np.float32)
    return {
        "a_map": PairedTensorMap(
            array=a, global_shape=(KTOT, nc * M), global_strides=(KTOT * 4,),
            box_shape=(KB, M), element_strides=(1, 1),
        ),
        "b_map": PairedTensorMap(
            array=b, global_shape=(N, KTOT), global_strides=(N * 4,),
            box_shape=(N, KB // nc), element_strides=(1, 1),
        ),
        "c": np.zeros((nc, M, N), np.float32),
    }


def _reference(nc: int):
    def ref(inputs):
        a = inputs["a_map"].array.reshape(nc, M, KTOT).astype(np.float64)
        b = inputs["b_map"].array.astype(np.float64)
        return {"c": (a @ b).astype(np.float32)}

    return ref


def _case(nc, nonportable=False, **kw):
    return RubinCase(
        name=f"g4_multicast32_gemm_cluster{nc}" + ("_nonportable" if nonportable else ""),
        group="G4",
        features=(
            "cp.async.bulk.tensor .multicast::cluster::32b (+ .L2::cache_hint evict_last)",
            "mbarrier.arrive.release.cluster.shared::cluster.multicast::cluster::32b",
            f"cluster size {nc}"
            + (" (LaunchConfig portable_cluster_size_mode=allow_non_portable)" if nonportable else ""),
        ),
        kernel=lambda: _kernel(nc, nonportable=nonportable),
        inputs=lambda: _inputs(nc),
        outputs=("c",),
        reference=_reference(nc),
        **kw,
    )


CASES = [
    _case(8),
    _case(16),
    _case(16, nonportable=True),
    _case(32),
    RubinCase(
        name="g4_multicast32_neg_local_release",
        group="G4",
        features=("negative control: stage released only locally before peers multicast into it",),
        kernel=lambda: _kernel(16, release_all=False),
        inputs=lambda: _inputs(16),
        outputs=("c",),
        reference=_reference(16),
        expect_verdict="error",
        notes="each producer only waits on its own CTA's consumer, so peers' multicasts can "
        "overwrite stage s of a CTA that is still reading it (WAR across CTAs)",
    ),
]
