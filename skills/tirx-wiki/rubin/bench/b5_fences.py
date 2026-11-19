"""B5b: fence / wait costs (read-only async release, one-sided alias fences, restricted bulk wait).

Three measurements, all on one SM unless stated:

1. ``lat``: in-kernel %clock64 over ITER iterations of ``PRE; FENCE`` executed by every thread of
   one CTA (32 or 128 threads). PRE is the memory traffic the fence has to order (none, ld/st
   shared v4, ld/st global v4). cycles/iter of FENCE = loop(PRE;FENCE) - loop(PRE; no fence).
   Fences that TIRx's typed ``T.ptx`` surface does not accept are emitted verbatim through
   ``T.cuda.func_call`` (marked ``raw`` in the output).
2. ``bulkwait``: lane 0 issues ``cp.async.bulk.global.shared::cta.bulk_group`` of S bytes,
   ``commit_group`` and then ``wait_group{,.read,.sync_restrict::proxy::async} D`` (D = groups kept
   in flight), ITER times; cycles per iteration.
3. ``ring``: a full grid (1 CTA/SM) streams an L2-resident buffer through a STAGES-deep 1D-bulk TMA
   ring (producer = 1 thread, consumers = 4 warps reading the stage with ld.shared.v4 and summing).
   At the slot-release point every consumer thread runs the fence variant, then lane 0 of each
   warp arrives on the empty barrier. Throughput (GB/s) vs tile size; the sums are checked exactly.
Usage: python b5_fences.py [lat|bulkwait|ring]...
"""

import sys

import numpy as np

from common import compile_kernel, device_info, emit, from_source, time_launches

_RAW = {
    "async_rdrel": "fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster",
    "async_rel_cta": "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster",
    "alias_rel_sys": "fence.proxy.alias.release.sys",
    "alias_acq_sys": "fence.proxy.alias.acquire.sys",
}
_TYPED = {
    "none": None,
    "proxy_async": "fence.proxy.async",
    "proxy_async_cta": "fence.proxy.async.shared::cta",
    "proxy_alias": "fence.proxy.alias",
    "alias_rdrel_sys": "fence.alias.sync_restrict::read.release.sys",
    "acqrel_cta": "fence.acq_rel.cta",
    "acqrel_gpu": "fence.acq_rel.gpu",
    "acqrel_sys": "fence.acq_rel.sys",
    "release_sys": "fence.release.sys",
    "acquire_sys": "fence.acquire.sys",
}


def fence_stmt(name: str) -> str:
    if name in _RAW:
        fn = "bench_fence_" + name
        src = f'__device__ __forceinline__ void {fn}() {{ asm volatile(\\"{_RAW[name]};\\" ::: \\"memory\\"); }}'
        return f'T.evaluate(T.cuda.func_call("{fn}", "{src}"))'
    if _TYPED[name] is None:
        return "T.evaluate(0)"
    return f'T.ptx["{_TYPED[name]}"]()'


# ---------------------------------------------------------------- 1. fence latency
PRE = {
    "none": "T.evaluate(0)",
    "lds": 'T.ptx["ld.shared.v4.u32"](v[0], v[1], v[2], v[3], sm.ptr_to([tid * 4]))',
    "sts": 'T.ptx["st.shared.v4.u32"](sm.ptr_to([tid * 4]), v[0], v[1], v[2], v[3])',
    "ldg": 'T.ptx["ld.global.v4.u32"](v[0], v[1], v[2], v[3], g.ptr_to([tid * 4]))',
    "stg": 'T.ptx["st.global.v4.u32"](g.ptr_to([tid * 4]), v[0], v[1], v[2], v[3])',
}


def _lat_kernel(fence: str, pre: str, block: int, iters: int):
    return from_source(f"""
@T.function
def fence_lat(g: T.Tensor(({block * 4},), "int32"), res: T.Tensor(({block}, 2), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block={block}))
    tid = T.cuda.thread_idx("x")
    sm = T.alloc_shared(({block * 4},), "uint32", align=128)
    v = T.alloc_local((4,), "uint32")
    t0 = T.alloc_local((1,), "int64")
    for e in T.serial(4):
        v[e] = T.uint32(e)
    for rep in T.serial(2):
        T.cuda.cta_sync()
        t0[0] = T.cuda.mov_sreg(64, "clock64")
        for i in T.serial({iters}):
            {PRE[pre]}
            {fence_stmt(fence)}
        res[tid, 0] = T.cuda.mov_sreg(64, "clock64") - t0[0]
    res[tid, 1] = T.int64(v[0])
""")


def bench_lat():
    import torch

    iters = 2000
    fences = list(_TYPED) + list(_RAW)
    configs = [(p, 32) for p in PRE] + [("lds", 128), ("ldg", 128), ("stg", 128)]
    for pre, block in configs:
        base = None
        for fence in ["none"] + [f for f in fences if f != "none"]:
            try:
                ex = compile_kernel(_lat_kernel(fence, pre, block, iters))
            except Exception as e:  # noqa: BLE001
                emit({"bench": "b5_fences", "part": "lat", "fence": fence, "pre": pre, "block": block,
                      "error": repr(e)[:300]})
                continue
            g = torch.zeros(block * 4, dtype=torch.int32, device="cuda")
            res = torch.zeros(block, 2, dtype=torch.int64, device="cuda")
            samples = []
            for _ in range(5):
                ex(g, res)
                torch.cuda.synchronize()
                samples.append(res[:, 0].max().item() / iters)
            cyc = float(np.median(samples))
            if fence == "none":
                base = cyc
            emit({"bench": "b5_fences", "part": "lat", "feature": "fence_cost", "fence": fence,
                  "raw_ptx": fence in _RAW, "pre": pre, "block": block, "iters": iters,
                  "cycles_per_iter": round(cyc, 2), "fence_cycles": round(cyc - base, 2),
                  "spread": round(max(samples) - min(samples), 2), "correct": True})


# ---------------------------------------------------------------- 2. bulk wait
WAITS = {
    "wait": "T.ptx.cp.async_.bulk.wait_group({d})",
    "read": "T.ptx.cp.async_.bulk.wait_group.read({d})",
    "restrict": 'T.ptx["cp.async.bulk.wait_group.sync_restrict::proxy::async"]({d})',
}


def _bw_kernel(wait: str, S: int, depth: int, iters: int, slots: int):
    W = S // 4
    return from_source(f"""
@T.function
def bulk_wait(dst: T.Tensor(({slots * W},), "int32"), res: T.Tensor((2,), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    sm = T.alloc_shared(({W},), "int32", align=128)
    t0 = T.alloc_local((1,), "int64")
    for j in T.serial({(W + 31) // 32}):
        if j * 32 + lane < {W}:
            sm[j * 32 + lane] = j * 32 + lane
    T.ptx.fence.proxy.async_.shared__cta()
    T.cuda.warp_sync()
    if lane == 0:
        for rep in T.serial(2):
            t0[0] = T.cuda.mov_sreg(64, "clock64")
            for i in T.serial({iters}):
                T.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                    dst.ptr_to([(i % {slots}) * {W}]), sm.ptr_to([0]), T.uint32({S}))
                T.ptx.cp.async_.bulk.commit_group()
                {WAITS[wait].format(d=depth)}
            T.ptx.cp.async_.bulk.wait_group(0)
            res[0] = T.cuda.mov_sreg(64, "clock64") - t0[0]
""")


def bench_bulkwait():
    import torch

    iters, slots = 2000, 64
    for depth in (0, 1):
        for S in (128, 1024, 4096, 16384):
            for wait in WAITS:
                ex = compile_kernel(_bw_kernel(wait, S, depth, iters, slots))
                dst = torch.zeros(slots * S // 4, dtype=torch.int32, device="cuda")
                res = torch.zeros(2, dtype=torch.int64, device="cuda")
                samples = []
                for _ in range(5):
                    ex(dst, res)
                    torch.cuda.synchronize()
                    samples.append(res[0].item() / iters)
                ok = bool((dst.view(slots, -1) == torch.arange(S // 4, device="cuda", dtype=torch.int32)).all())
                emit({"bench": "b5_fences", "part": "bulkwait", "feature": "wait_group.sync_restrict::proxy::async",
                      "variant": wait, "bytes": S, "depth": depth, "iters": iters,
                      "cycles_per_iter": round(float(np.median(samples)), 2),
                      "spread": round(max(samples) - min(samples), 2), "correct": ok})


# ---------------------------------------------------------------- 3. TMA ring
CW = 4  # consumer warps


def _ring_kernel(fence: str, T_B: int, stages: int, tiles_per_cta: int, x_tiles: int, G: int):
    W = T_B // 4
    VPT = W // (CW * 32 * 4)  # v4 loads per consumer thread per tile
    assert VPT >= 1
    return from_source(f"""
@T.function
def ring(x: T.Tensor(({x_tiles * W},), "float32"), out: T.Tensor(({G}, {CW * 32}), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={G}, block={(CW + 1) * 32}))
    cta = T.cuda.block_idx("x")
    tid = T.cuda.thread_idx("x")
    lane = T.cuda.lane_id()
    buf = T.alloc_shared(({stages * W},), "float32", align=128)
    full = T.alloc_shared(({stages},), "uint64", align=8)
    empty = T.alloc_shared(({stages},), "uint64", align=8)
    v = T.alloc_local((4,), "float32")
    acc = T.alloc_local((1,), "float32")
    if tid == 0:
        for s in T.serial({stages}):
            T.ptx.mbarrier.init.shared.b64(full.ptr_to([s]), 1)
            T.ptx.mbarrier.init.shared.b64(empty.ptr_to([s]), {CW})
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    if tid == {CW * 32}:
        for k in T.serial({tiles_per_cta}):
            s = k % {stages}
            if k >= {stages}:
                T.cuda.mbarrier_wait(empty.ptr_to([s]), (k // {stages} - 1) % 2)
            T.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([s]), {T_B})
            T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                buf.ptr_to([s * {W}]), x.ptr_to([((cta * {tiles_per_cta} + k) % {x_tiles}) * {W}]),
                T.uint32({T_B}), full.ptr_to([s]))
    elif tid < {CW * 32}:
        acc[0] = T.float32(0)
        for k in T.serial({tiles_per_cta}):
            s = k % {stages}
            T.cuda.mbarrier_wait(full.ptr_to([s]), (k // {stages}) % 2)
            for j in T.serial({VPT}):
                T.ptx["ld.shared.v4.f32"](v[0], v[1], v[2], v[3], buf.ptr_to([s * {W} + (j * {CW * 32} + tid) * 4]))
                acc[0] = acc[0] + v[0] + v[1] + v[2] + v[3]
            {fence_stmt(fence)}
            T.cuda.warp_sync()
            if lane == 0:
                T.ptx.mbarrier.arrive.shared.b64(empty.ptr_to([s]))
        out[cta, tid] = acc[0]
""")


def _ring_ref(x, T_B, tiles_per_cta, x_tiles, G):
    W = T_B // 4
    xt = x.reshape(x_tiles, W // (CW * 32 * 4), CW * 32, 4).sum(axis=(1, 3))  # (x_tiles, CW*32)
    idx = (np.arange(G)[:, None] * tiles_per_cta + np.arange(tiles_per_cta)[None, :]) % x_tiles
    return xt[idx].sum(axis=1)


def bench_ring():
    import torch

    G = torch.cuda.get_device_properties(0).multi_processor_count
    x_bytes = 32 << 20  # L2-resident (L2 = 112 MiB)
    per_cta = 2 << 20
    for T_B in (2048, 4096, 8192):
        for stages in (2, 4):
            if stages * T_B > 40 * 1024:
                continue
            x_tiles = x_bytes // T_B
            tiles_per_cta = per_cta // T_B
            rng = np.random.default_rng(0)
            x = rng.integers(0, 4, size=x_tiles * T_B // 4).astype(np.float32)
            ref = _ring_ref(x.astype(np.float64), T_B, tiles_per_cta, x_tiles, G)
            xd = torch.from_numpy(x).cuda()
            for fence in ("none", "proxy_async", "proxy_async_cta", "async_rel_cta", "async_rdrel"):
                ex = compile_kernel(_ring_kernel(fence, T_B, stages, tiles_per_cta, x_tiles, G))
                out = torch.zeros(G, CW * 32, dtype=torch.float32, device="cuda")
                ex(xd, out)
                torch.cuda.synchronize()
                ok = bool(np.array_equal(out.cpu().numpy().astype(np.float64), ref))
                t = time_launches(ex, xd, out, warmup=3, iters=10, repeats=5)
                gbs = G * per_cta / (t["us_median"] * 1e-6) / 1e9
                emit({"bench": "b5_fences", "part": "ring", "feature": "read_only_async_release",
                      "variant": fence, "raw_ptx": fence in _RAW, "tile_B": T_B, "stages": stages,
                      "grid": G, "bytes_per_cta": per_cta, **t, "GBps": round(gbs, 1), "correct": ok})


if __name__ == "__main__":
    parts = sys.argv[1:] or ["lat", "bulkwait", "ring"]
    emit({"bench": "b5_fences", **device_info()})
    for p in parts:
        {"lat": bench_lat, "bulkwait": bench_bulkwait, "ring": bench_ring}[p]()
