"""B4.3: L2 priority controls -- keep a reused "weights" range resident while a
large "activations" range streams through L2.

Persistent grid (one single-warp CTA per SM). R rounds; in every round each CTA
bulk-copies (``cp.async.bulk`` global->smem, 16 KB chunks, 8-stage ring) its
slice of the weights W (the same bytes every round) and then a fresh slice of
the activations (L2-size bytes per round, never reused). Data is consumed by a
32-word checksum per chunk (checked against torch). L2 is flushed before every
launch, so round 0 reads W from HBM and rounds 1..R-1 hit L2 only if W survived
the activation stream.

Variants (only the cache hints differ):
- ``none``           : plain loads everywhere.
- ``ef_stream``      : activation loads carry an ``L2::cache_hint`` evict_first policy.
- ``el_load``        : SM90/SM100 way to protect W: weight loads carry an evict_last policy.
- ``el_prefetch``    : SM107: at kernel start each CTA issues
                       ``cp.async.bulk.prefetch.L2.global.L2::evict_last`` over its W slice;
                       weight loads are plain.
- ``el_prefetch+ef`` / ``el_load+ef`` : combined with evict_first on the stream.
Every evict_last variant ends with ``applypriority.async.bulk.global.bulk_group.L2::evict_normal``
over its W slice (demote when done), so no line stays pinned for the next launch.
Sweep: W = 0.25 .. 1.0 x L2.
"""

from __future__ import annotations

import sys

from common import device_info, emit, from_source, compile_kernel
from b4_util import device_time, l2_flush

CH = 16384  # bytes per chunk
CHF = CH // 4
STAGES = 8


def kernel(variant: str, grid: int, nw: int, na: int, rounds: int, w_elems: int, a_elems: int):
    el_load = "el_load" in variant
    ef = variant.endswith("ef") or variant == "ef_stream"
    el_pf = "el_prefetch" in variant
    per = nw + na
    total = rounds * per
    wl = (f'T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"]'
          f'(st.ptr_to([s, 0]), w.ptr_to([(cta * {nw} + k) * {CHF}]), T.uint32({CH}), bar.ptr_to([s]), pol_w[0])'
          if el_load else
          f'T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"]'
          f'(st.ptr_to([s, 0]), w.ptr_to([(cta * {nw} + k) * {CHF}]), T.uint32({CH}), bar.ptr_to([s]))')
    aoff = f"((rd * {grid} + cta) * {na} + (k - {nw})) * {CHF}"
    al = (f'T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"]'
          f'(st.ptr_to([s, 0]), a.ptr_to([{aoff}]), T.uint32({CH}), bar.ptr_to([s]), pol_a[0])'
          if ef else
          f'T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"]'
          f'(st.ptr_to([s, 0]), a.ptr_to([{aoff}]), T.uint32({CH}), bar.ptr_to([s]))')

    def issue(q: str, ind: int) -> str:
        pad = " " * ind
        return "\n".join(pad + ln for ln in [
            f"s = ({q}) % {STAGES}",
            f"rd = ({q}) // {per}",
            f"k = ({q}) % {per}",
            f"T.ptx.mbarrier.arrive.expect_tx.shared.b64(bar.ptr_to([s]), {CH})",
            f"if k < {nw}:",
            f"    {wl}",
            "else:",
            f"    {al}",
        ])

    prefetch = ""
    if el_pf:
        prefetch = f"""
        for k in T.serial({nw}):
            T.ptx["cp.async.bulk.prefetch.L2.global.L2::evict_last"](w.ptr_to([(cta * {nw} + k) * {CHF}]), T.uint32({CH}))"""
    demote = ""
    if el_pf or el_load:
        demote = f"""
    if lane == 0:
        for k in T.serial({nw}):
            T.ptx["applypriority.async.bulk.global.bulk_group.L2::evict_normal"](w.ptr_to([(cta * {nw} + k) * {CHF}]), T.uint32({CH}))
        T.ptx.cp.async_.bulk.commit_group()
        T.ptx.cp.async_.bulk.wait_group(0)"""
    src = f"""
@T.function
def l2prio(w: T.Tensor(({w_elems},), "float32"), a: T.Tensor(({a_elems},), "float32"),
           chk: T.Tensor(({grid}, 32), "float32"), tbuf: T.Tensor(({grid}, 2), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block=32))
    cta = T.cuda.block_idx("x")
    lane = T.cuda.lane_id()
    if lane == 0:
        tbuf[cta, 0] = T.cast(T.cuda.mov_sreg(64, "globaltimer"), "int64")
    st = T.alloc_shared(({STAGES}, {CHF}), "float32", align=128)
    bar = T.alloc_shared(({STAGES},), "uint64", align=8)
    pol_w = T.alloc_local((1,), "uint64")
    pol_a = T.alloc_local((1,), "uint64")
    acc = T.alloc_local((1,), "float32")
    acc[0] = T.float32(0)
    if lane == 0:
        T.ptx["createpolicy.fractional.L2::evict_last.b64"](pol_w[0])
        T.ptx["createpolicy.fractional.L2::evict_first.b64"](pol_a[0])
        for i in T.serial({STAGES}):
            T.ptx.mbarrier.init.shared.b64(bar.ptr_to([i]), 1)
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.warp_sync()
    if lane == 0:{prefetch if prefetch else chr(10) + "        T.evaluate(0)"}
        for q0 in T.serial({STAGES}):
{issue("q0", 12)}
    for q in T.serial({total}):
        sc = q % {STAGES}
        T.cuda.mbarrier_wait(bar.ptr_to([sc]), (q // {STAGES}) % 2)
        acc[0] = acc[0] + st[sc, lane]
        T.ptx.fence.proxy.async_.shared__cta()
        T.cuda.warp_sync()
        if lane == 0:
            if q + {STAGES} < {total}:
{issue(f"q + {STAGES}", 16)}
    chk[cta, lane] = acc[0]{demote}
    if lane == 0:
        tbuf[cta, 1] = T.cast(T.cuda.mov_sreg(64, "globaltimer"), "int64")
"""
    return from_source(src)


VARIANTS = ["none", "ef_stream", "el_load", "el_prefetch", "el_load+ef", "el_prefetch+ef"]


def main():
    import torch

    info = device_info()
    emit({"device_info": info})
    persist = 0
    if "--persist" in sys.argv:
        # evict_last lines are capped by the persisting-L2 set-aside, which
        # defaults to 0; raise it to the device maximum.
        from cuda.bindings import runtime as rt

        torch.zeros(1, device="cuda")
        mx = rt.cudaDeviceGetAttribute(rt.cudaDeviceAttr.cudaDevAttrMaxPersistingL2CacheSize, 0)[1]
        err = rt.cudaDeviceSetLimit(rt.cudaLimit.cudaLimitPersistingL2CacheSize, mx)[0]
        persist = rt.cudaDeviceGetLimit(rt.cudaLimit.cudaLimitPersistingL2CacheSize)[1]
        emit({"persisting_l2_max": mx, "set": str(err), "persisting_l2_now": persist})
    grid = info["sms"]
    l2 = info["l2_bytes"]
    rounds = 6
    na = max(1, round(l2 / (CH * grid)))  # one L2 worth of fresh activations per round
    a_elems = rounds * grid * na * CHF
    torch.manual_seed(0)
    a = torch.randint(-4, 5, (a_elems,), device="cuda").float()
    fracs = [float(x.split("=")[1]) for x in sys.argv if x.startswith("--fracs=")]
    fracs = [float(v) for v in fracs[0:1]] if fracs else [0.25, 0.5, 0.75, 1.0]
    for frac in fracs:
        nw = max(1, round(frac * l2 / (CH * grid)))
        w_elems = grid * nw * CHF
        w = torch.randint(-4, 5, (w_elems,), device="cuda").float()
        ref = (w.view(grid, nw, CHF)[:, :, :32].sum(1) * rounds
               + a.view(rounds, grid, na, CHF)[:, :, :, :32].sum((0, 2)))
        for v in VARIANTS:
            try:
                fn = compile_kernel(kernel(v, grid, nw, na, rounds, w_elems, a_elems))
            except Exception as e:  # noqa: BLE001
                emit({"feature": "l2_priority", "variant": v, "error": str(e)[-800:]})
                continue
            chk = torch.zeros((grid, 32), device="cuda")
            tbuf = torch.zeros((grid, 2), dtype=torch.int64, device="cuda")
            args = [w, a, chk, tbuf]
            l2_flush()
            fn(*args)
            torch.cuda.synchronize()
            ok = bool(torch.equal(chk, ref))
            if "--once" in sys.argv:  # for ncu: one launch per variant
                emit({"feature": "l2_priority", "variant": v, "persist_MB": round(persist / 2**20, 1), "w_frac_l2": frac, "correct": ok})
                continue
            runs = [device_time(fn, args, tbuf, n=10, warmup=2, flush=l2_flush) for _ in range(2)]
            us = sorted(r["dev_us"] for r in runs)[0]
            wbytes = w_elems * 4
            abytes = a_elems * 4
            moved = rounds * wbytes + abytes
            emit({"feature": "l2_priority", "variant": v, "persist_MB": round(persist / 2**20, 1), "w_frac_l2": frac, "w_MB": round(wbytes / 2**20, 1),
                  "stream_MB_per_round": round(abytes / rounds / 2**20, 1), "rounds": rounds,
                  "correct": ok, "dev_us": us, "dev_us_runs": [r["dev_us"] for r in runs],
                  "dev_us_minmax": [min(r["dev_us_min"] for r in runs), max(r["dev_us_max"] for r in runs)],
                  "delivered_GBps": round(moved / (us * 1e3), 1),
                  # if W stayed in L2 after round 0, HBM bytes = W + stream
                  "ideal_hbm_GBps_if_w_resident": round((wbytes + abytes) / (us * 1e3), 1)})
        del w
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
