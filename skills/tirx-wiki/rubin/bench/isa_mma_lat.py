"""ISA round (agent mma): per-instruction cost of tcgen05.mma variants and commit arrival latency.

One kernel per config, 128 threads per CTA, grid = 1 (single CTA) or #SMs (one CTA per SM).
Shared memory is filled with "all ones" operands (f16 1.0, e4m3 1.0, S1Z4M11 +1, LUT indices 0 with
an all-1.0 codebook), so every accumulator element must equal K x (#MMAs into it): a cheap exact
correctness check that proves the MMAs ran. The operand layout (32B swizzle for 32-byte K rows,
64B swizzle for 64-byte K rows) is the one verified in b2_collector_b.py / b2_lut_b.py.

Warp 1 lane 0 issues all MMAs, and measures with clock64:

1. throughput: ITERS x R MMAs, cycling over R A sub-tiles against one B (collector::b
   fill/use/lastuse optional), NACC accumulators; cyc/MMA = (issue start -> commit wait) / #MMA.
2. latency, REPS times (pipe idle at the start of each rep):
       t0 = clock64; issue NM MMAs (same accumulator, A sub-tile r % R); t1 = clock64
       commits (order "P": plain only; "PR": plain then sync_restrict::...::mma::a; "RP": reverse)
       poll both mbarriers with mbarrier.test_wait.parity in one tight loop, clock64 at each flip.
   Reported: issue = t1 - t0, plain = t_flip(plain) - t1, restrict = t_flip(restrict) - t1,
   single-MMA latency = t_flip(plain) - t0 at NM = 1. Poll-loop resolution = cycles per poll iteration.
"""

from __future__ import annotations

import argparse
import statistics

from common import compile_kernel, device_info, emit, from_source

M = 128
COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
RESTRICT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.sync_restrict::shared::read::mma::a.shared::cluster.b64"

# kind -> (ptx kind suffix, K per MMA, bytes per K row of A, bytes per K row of B as stored, B bytes read per row,
#          fill word for A, fill word for B, integer accum)
KINDS = {
    "f16": ("f16", 16, 32, 32, 32, 0x3C003C00, 0x3C003C00, False),
    "ti16": ("ti16", 16, 32, 32, 32, 0x00010001, 0x00010001, True),
    "f8k32": ("f8f6f4", 32, 32, 32, 32, 0x38383838, 0x38383838, False),
    "f8k64": ("f8f6f4", 64, 64, 64, 64, 0x38383838, 0x38383838, False),
    "lut": ("f8f6f4.decompress::lut::b", 64, 64, 64, 24, 0x38383838, 0x00000000, False),
}

POLL_SRC = (
    "__device__ __forceinline__ void isa_poll1(void* bp, unsigned reps, void* out) {"
    " unsigned a = (unsigned)__cvta_generic_to_shared(bp); long long* o = (long long*)out;"
    " for (unsigned rep = 0; rep < reps; ++rep) { unsigned par = rep & 1u; long long n = 0, t; unsigned r;"
    "  do { ++n; asm volatile(\"{ .reg .pred p; mbarrier.WAITOP.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\""
    " : \"=r\"(r) : \"r\"(a), \"r\"(par) : \"memory\");"
    "   asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t)); } while (!r);"
    "  o[rep * 7] = t; o[rep * 7 + 1] = n; } }"
)
SPIN_SRC = (
    "__device__ __forceinline__ void isa_spin(unsigned cyc) {"
    " long long t0, t; asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t0));"
    " do { asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(t)); } while (t - t0 < cyc); }"
)


def idesc(kind, n):
    base = ((n >> 3) << 17) | ((M >> 4) << 24)
    if kind == "ti16":
        return base | (2 << 4) | (3 << 7) | (3 << 10)
    d = base | (1 << 4)
    if kind in ("f8k64", "lut"):
        d |= 1 << 29  # dense K=64 (sm_107)
    return d


def geometry(kind, n, reuse):
    _, k, arow, brow, _, _, _, _ = KINDS[kind]
    a_tile = M * arow
    return k, a_tile, reuse * a_tile, n * brow


def build(grid, kind, n, a_src, reuse, iters, collector, nm, order, reps, waitop="try_wait", iket=False):
    ptxk, k, arow, brow, _, wa, wb, _ = KINDS[kind]
    _, a_tile, a_bytes, b_bytes = geometry(kind, n, reuse)
    nacc = max(1, min(reuse, 256 // n))
    a_cols = 8 * reuse if a_src == "ts" else 0
    a_base = nacc * n
    lut_col = a_base + a_cols
    assert lut_col + 8 <= 512
    P = (lambda x: x) if iket else (lambda x: "T.evaluate(0)")
    waitr = "            T.cuda.mbarrier_wait(bars.ptr_to([2]), rep % 2)" if order != "P" else ""
    sw = (1, 16) if arow == 32 else (0, 32)
    swz = 1 if arow == 32 else 2
    mma = f"tcgen05.mma.cta_group::1.kind::{ptxk}"
    idv = idesc(kind, n)
    lutarg = f"tmem[0] + T.uint32({lut_col}), " if kind == "lut" else ""

    def one(r, acc, enable, q=""):
        a_arg = f"tmem[0] + T.uint32({a_base + 8 * r})" if a_src == "ts" else f"desc_a{r}"
        return (f'T.ptx["{mma}{q}"](tmem[0] + T.uint32({acc * n}), {a_arg}, desc_b, {lutarg}T.uint32({idv}), '
                f"T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0), T.ptx.pred({enable}))")

    def coll(r, cnt):
        if not collector or cnt < 2:
            return ""
        return ".collector::a::discard.collector::b::" + ("fill" if r == 0 else ("lastuse" if r == cnt - 1 else "use"))

    tput = "\n".join("            " + one(r, r % nacc, "it > 0" if r < nacc else "T.uint32(1)", coll(r, reuse))
                     for r in range(reuse))
    lat = "            T.evaluate(0)" if nm == 0 else "\n".join("            " + one(r % reuse, 0, "T.uint32(1)", coll(r, nm)) for r in range(nm))
    if order == "P":
        commits = f'            T.ptx["{COMMIT}"](bars.ptr_to([1]))'
        pollb = "bars.ptr_to([1])"
    elif order == "PR":
        commits = f'            T.ptx["{COMMIT}"](bars.ptr_to([1]))\n            T.ptx["{RESTRICT}"](bars.ptr_to([2]))'
        pollb = "bars.ptr_to([2])"
    else:
        commits = f'            T.ptx["{RESTRICT}"](bars.ptr_to([2]))\n            T.ptx["{COMMIT}"](bars.ptr_to([1]))'
        pollb = "bars.ptr_to([2])"
    decls = "\n".join(f"    desc_a{r}: T.uint64" for r in range(reuse))
    enc = "\n".join(
        f"        T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_a{r}), sm.ptr_to([{r * a_tile // 4}]), ldo={sw[0]}, sdo={sw[1]}, swizzle={swz})"
        for r in range(reuse))
    setup = []
    if a_src == "ts":
        setup += [f'        T.ptx["tcgen05.cp.cta_group::1.128x256b"](tmem[0] + T.uint32({a_base + 8 * r}), desc_a{r})'
                  for r in range(reuse)]
    if kind == "lut":
        setup += [f"        T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_lut), sm.ptr_to([{(a_bytes + b_bytes) // 4}]), ldo=0, sdo=8, swizzle=0)",
                  f'        T.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](tmem[0] + T.uint32({lut_col}), desc_lut)']
    if setup:
        setup += [f'        T.ptx["{COMMIT}"](bars.ptr_to([3]))', "        T.cuda.mbarrier_wait(bars.ptr_to([3]), 0)"]
    setup_s = "\n".join(setup) or "        pass"
    words = (a_bytes + b_bytes + 512) // 4
    src = f"""
@T.function
def isa_mma(d: T.Tensor(({nacc}, {M}, {n}), "float32"), cyc: T.Tensor(({grid},), "int64"),
            res: T.Tensor(({grid}, {reps}, 7), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block=128))
    cta = T.cuda.block_idx("x")
    tid = T.cuda.thread_idx("x")
    warp = T.cuda.warp_in_warpgroup()
    lane = T.cuda.lane_id()
    sm = T.alloc_shared(({words},), "uint32", align=1024)
    bars = T.alloc_shared((5,), "uint64")
    tmem = T.alloc_shared((1,), "uint32")
    regs = T.alloc_local((32,), "float32")
    t0 = T.alloc_local((1,), "int64")
    t1 = T.alloc_local((1,), "int64")
    desc_b: T.uint64
    desc_lut: T.uint64
{decls}
    for i in T.serial({(words + 127) // 128}):
        w = i * 128 + tid
        if w < {words}:
            if w < {a_bytes // 4}:
                sm[w] = T.uint32({wa})
            elif w < {(a_bytes + b_bytes) // 4}:
                sm[w] = T.uint32({wb})
            else:
                sm[w] = T.uint32(0x38383838)
    if warp == 0:
        T.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](tmem.ptr_to([0]), 512)
        if lane == 0:
            for j in T.serial(5):
                T.ptx.mbarrier.init.shared.b64(bars.ptr_to([j]), 1)
        T.ptx.tcgen05.fence__before_thread_sync()
    T.ptx.fence.proxy.async_.shared__cta()
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    T.ptx.tcgen05.fence__after_thread_sync()

    if warp == 1 and lane == 0:
{enc}
        T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_b), sm.ptr_to([{a_bytes // 4}]), ldo={sw[0]}, sdo={sw[1]}, swizzle={swz})
{setup_s}
        {P('T.evaluate(T.cuda.iket.range_push("empty"))')}
        {P('T.evaluate(T.cuda.iket.range_pop())')}
        {P('T.evaluate(T.cuda.iket.range_push("clk2"))')}
        t0[0] = T.cuda.clock64()
        t1[0] = T.cuda.clock64()
        {P('T.evaluate(T.cuda.iket.range_pop())')}
        res[cta, 0, 6] = t1[0] - t0[0]
        {P('T.evaluate(T.cuda.iket.range_push("tput"))')}
        t0[0] = T.cuda.clock64()
        for it in T.serial({iters}):
{tput}
        T.ptx["{COMMIT}"](bars.ptr_to([0]))
        T.cuda.mbarrier_wait(bars.ptr_to([0]), 0)
        cyc[cta] = T.cuda.clock64() - t0[0]
        {P('T.evaluate(T.cuda.iket.range_pop())')}
        for rep in T.serial({reps}):
            {P('T.evaluate(T.cuda.iket.range_push("lat"))')}
            t0[0] = T.cuda.clock64()
{lat}
            t1[0] = T.cuda.clock64()
            res[cta, rep, 0] = t0[0]
            res[cta, rep, 1] = t1[0]
{commits}
            T.cuda.mbarrier_wait(bars.ptr_to([1]), rep % 2)
            {P('T.evaluate(T.cuda.iket.range_pop())')}
{waitr}
            T.evaluate(T.cuda.func_call("isa_spin", T.Cast("uint32", 1000 + (rep * 37) % 128), {SPIN_SRC!r}))
        T.ptx["{COMMIT}"](bars.ptr_to([4]))
    elif warp == 2 and lane == 0:
        T.evaluate(T.cuda.func_call("isa_poll1", bars.ptr_to([1]), T.uint32({reps}), res.ptr_to([cta, 0, 2]), {POLL_SRC.replace("WAITOP", waitop)!r}))
    elif warp == 3 and lane == 0 and {int(order != "P")} == 1:
        T.evaluate(T.cuda.func_call("isa_poll1", bars.ptr_to([2]), T.uint32({reps}), res.ptr_to([cta, 0, 4]), {POLL_SRC.replace("WAITOP", waitop)!r}))

    T.cuda.mbarrier_wait(bars.ptr_to([4]), 0)
    T.ptx.tcgen05.fence__after_thread_sync()
    if cta == 0:
        for j in T.serial({nacc}):
            for c in T.serial({n // 32}):
                T.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                    *[regs[i] for i in range(32)], tmem[0] + T.uint32(warp * 32 << 16) + T.Cast("uint32", j * {n} + c * 32))
                T.ptx.tcgen05.wait__ld.sync.aligned()
                for i in T.unroll(32):
                    d[j, warp * 32 + lane, c * 32 + i] = regs[i]
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    if warp == 0:
        T.ptx.tcgen05.fence__after_thread_sync()
        T.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem[0], 512)
        T.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
"""
    return from_source(src), nacc


def expected(kind, n, reuse, iters, nm, reps, nacc):
    k = KINDS[kind][1]
    cnt = [0] * nacc
    for r in range(reuse):
        cnt[r % nacc] += iters
    cnt[0] += nm * reps
    if all(c == 0 for c in cnt):
        return cnt
    return [k * c for c in cnt]


def run(fn, kind, n, reuse, iters, nm, reps, grid, nacc, runs=2):
    """Returns per run: (correct, cyc per CTA, res[grid, reps-2, 5]) (first 2 reps = warm-up, dropped)."""
    import torch

    out = []
    exp = expected(kind, n, reuse, iters, nm, reps, nacc)
    for _ in range(runs):
        d = torch.full((nacc, M, n), float("nan"), device="cuda")
        cyc = torch.zeros(grid, dtype=torch.int64, device="cuda")
        res = torch.zeros(grid, reps, 7, dtype=torch.int64, device="cuda")
        fn(d, cyc, res)
        torch.cuda.synchronize()
        got = d.cpu().view(torch.int32).double() if KINDS[kind][7] else d.cpu().double()
        ok = all(bool((got[j] == exp[j]).all()) for j in range(nacc))
        r = res.cpu().double()
        npoll = r[:, 1:, 3]
        iter_cyc = (r[:, 1:, 2] - r[:, :-1, 2]) / npoll
        out.append((ok, cyc.cpu().double(), r[:, 2:, :], iter_cyc[:, 1:], [float(x) for x in got[0].unique()[:4]], exp,
                    float(r[0, 0, 6])))
    return out


def med(x):
    return round(statistics.fmean(x.flatten().tolist()), 1)  # mean: flip-to-observe offset is uniform in [0, poll interval)


def summarize(runs, order):
    rec = {}
    keys = {"issue": lambda r: r[..., 1] - r[..., 0],
            "plain_after_last_issue": lambda r: r[..., 2] - r[..., 1],
            "plain_from_first_issue": lambda r: r[..., 2] - r[..., 0],
            "plain_npoll": lambda r: r[..., 3]}
    if order != "P":
        keys["restrict_after_last_issue"] = lambda r: r[..., 4] - r[..., 1]
        keys["restrict_early_by"] = lambda r: r[..., 2] - r[..., 4]
        keys["restrict_npoll"] = lambda r: r[..., 5]
    for k, f in keys.items():
        rec[k] = [med(f(o[2])) for o in runs]
        rec[k + "_min"] = min(float(f(o[2]).min()) for o in runs)
        rec[k + "_max"] = max(float(f(o[2]).max()) for o in runs)
    rec["poll_iter_cyc"] = [med(o[3]) for o in runs]
    rec["clock64_pair_cyc"] = [o[6] for o in runs]
    if not all(o[0] for o in runs):
        rec["got_acc0"] = runs[0][4]
        rec["exp"] = runs[0][5]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="*", default=["f16", "ti16", "f8k32", "f8k64", "lut"])
    ap.add_argument("--ns", type=int, nargs="*", default=[64, 96, 128, 256])
    ap.add_argument("--asrc", nargs="*", default=["ss", "ts"])
    ap.add_argument("--reuse", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--collector", nargs="*", default=["0", "1"])
    ap.add_argument("--nms", type=int, nargs="*", default=[1])
    ap.add_argument("--orders", nargs="*", default=["P"])
    ap.add_argument("--grids", nargs="*", default=["1", "sms"])
    ap.add_argument("--mmas", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=34)
    ap.add_argument("--waitop", default="try_wait", choices=["try_wait", "test_wait"])
    ap.add_argument("--compile-only", action="store_true")
    args = ap.parse_args()
    info = {"sms": 1} if args.compile_only else device_info()
    emit({"bench": "isa_mma_lat", **info})
    for kind in args.kinds:
        for a_src in args.asrc:
            if a_src == "ts" and kind != "f16":
                continue
            for n in args.ns:
                for reuse in args.reuse:
                    for collector in [c == "1" for c in args.collector]:
                        if collector and (reuse < 2 and max(args.nms) < 2):
                            continue
                        for nm in args.nms:
                            for order in args.orders:
                                for gs in args.grids:
                                    grid = info["sms"] if gs == "sms" else int(gs)
                                    iters = max(1, args.mmas // reuse)
                                    rec = {"kind": kind, "a_src": a_src, "N": n, "K": KINDS[kind][1], "reuse": reuse,
                                           "collector_b": collector, "nm": nm, "order": order, "grid": grid, "waitop": args.waitop}
                                    try:
                                        prim, nacc = build(grid, kind, n, a_src, reuse, iters, collector, nm, order, args.reps, args.waitop)
                                        fn = compile_kernel(prim)
                                        if args.compile_only:
                                            rec["compiled"] = True
                                            emit(rec)
                                            continue
                                        runs = run(fn, kind, n, reuse, iters, nm, args.reps, grid, nacc)
                                        rec["correct"] = all(o[0] for o in runs)
                                        rec["cyc_per_mma"] = [round(float(o[1].median()) / (iters * reuse), 2) for o in runs]
                                        rec["cyc_per_mma_cta0"] = [round(float(o[1][0]) / (iters * reuse), 2) for o in runs]
                                        rec.update(summarize(runs, order))
                                    except Exception as e:  # noqa: BLE001
                                        rec["error"] = f"{type(e).__name__}: {str(e).strip().splitlines()[-1][:300]}"
                                    emit(rec)


if __name__ == "__main__":
    main()
