"""ISA sync: IKET cross-check, side by side with clock64, of sections 1-4 of results_isa_sync.md.

Each measurement is one TVMScript kernel (1 CTA, lane 0 works): for rep in 0..2 {
  tok = prof.range_start(name); t0 = clock64; v = func_call(<timed loop, asm volatile CUDA>); res[rep] = clock64 - t0;
  prof.range_end(tok) }
so the IKET range and the clock64 pair bracket exactly the same loop. The loops are the same as in
isa_sync_{fence,bulkwait,validity,locality}.py (fence lat_s chain; K bulk stores + wait; copy + wait + report
poll; pointer chase). Per-op = (range duration) / iterations. Calibration rows: 'empty' (no loop body) for
both timers. IKET timestamps are %globaltimer ns (32 ns granularity), so loops are long (>= 20 us).
Run with bench_run_iket.sh (cutlass-dsl 4.8.1 run-iket). Usage: python isa_sync_iket.py [out_dir]
"""
import glob
import json
import os
import sys

import numpy as np

import tvm_tirx
from tvm_tirx.backend.cuda import iket
from tvm_tirx.backend.cuda.iket import IketProfiler
from tvm_tirx.script import tirx as T

from isa_sync_fence import FENCES

FENCE_NAMES = ["none", "proxy_async_cta", "async_rel_cta", "async_rdrel", "proxy_async", "alias_acq_sys",
               "alias_rdrel_sys", "proxy_alias", "alias_rel_sys"]

COMMON = r"""
#ifndef ISA_SYNC_COMMON
#define ISA_SYNC_COMMON
__device__ __forceinline__ unsigned isa_s32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
#endif
"""


def fence_src(name):
    return COMMON + ("__device__ __forceinline__ unsigned f_%s(void* p, int iters) {"
                     " unsigned a = isa_s32(p), v = 0;"
                     " for (int i = 0; i < iters; ++i) {"
                     ' asm volatile("ld.volatile.shared.u32 %%0, [%%1];" : "=r"(v) : "r"(a) : "memory");'
                     ' asm volatile("st.volatile.shared.u32 [%%0], %%1;" :: "r"(a), "r"(v + 1) : "memory");'
                     ' asm volatile("%s" ::: "memory"); }'
                     " return v; }") % (name, FENCES[name])


WAITS = {"plain": "cp.async.bulk.wait_group 0;", "read": "cp.async.bulk.wait_group.read 0;",
         "restrict": "cp.async.bulk.wait_group.sync_restrict::proxy::async 0;"}


def bw_src(fn, wait, S, K):
    return COMMON + ("__device__ __forceinline__ unsigned %s(void* sm, void* dst, int iters) {"
                     " unsigned sb = isa_s32(sm); char* d = (char*)dst;"
                     " for (int i = 0; i < iters; ++i) { for (int k = 0; k < %d; ++k) {"
                     ' asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%%0], [%%1], %d;" :: "l"(d + k * %d), "r"(sb + k * %d) : "memory");'
                     ' asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }'
                     ' asm volatile("%s" ::: "memory"); }'
                     ' asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");'
                     " return ((unsigned*)sm)[0]; }") % (fn, K, S, S, S, WAITS[wait])


REP = ".mbarrier::report::validity::per_16bytes::80000000"


def val_src(fn, v, S):
    # v: 0 = SM100 copy + test_wait.parity; 1 = report + test_wait.parity.phase_type::primary;
    #    2 = report read by try_wait.parity.phase_type::primary in the spin
    init = "mbarrier.init.layout::v1.shared::cta.b64" if v else "mbarrier.init.shared::cta.b64"
    rep = REP if v else ""
    if v == 2:
        wait = ('asm volatile("{ .reg .pred p, q; W%=: mbarrier.try_wait.parity.phase_type::primary.shared::cta.b64 p|q, [%1], %2;'
                ' @!p bra W%=; selp.u32 %0, 1, 0, q; }" : "=r"(r) : "r"(b), "r"(ph) : "memory");')
    else:
        wait = ('asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W%=; }"'
                ' :: "r"(b), "r"(ph) : "memory");')
        if v == 1:
            wait += ('asm volatile("{ .reg .pred p, q; mbarrier.test_wait.parity.phase_type::primary.shared::cta.b64 p|q, [%1], %2;'
                     ' selp.u32 %0, 1, 0, q; }" : "=r"(r) : "r"(b), "r"(ph) : "memory");')
        else:
            wait += ('asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;'
                     ' selp.u32 %0, 1, 0, p; }" : "=r"(r) : "r"(b), "r"(ph) : "memory");')
    return COMMON + ("__device__ __forceinline__ unsigned %s(void* sm, void* bar, void* src, int iters, int first) {"
                     " unsigned sb = isa_s32(sm), b = isa_s32(bar), r = 0, acc = 0; unsigned ph = 0;"
                     ' if (first) asm volatile("%s [%%0], 1;" :: "r"(b) : "memory");'
                     ' asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");'
                     " ph = ((unsigned*)bar)[2];"
                     " for (int i = 0; i < iters; ++i) {"
                     ' asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%%0], %d;" :: "r"(b) : "memory");'
                     ' asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes%s [%%0], [%%1], %d, [%%2];"'
                     ' :: "r"(sb), "l"(src), "r"(b) : "memory");'
                     " %s acc += r; ph ^= 1; }"
                     " ((unsigned*)bar)[2] = ph;"
                     " return acc; }") % (fn, init, S, rep, S, wait)


def chase_src(fn):
    return COMMON + ("__device__ __forceinline__ unsigned %s(void* b0, void* b1, void* bd, int mode, int n, void* st) {"
                     " unsigned d; asm volatile(\"mov.u32 %%0, %%%%locality_domain_id;\" : \"=r\"(d));"
                     " const unsigned* own = (const unsigned*)(d ? b1 : b0); const unsigned* oth = (const unsigned*)(d ? b0 : b1);"
                     " const unsigned* buf = mode == 0 ? own : (mode == 1 ? oth : (const unsigned*)bd);"
                     " unsigned idx = ((unsigned*)st)[0];"
                     " for (int i = 0; i < n; ++i) asm volatile(\"ld.global.cg.u32 %%0, [%%1];\" : \"=r\"(idx) : \"l\"(buf + idx) : \"memory\");"
                     " ((unsigned*)st)[0] = idx; ((unsigned*)st)[1] = d;"
                     " return idx; }") % fn


def kernel(prof, name, call, extra_params="", smem_words=64):
    src = f"""
@T.function
def k(res: T.Tensor((8,), "int64"){extra_params}):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    tid = T.cuda.thread_idx("x")
    sm = T.alloc_shared(({smem_words},), "uint32", align=128)
    bar = T.alloc_shared((4,), "uint32", align=8)
    t0 = T.alloc_local((1,), "int64")
    v = T.alloc_local((1,), "uint32")
    tok = T.alloc_local((1,), "uint32")
    if tid == 0:
        for j in T.serial({smem_words}):
            sm[j] = T.uint32(j)
        bar[2] = T.uint32(0)
        for rep in T.serial(3):
            tok[0] = prof.range_start("{name}")
            t0[0] = T.cuda.mov_sreg(64, "clock64")
            v[0] = {call}
            res[rep] = T.cuda.mov_sreg(64, "clock64") - t0[0]
            prof.range_end(tok[0])
        res[4] = T.int64(v[0])
"""
    return src


def build(prof, target, src, extra):
    f = tvm_tirx.script.from_source(src, extra_vars={"T": T, "prof": prof, **extra})
    return prof.compile(f, target)


LOG = os.environ.get("ISA_SYNC_IKET_LOG", "/root-vol/rubin-harness/iket_out/sync_clock64.jsonl")


def emit(d):
    line = json.dumps({"bench": "isa_sync_iket", "pid": os.getpid(), **d})
    print(line, flush=True)
    try:
        with open(LOG, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass


def main():
    import torch

    prof = IketProfiler()
    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_107a"})
    res = torch.zeros(8, dtype=torch.int64, device="cuda")

    def go(ex, *args):
        res.zero_()
        ex(res, *args)
        torch.cuda.synchronize()
        return res.cpu().numpy().copy()

    # 0. calibration: empty range (func returns immediately)
    src = kernel(prof, "empty", 'T.cuda.func_call("f_none", sm.ptr_to([0]), 0, DEV, ty="uint32")')
    r = go(build(prof, target, src, {"DEV": fence_src("none")}))
    emit({"part": "empty", "name": "empty", "iters": 1, "clock64_cyc": r[:3].tolist(), "ok": True})
    # 1. fences
    for n in FENCE_NAMES:
        it = 200 if n in ("proxy_alias", "alias_rel_sys") else 2000
        src = kernel(prof, f"fence_{n}", f'T.cuda.func_call("f_{n}", sm.ptr_to([0]), {it}, DEV, ty="uint32")')
        r = go(build(prof, target, src, {"DEV": fence_src(n)}))
        # sm[0] starts at 0; the chain returns the last loaded value = 3*it - 1
        emit({"part": "fence", "name": f"fence_{n}", "iters": it, "clock64_cyc": r[:3].tolist(),
              "ok": int(r[4]) == 3 * it - 1})
    # 2. bulk wait
    dst = torch.zeros(262144, dtype=torch.int32, device="cuda")
    for S, K in ((256, 1), (1024, 4), (4096, 1), (4096, 8)):
        for w in WAITS:
            fn = f"bw_{w}_{S}_{K}"
            it = 200
            src = kernel(prof, fn, f'T.cuda.func_call("{fn}", sm.ptr_to([0]), dst.ptr_to([0]), {it}, DEV, ty="uint32")',
                         ', dst: T.Tensor((262144,), "int32")', smem_words=8192)
            r = go(build(prof, target, src, {"DEV": bw_src(fn, w, S, K)}), dst)
            ok = bool((dst[: S // 4].cpu().numpy() == np.arange(S // 4)).all())
            emit({"part": "bulkwait", "name": fn, "iters": it, "clock64_cyc": r[:3].tolist(), "ok": ok})
    # 3. validity report polls
    srcbuf = torch.arange(1024, dtype=torch.int32, device="cuda") + 0x3F800000
    for S in (16, 256, 4096):
        for v in (0, 1, 2):
            fn = f"val{v}_{S}"
            it = 200
            src = kernel(prof, fn, f'T.cuda.func_call("{fn}", sm.ptr_to([0]), bar.ptr_to([0]), srcb.ptr_to([0]), {it}, rep == 0, DEV, ty="uint32")',
                         ', srcb: T.Tensor((1024,), "int32")', smem_words=1024)
            r = go(build(prof, target, src, {"DEV": val_src(fn, v, S)}), srcbuf)
            emit({"part": "validity", "name": fn, "iters": it, "clock64_cyc": r[:3].tolist(),
                  "report_sum": int(r[4]), "ok": (v == 0 and int(r[4]) == it) or (v > 0 and int(r[4]) == 0)})
    # 4. pointer chase (L2 1 MB warm / HBM 1 GB cold), own / other / default memory
    from b6_locality import _Dev, alloc_domain
    bufs = []
    for d in (0, 1):
        ptr, size, _ = alloc_domain(1 << 30, d)
        bufs.append(torch.as_tensor(_Dev(ptr, 1 << 30), device="cuda"))
    bufs.append(torch.empty((1 << 30) // 4, dtype=torch.int32, device="cuda"))
    st = torch.zeros(4, dtype=torch.int32, device="cuda")
    for tag, nbytes in (("L2_1MB", 1 << 20), ("HBM_1GB", 1 << 30)):
        nl = nbytes // 128
        perm = torch.randperm(nl, generator=torch.Generator().manual_seed(1))
        nxt = torch.empty(nl, dtype=torch.int64)
        nxt[perm] = torch.roll(perm, -1)
        nw = (nxt * 32).to(torch.int32).cuda()
        for b in bufs:
            b.view(-1, 32)[:nl, 0] = nw
        torch.cuda.synchronize()
        n = 4096
        for mode, mn in ((0, "own"), (1, "other"), (2, "default")):
            fn = f"chase_{tag}_{mn}"
            src = kernel(prof, fn, f'T.cuda.func_call("chase", b0.ptr_to([0]), b1.ptr_to([0]), bd.ptr_to([0]), {mode}, {n}, st.ptr_to([0]), DEV, ty="uint32")',
                         ', b0: T.Tensor((268435456,), "int32"), b1: T.Tensor((268435456,), "int32"), bd: T.Tensor((268435456,), "int32"), st: T.Tensor((4,), "int32")')
            ex = build(prof, target, src, {"DEV": chase_src("chase")})
            st.zero_()
            if tag.startswith("L2"):   # warm: one full lap
                st[0] = 0
                for _ in range(nl // n):
                    go(ex, bufs[0], bufs[1], bufs[2], st)
            st.zero_()
            r = go(ex, bufs[0], bufs[1], bufs[2], st)
            idx = int(st[0])
            pos = int(np.where(perm.numpy() == 0)[0][0])
            ok = idx == int(perm[(pos + 3 * n) % nl]) * 32
            emit({"part": "chase", "name": fn, "iters": n, "clock64_cyc": r[:3].tolist(), "sm_domain": int(st[1]), "ok": ok})


def parse(out_dir):
    files = glob.glob(os.path.join(out_dir, "**", "*.json"), recursive=True)
    emit({"trace_files": files})
    durs = {}

    def walk(x, launch_name=None):
        if isinstance(x, dict):
            if "startTs" in x and "endTs" in x:
                nm = x.get("name") or x.get("label") or x.get("rangeName") or str({k: v for k, v in x.items() if isinstance(v, str)})
                durs.setdefault(nm, []).append(x["endTs"] - x["startTs"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for f in files:
        with open(f) as fh:
            data = json.load(fh)
        if isinstance(data, dict) and "launches" in data and data["launches"]:
            l0 = data["launches"][0]
            emit({"launch_keys": list(l0)[:30], "range0": (l0.get("ranges") or [None])[0]})
        walk(data)
    for nm, v in durs.items():
        emit({"part": "iket_range", "name": nm, "ns": v})


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "/root-vol/rubin-harness/iket_out/sync"
    if "--compile-only" in sys.argv:
        prof = IketProfiler()
        target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_107a"})
        for src, dev in ((kernel(prof, "x", 'T.cuda.func_call("chase", b0.ptr_to([0]), b1.ptr_to([0]), bd.ptr_to([0]), 0, 4096, st.ptr_to([0]), DEV, ty="uint32")',
                                 ', b0: T.Tensor((268435456,), "int32"), b1: T.Tensor((268435456,), "int32"), bd: T.Tensor((268435456,), "int32"), st: T.Tensor((4,), "int32")'), chase_src("chase")),
                         (kernel(prof, "y", 'T.cuda.func_call("val1_16", sm.ptr_to([0]), bar.ptr_to([0]), srcb.ptr_to([0]), 200, rep == 0, DEV, ty="uint32")',
                                 ', srcb: T.Tensor((1024,), "int32")', 1024), val_src("val1_16", 1, 16)),
                         (kernel(prof, "z", 'T.cuda.func_call("bw_read_256_1", sm.ptr_to([0]), dst.ptr_to([0]), 200, DEV, ty="uint32")',
                                 ', dst: T.Tensor((262144,), "int32")', 8192), bw_src("bw_read_256_1", "read", 256, 1))):
            build(prof, target, src, {"DEV": dev})
        print("compiled")
        sys.exit(0)
    if "--no-iket" in sys.argv:
        main()
        sys.exit(0)
    res = iket.run(main, output_dir=out, postprocess="json", clobber=True)
    parse(out)
