"""isa_move_iket: key rows of results_isa_move.md re-measured in TIRx with clock64 AND IKET side by side.

Every case is one TIRx kernel whose timed region is a single T.cuda.func_call to an inline-asm CUDA
device function that runs a LONG loop (iters >> 1, because IKET timestamps are %globaltimer ns in
32 ns steps). The region is bracketed by clock64 (inside the function, lane 0) and by an IKET range
(whole warp, outside the function; the function ends with __syncwarp so all lanes leave together).
iters = 0 is the calibration of both methods (empty region). Per-op = (total(iters) - total(0)) / iters.

Families:
  chase : pointer chase (L1 hit / L2 hit / HBM), 4096 hops, with ld.global, ld.global.nc,
          ld.global.proxy::readonly (uniform address) and (per-thread address)
  pf    : 256 trials of {prefetch line i; spin d cycles; load line i}, L2- or HBM-resident lines
  tma   : 64 rounds of {16 back-to-back 2 KB TMA loads; one wait}: plain / ovr_addr / ovr_dims / retarget
  arr   : cluster 8, 256 trials of {cluster barrier; CTA0 arrives on all 8 barriers; all wait; CTA7 acks CTA0}
usage: python isa_move_iket.py [families...]   (under bench_run_iket.sh; replays itself under run-iket)
       python isa_move_iket.py plain [families...]  (clock64 only, ordinary compile)
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

from common import from_source

OUT = Path(os.environ.get("IKET_OUT", "/root-vol/rubin-harness/iket_out/move/run"))
CLOCK_FILE = OUT.parent / (OUT.name + "_clock.jsonl")

HDR = r"""
#ifndef MV_HDR
#define MV_HDR
__device__ __forceinline__ unsigned long long mv_clk() { unsigned long long c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory"); return c; }
__device__ __forceinline__ unsigned mv_s(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mv_wait(unsigned b, unsigned ph) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(b), "r"(ph) : "memory");
}
#endif
"""

_ABBR = [("prefetch.L1::32B.valid_addr", "L1v32"), ("prefetch.global.", "pf"), ("readonly_perthread", "ro_t"),
         ("readonly_uniform", "ro_u"), ("fence_mapa8_relaxed", "fmapa8rlx"), ("mapa8_relaxed", "mapa8rlx"),
         ("mc32_release", "mc32rel"), ("mc32_relaxed", "mc32rlx"), ("local_arrive", "local"),
         ("ld.global.nc", "nc"), ("ld.global", "ld")]


def rname(case, iters):
    """IKET event names are limited to 32 bytes."""
    for a, b in _ABBR:
        case = case.replace(a, b)
    n = f"{case}_{iters}"
    assert len(n) <= 32, n
    return n


# ------------------------------------------------------------------ chase
LD = {
    "ld.global": 'asm volatile("ld.global.u64 %0, [%1];" : "=l"(p) : "l"(p) : "memory");',
    "ld.global.nc": 'asm volatile("ld.global.nc.u64 %0, [%1];" : "=l"(p) : "l"(p) : "memory");',
    "readonly_uniform": 'asm volatile("ld.global.u64.proxy::readonly %0, [%1];" : "=l"(p) : "l"(p) : "memory");',
    "readonly_perthread": 'asm volatile("ld.global.u64.proxy::readonly %0, [%1];" : "=l"(p) : "l"(p) : "memory");',
}


def chase_src(name, v):
    per_thread = "p += (unsigned long long)zz[threadIdx.x] * 4096ull;" if v == "readonly_perthread" else ""
    return HDR + f"""
__device__ __noinline__ void {name}(const unsigned long long* start, const int* zz, int warm, int iters, long long* out) {{
  unsigned long long p = start[0];
  {per_thread}
  for (int i = 0; i < warm; ++i) {{ {LD[v]} }}
  __syncwarp();
  unsigned long long t0 = mv_clk();
  #pragma unroll 8
  for (int i = 0; i < iters; ++i) {{ {LD[v]} }}
  unsigned long long w; asm volatile("add.u64 %0, %1, 0;" : "=l"(w) : "l"(p) : "memory");
  out[threadIdx.x * 4 + 0] = (long long)(mv_clk() - t0);
  out[threadIdx.x * 4 + 1] = (long long)w;
  __syncwarp();
}}
"""


def chase_kernel(case, v, warm, iters, n64):
    fn = "mv_" + case.replace(".", "_")
    return from_source(f"""
@T.function
def k(start: T.Tensor((1,), "uint64"), zz: T.Tensor((32,), "int32"), res: T.Tensor((32, 4), "int64"),
      buf: T.Tensor(({n64},), "uint64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    tok = T.alloc_local((1,), "uint32")
    tok[0] = T.cuda.iket.range_start("{rname(case, iters)}")
    T.evaluate(T.cuda.func_call("{fn}", start.ptr_to([0]), zz.ptr_to([0]), T.int32({warm}), T.int32({iters}),
                                res.ptr_to([0, 0]), {chase_src(fn, v)!r}))
    T.evaluate(T.cuda.iket.range_end(tok[0]))
""")


# ------------------------------------------------------------------ prefetch
PF = {
    "none": "",
    "prefetch.global.L1": 'asm volatile("prefetch.global.L1 [%0];" :: "l"(a) : "memory");',
    "prefetch.global.L2": 'asm volatile("prefetch.global.L2 [%0];" :: "l"(a) : "memory");',
    "prefetch.L1::32B.valid_addr": 'asm volatile("prefetch.global.L1::32B.valid_addr [%0];" :: "l"(a) : "memory");',
}


def pf_src(name, p, d):
    return HDR + f"""
__device__ __noinline__ void {name}(unsigned long long base, int iters, long long* out) {{
  unsigned long long v = 0, t0 = mv_clk();
  if (threadIdx.x == 0) {{
    for (int i = 0; i < iters; ++i) {{
      unsigned long long a;   // a = line i + v (v == 0); asm volatile so the add (which stalls until v
      // arrives, in-order issue) stays before the clock read that starts the spin
      asm volatile("add.u64 %0, %1, %2;" : "=l"(a) : "l"(base + (unsigned long long)i * 4096ull), "l"(v) : "memory");
      unsigned long long tp = mv_clk();
      {PF[p]}
      while (mv_clk() < tp + {d}) {{}}
      asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
    }}
    unsigned long long w; asm volatile("add.u64 %0, %1, 0;" : "=l"(w) : "l"(v) : "memory");
    out[0] = (long long)(mv_clk() - t0); out[1] = (long long)w;
  }}
  __syncwarp();
}}
"""


def pf_kernel(case, p, d, iters, n64, off):
    fn = "mv_" + case.replace(".", "_").replace(":", "_")
    return from_source(f"""
@T.function
def k(buf: T.Tensor(({n64},), "uint64"), res: T.Tensor((32, 4), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    tok = T.alloc_local((1,), "uint32")
    tok[0] = T.cuda.iket.range_start("{rname(case, iters)}")
    T.evaluate(T.cuda.func_call("{fn}", T.reinterpret(buf.ptr_to([{off}]), ty="uint64"), T.int32({iters}),
                                res.ptr_to([0, 0]), {pf_src(fn, p, d)!r}))
    T.evaluate(T.cuda.iket.range_end(tok[0]))
""")


# ------------------------------------------------------------------ TMA back-to-back
TILE = 512


def tma_src(name, v):
    issue = {
        "plain": 'asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" :: "r"(d), "l"(tm), "r"(0), "r"(j * 16), "r"(b) : "memory");',
        "ovr_addr": 'asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.override::global_address [%0], [%1, %2, {%3, %4}], [%5];" :: "r"(d), "l"(tm), "l"(X + j * 512), "r"(0), "r"(0), "r"(b) : "memory");',
        "ovr_dims": 'asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.override::global_address.override::global_dim_stride [%0], [%1, %2, {%3, %4}, {%5}, %6, {%7, %7}], [%8];" :: "r"(d), "l"(tm), "l"(X + j * 512), "h"((unsigned short)31), "h"((unsigned short)15), "r"(8), "h"((unsigned short)0), "r"(0), "r"(b) : "memory");',
        "retarget": 'asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" :: "r"(d), "l"(slot), "r"(0), "r"(0), "r"(b) : "memory");',
    }[v]
    pre = ""
    if v == "retarget":
        pre = """
      const unsigned char* slot = slots + k * 128;
      if (lane == 0) asm volatile("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%0], %1;" :: "r"(im), "l"(X + j * 512) : "memory");
      __syncwarp();
      asm volatile("tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [%0], [%1], 128;" :: "l"(slot), "r"(im) : "memory");
      if (lane == 0) asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"(slot) : "memory");"""
    return HDR + f"""
__device__ __noinline__ void {name}(unsigned long long tm, const float* X, unsigned char* slots, float* sbuf, unsigned* img, unsigned long long* bar,
                                    int iters, long long* out, float* check) {{
  int lane = threadIdx.x;
  img[lane] = ((const unsigned*)tm)[lane];
  if (lane == 0) {{ asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mv_s(bar))); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }}
  __syncwarp();
  unsigned im = mv_s(img), b = mv_s(bar), ph = 0;
  unsigned long long t0 = mv_clk();
  for (int r = 0; r < iters; ++r) {{
    if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(16 * {TILE} * 4) : "memory");
    __syncwarp();
    #pragma unroll
    for (int k = 0; k < 16; ++k) {{
      int j = (r + k) & 7;
      unsigned d = mv_s(sbuf + k * {TILE});
      {pre}
      if (lane == 0) {{ {issue} }}
    }}
    mv_wait(b, ph); ph ^= 1;
  }}
  if (lane == 0) out[0] = (long long)(mv_clk() - t0);
  for (int e = lane; e < 16 * {TILE}; e += 32) check[e] = sbuf[e];
  __syncwarp();
}}
"""


def tma_kernel(case, v, iters, nx):
    fn = "mv_" + case.replace(".", "_")
    return from_source(f"""
@T.function
def k(tm: T.Ptr(T.TensorMap), X: T.Tensor(({nx},), "float32"), slots: T.Tensor((2048,), "uint8"),
      res: T.Tensor((32, 4), "int64"), check: T.Tensor(({16 * TILE},), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    sbuf = T.alloc_shared(({16 * TILE},), "float32", align=128)
    img = T.alloc_shared((32,), "uint32", align=128)
    bar = T.alloc_shared((1,), "uint64", align=8)
    tok = T.alloc_local((1,), "uint32")
    tok[0] = T.cuda.iket.range_start("{rname(case, iters)}")
    T.evaluate(T.cuda.func_call("{fn}", T.address_of(tm), X.ptr_to([0]), slots.ptr_to([0]), sbuf.ptr_to([0]), img.ptr_to([0]),
                                bar.ptr_to([0]), T.int32({iters}), res.ptr_to([0, 0]), check.ptr_to([0]), {tma_src(fn, v)!r}))
    T.evaluate(T.cuda.iket.range_end(tok[0]))
""")


# ------------------------------------------------------------------ cluster-8 arrives
ARR = {
    "local_arrive": 'asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(fb) : "memory");',
    "mc32_release": 'if (rank == 0) asm volatile("mbarrier.arrive.release.cluster.shared::cluster.multicast::cluster::32b.b64 _, [%0], 1, %1;" :: "r"(fb), "r"(0xffu) : "memory");',
    "mc32_relaxed": 'if (rank == 0) asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.multicast::cluster::32b.b64 _, [%0], 1, %1;" :: "r"(fb), "r"(0xffu) : "memory");',
    "fence_mapa8_relaxed": 'if (rank == 0) { asm volatile("fence.acq_rel.cluster;" ::: "memory"); for (unsigned c = 0; c < 8; ++c) { unsigned ra; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(fb), "r"(c)); asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(ra) : "memory"); } }',
    "mapa8_relaxed": 'if (rank == 0) { for (unsigned c = 0; c < 8; ++c) { unsigned ra; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(fb), "r"(c)); asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(ra) : "memory"); } }',
}


def arr_src(name, v):
    return HDR + f"""
__device__ __noinline__ void {name}(unsigned long long* bars, int iters, long long* out) {{
  unsigned rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  unsigned fb = mv_s(bars), ab = mv_s(bars + 1), ph = 0;
  if (threadIdx.x == 0) {{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(fb)); asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(ab));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }}
  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  unsigned long long t0 = mv_clk();
  for (int i = 0; i < iters; ++i) {{
    asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (threadIdx.x == 0) {{ {ARR[v]} }}
    mv_wait(fb, ph);
    if (rank == 7 && threadIdx.x == 0) {{ unsigned ra; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(ab), "r"(0)); asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(ra) : "memory"); }}
    if (rank == 0) mv_wait(ab, ph);
    ph ^= 1;
  }}
  if (threadIdx.x == 0) out[rank * 4] = (long long)(mv_clk() - t0);
  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  __syncwarp();
}}
"""


def arr_kernel(case, v, iters):
    fn = "mv_" + case.replace(".", "_")
    return from_source(f"""
@T.function
def k(res: T.Tensor((8, 4), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=8, block=32, cluster=8))
    bars = T.alloc_shared((2,), "uint64", align=8)
    tok = T.alloc_local((1,), "uint32")
    tok[0] = T.cuda.iket.range_start("{rname(case, iters)}")
    T.evaluate(T.cuda.func_call("{fn}", bars.ptr_to([0]), T.int32({iters}), res.ptr_to([0, 0]), {arr_src(fn, v)!r}))
    T.evaluate(T.cuda.iket.range_end(tok[0]))
""")


# ------------------------------------------------------------------ driver
def run_all(use_iket: bool, families):
    import torch
    import tvm_tirx
    from tvm_tirx.backend.cuda import iket

    from b4_util import encode_tiled

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_107a"})

    def build(f):
        mod = tvm_tirx.IRModule({"main": f})
        if use_iket:
            return iket.IketProfiler().compile(mod, target=target)
        return tvm_tirx.compile(mod, target=target, pipeline="tirx")

    CLOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    log = open(CLOCK_FILE, "a")

    def rec(r):
        r["iket_compiled"] = use_iket
        if "iters" in r:
            r["range"] = rname(r["case"], r["iters"])
        r["pid"] = os.getpid()
        log.write(json.dumps(r) + "\n")
        log.flush()
        print(json.dumps(r), flush=True)

    def err(case, e):
        rec({"case": case, "error": repr(e)[-600:]})

    flushbuf = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")
    res = torch.zeros(32, 4, dtype=torch.int64, device="cuda")
    zz = torch.zeros(32, dtype=torch.int32, device="cuda")
    rng = np.random.default_rng(1)

    if "chase" in families:
        N64 = (64 << 20) // 8
        buf = torch.zeros(N64, dtype=torch.int64, device="cuda")
        base = buf.data_ptr()
        rows = {"L1": (64, 128, 64, True), "L2": (131072, 128, 0, True), "HBM": (4608, 2304, 0, False)}
        for row, (n, stride, warm, shuf) in rows.items():
            order = rng.permutation(n) if shuf else np.arange(n)
            host = np.zeros(N64, dtype=np.int64)
            host[order * (stride // 8)] = base + np.roll(order, -1).astype(np.int64) * stride
            buf.copy_(torch.from_numpy(host))
            start = torch.tensor([base + int(order[0]) * stride], dtype=torch.int64, device="cuda")
            for v in LD:
                for iters in (0, 4096):
                    case = f"chase.{row}.{v}"
                    try:
                        ex = build(chase_kernel(case, v, warm, iters, N64))
                        vals = []
                        for t in range(3):
                            if row == "L2":
                                buf.sum()
                            if row == "HBM":
                                flushbuf.fill_(t)
                            torch.cuda.synchronize()
                            ex(start.view(torch.uint64), zz, res, buf.view(torch.uint64))
                            torch.cuda.synchronize()
                            vals.append(int(res[0, 0].item()))
                        rec({"case": case, "iters": iters, "clock64": vals})
                    except Exception as e:  # noqa: BLE001
                        err(case, e)

    if "pf" in families:
        N64 = (64 << 20) // 8
        buf = torch.zeros(N64, dtype=torch.int64, device="cuda")
        launch = 0
        for src in ("L2", "HBM"):
            for p in PF:
                for d in (0, 400, 1200):
                    for iters in (0, 256):
                        case = f"pf.{src}.{p}.d{d}"
                        off = (launch % 48) * ((1 << 20) // 8)
                        launch += 1
                        try:
                            ex = build(pf_kernel(case, p, d, iters, N64, off))
                            vals = []
                            for t in range(3):
                                if src == "L2":
                                    buf[off: off + (1 << 20) // 8].sum()
                                else:
                                    flushbuf.fill_(t)
                                torch.cuda.synchronize()
                                ex(buf.view(torch.uint64), res)
                                torch.cuda.synchronize()
                                vals.append(int(res[0, 0].item()))
                            rec({"case": case, "iters": iters, "clock64": vals})
                        except Exception as e:  # noqa: BLE001
                            err(case, e)

    if "tma" in families:
        NX = 8 * TILE + 65536
        X = torch.arange(NX, dtype=torch.float32, device="cuda")
        tm = encode_tiled(X.data_ptr(), [32, 8 * 16], [32 * 4], [32, 16])
        slots = torch.zeros(2048, dtype=torch.uint8, device="cuda")
        check = torch.zeros(16 * TILE, dtype=torch.float32, device="cuda")
        for v in ("plain", "ovr_addr", "ovr_dims", "retarget"):
            for iters in (0, 64):
                case = f"tma.{v}"
                try:
                    ex = build(tma_kernel(case, v, iters, NX))
                    vals = []
                    for t in range(3):
                        slots.copy_(torch.from_numpy(np.tile(tm.raw(), 16)))
                        ex(tm.descriptor, X, slots, res, check)
                        torch.cuda.synchronize()
                        vals.append(int(res[0, 0].item()))
                    ok = None
                    if iters:
                        r = iters - 1
                        exp = np.concatenate([np.arange(TILE) + ((r + k) & 7) * TILE for k in range(16)]).astype(np.float32)
                        ok = bool(np.array_equal(check.cpu().numpy(), exp))
                    rec({"case": case, "iters": iters, "clock64": vals, "data_ok": ok})
                except Exception as e:  # noqa: BLE001
                    err(case, e)

    if "arr" in families:
        res8 = torch.zeros(8, 4, dtype=torch.int64, device="cuda")
        for v in ARR:
            for iters in (0, 256):
                case = f"arr.{v}"
                try:
                    ex = build(arr_kernel(case, v, iters))
                    vals = []
                    for t in range(3):
                        ex(res8)
                        torch.cuda.synchronize()
                        vals.append(int(res8[0, 0].item()))
                    rec({"case": case, "iters": iters, "clock64": vals})
                except Exception as e:  # noqa: BLE001
                    err(case, e)
    log.close()


def summarize(trace_paths):
    rows = {}
    for tj in trace_paths:
        d = json.loads(Path(tj).read_text())
        launches = d.get("launches", []) if isinstance(d, dict) else []
        for L in launches:
            for r in L.get("ranges", []):
                name = r.get("name") or r.get("label") or r.get("rangeName") or r.get("eventName")
                dur = r["endTs"] - r["startTs"]
                rows.setdefault(str(name), []).append(dur)
    for name, durs in sorted(rows.items()):
        print(json.dumps({"iket_range": name, "n": len(durs), "median_ns": float(np.median(durs)),
                          "min_ns": min(durs), "max_ns": max(durs)}), flush=True)
    return rows


def main_iket():
    run_all(True, sys.argv[1:] or ["chase", "pf", "tma", "arr"])


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "plain":
        run_all(False, args[1:] or ["chase", "pf", "tma", "arr"])
        sys.exit(0)
    fams = args or ["chase", "pf", "tma", "arr"]
    from tvm_tirx.backend.cuda import iket

    if not iket._is_injected_process() and CLOCK_FILE.exists():
        CLOCK_FILE.unlink()

    result = iket.run(main_iket, output_dir=OUT, postprocess="json", clobber=True)
    for tj in result.json_traces:
        print(json.dumps({"trace_json": str(tj)}), flush=True)
        print(json.dumps({"trace_head": Path(tj).read_text()[:1500]}), flush=True)
    summarize(result.json_traces)
    if CLOCK_FILE.exists():
        for line in CLOCK_FILE.read_text().splitlines():
            print(line, flush=True)
