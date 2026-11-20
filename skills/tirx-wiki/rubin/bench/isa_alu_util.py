"""Instruction-level ALU harness for the isa_alu_*.py benchmarks (round 2).

Why raw CUDA + nvcc instead of TVMScript: every timed op is an ``asm volatile`` PTX block
(nothing can be hoisted, folded or dropped), the K (ILP) and U (unroll) knobs are C++
template parameters, and one nvcc build gives both the timing binary and the SASS that
was timed (``cuobjdump -sass`` of the same executable). Same idea as b3_util.py
(K independent chains per thread, state written out at the end, SASS histogram), plus:

* latency mode: grid 1 x block 1, K=1, dependent chain, U=32 ops per loop trip, N = 256 / 1024 / 4096 ops;
  clock64 is read only outside the timed loop; per-op latency = slope of a least-squares fit of cycles vs N,
  intercept = fixed overhead (clock reads, launch-side), R^2 and max relative residual reported.
* throughput mode: one CTA per SM (grid = #SMs, %smid recorded and checked), W warps,
  K chains per thread, 3 trip counts (128 / 512 / 2048 trips of 64 ops per chain). CTA-local clock64 between
  two __syncthreads; rate = 1 / slope of cycles vs ops per CTA (in SM cycles, no clock-rate assumption).
* pairing mode: the op body and a partner body (FFMA2 / MUFU.EX2 / F2FP e4m3 / LOP3) on
  separate chains in the same loop, 1:1.

A variant is ``dict(body=<C++ statement(s) using j, s[j], t[j], p[j], q[j], pf[j], h[j], e[j]>, ops=n)``.
Kernel-scope values available to bodies: c0..c7 (uint32 from prm[], i.e. loaded from memory),
g2, b2, r2 (uint64 = (c1:c0), (c3:c2), (c5:c4)), fc0..fc7 (= __uint_as_float(c*)), hs (uint16 = c6 & 0xffff).
"""

from __future__ import annotations

import collections
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

NVCC = "/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else "nvcc"
CUOBJDUMP = "/usr/local/cuda/bin/cuobjdump" if os.path.exists("/usr/local/cuda/bin/cuobjdump") else "cuobjdump"

PARTNERS = {
    # FMA pipe: packed f32 FMA (FFMA2) on a 64-bit state
    "FFMA2": 'asm volatile("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(q[j]) : "l"(g2), "l"(b2));',
    # MUFU: ex2
    "MUFU.EX2": 'asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(pf[j]));',
    # F2FP: f32x2 -> e4m3x2 (independent inputs; asm volatile keeps every instance)
    # (the zero-extended b32 result is fed back as the next f32 input, so
    #  ptxas cannot drop it as dead code; the chain degenerates to tiny values, F2FP timing is data-independent)
    "F2FP.E4M3": 'asm volatile("{.reg .b16 x; cvt.rn.satfinite.e4m3x2.f32 x, %1, %2; cvt.u32.u16 %0, x;}" : "=r"(e[j]) : "f"(__uint_as_float(e[j])), "f"(fc7));',
    # integer ALU: LOP3
    "LOP3": 'asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(p[j]) : "r"(c0), "r"(c1));',
}

KTEMPLATE = r"""
template <int K, int U>
__global__ void __launch_bounds__(1024) k_{name}(const uint32_t* __restrict__ in, uint32_t* out, long long* cyc,
                                                int iters, const uint32_t* __restrict__ prm) {{
  const int nt = gridDim.x * blockDim.x;
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t c0 = prm[0], c1 = prm[1], c2 = prm[2], c3 = prm[3], c4 = prm[4], c5 = prm[5], c6 = prm[6], c7 = prm[7];
  const uint64_t g2 = ((uint64_t)c1 << 32) | c0, b2 = ((uint64_t)c3 << 32) | c2, r2 = ((uint64_t)c5 << 32) | c4;
  const float fc0 = __uint_as_float(c0), fc1 = __uint_as_float(c1), fc2 = __uint_as_float(c2), fc3 = __uint_as_float(c3);
  const float fc4 = __uint_as_float(c4), fc5 = __uint_as_float(c5), fc6 = __uint_as_float(c6), fc7 = __uint_as_float(c7);
  const uint16_t hs = (uint16_t)(c6 & 0xffff);
  (void)fc0; (void)fc1; (void)fc2; (void)fc3; (void)fc4; (void)fc5; (void)fc6; (void)fc7; (void)hs; (void)r2;
  uint32_t s[K], p[K], e[K]; uint64_t t[K], q[K]; float pf[K]; uint16_t h[K];
#pragma unroll
  for (int j = 0; j < K; ++j) {{
    s[j] = in[j * nt + gid];
    p[j] = s[j] * 2654435761u; q[j] = ((uint64_t)p[j] << 32) | s[j];
    pf[j] = __uint_as_float(0x3f000000u | (s[j] & 0x7fffffu)); t[j] = 0; h[j] = 0; e[j] = s[j] ^ 0x3f800000u;
  }}
  __syncthreads();
  long long t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {{
#pragma unroll
    for (int u = 0; u < U; ++u) {{
#pragma unroll
      for (int j = 0; j < K; ++j) {{
        {body}
      }}
    }}
  }}
  __syncthreads();
  long long t1 = clock64();
  uint32_t acc = 0;
#pragma unroll
  for (int j = 0; j < K; ++j) {{
    out[j * nt + gid] = s[j];
    acc ^= p[j] ^ (uint32_t)q[j] ^ (uint32_t)(q[j] >> 32) ^ __float_as_uint(pf[j]) ^ (uint32_t)t[j] ^ (uint32_t)(t[j] >> 32) ^ h[j] ^ e[j];
  }}
  out[K * nt + gid] = acc;
  if (threadIdx.x == 0) {{
    uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    cyc[2 * blockIdx.x] = t1 - t0; cyc[2 * blockIdx.x + 1] = sm;
  }}
}}
"""

HOST = r"""
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cstring>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("{\"cuda_error\": \"%s\", \"line\": %d}\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)
struct Cfg { const char* label; const void* fn; int K, U, grid, block, iters, dump; };
static uint32_t rng_state = 12345u;
static uint32_t xr() { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5; return rng_state; }
int main(int argc, char** argv) {
  int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  uint32_t prm_h[8] = {PRM};
  uint32_t in_and = IN_AND, in_or = IN_OR;
  const int reps = 3;
  Cfg cfgs[] = {CFGS};
  uint32_t *din, *dout, *dprm; long long* dcyc;
  size_t maxn = (size_t)17 * 1024 * (size_t)sms * 4;
  CK(cudaMalloc(&din, maxn * 4)); CK(cudaMalloc(&dout, maxn * 4)); CK(cudaMalloc(&dprm, 32));
  CK(cudaMalloc(&dcyc, 2 * 8 * 4096));
  std::vector<uint32_t> hin(maxn); for (auto& x : hin) x = (xr() & in_and) | in_or;
  CK(cudaMemcpy(din, hin.data(), maxn * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dprm, prm_h, 32, cudaMemcpyHostToDevice));
  for (auto& c : cfgs) {
    int grid = c.grid > 0 ? c.grid : sms;
    std::vector<double> med; std::vector<float> evus;
    int nsm = 0;
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int r = 0; r < reps + 1; ++r) {
      int iters = c.iters;
      void* args[] = {&din, &dout, &dcyc, &iters, &dprm};
      CK(cudaEventRecord(e0));
      CK(cudaLaunchKernel(c.fn, dim3(grid), dim3(c.block), args, 0, 0));
      CK(cudaEventRecord(e1));
      CK(cudaDeviceSynchronize());
      float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r) evus.push_back(ms * 1000.f);
      if (r == 0) continue;  // warm-up
      std::vector<long long> h(2 * grid); CK(cudaMemcpy(h.data(), dcyc, 16 * grid, cudaMemcpyDeviceToHost));
      std::vector<long long> cy; std::vector<long long> smv;
      for (int b = 0; b < grid; ++b) { cy.push_back(h[2 * b]); smv.push_back(h[2 * b + 1]); }
      std::sort(cy.begin(), cy.end()); std::sort(smv.begin(), smv.end());
      nsm = std::unique(smv.begin(), smv.end()) - smv.begin();
      med.push_back((double)cy[cy.size() / 2]);
    }
    size_t n = (size_t)c.K * grid * c.block;
    std::vector<uint32_t> ho(n + (size_t)grid * c.block);
    CK(cudaMemcpy(ho.data(), dout, ho.size() * 4, cudaMemcpyDeviceToHost));
    uint64_t hs = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { hs ^= ho[i]; hs *= 1099511628211ull; }
    size_t changed = 0; for (size_t i = 0; i < n; ++i) changed += ho[i] != hin[i];
    std::sort(med.begin(), med.end());
    printf("{\"label\": \"%s\", \"K\": %d, \"U\": %d, \"grid\": %d, \"block\": %d, \"iters\": %d, \"cyc_runs\": [%.0f, %.0f, %.0f], \"distinct_sms\": %d, \"event_us\": [%.2f, %.2f, %.2f], \"out_hash\": \"%016llx\", \"changed\": %zu, \"n\": %zu",
           c.label, c.K, c.U, grid, c.block, c.iters, med[0], med[1], med[2], nsm, evus[0], evus[1], evus[2], (unsigned long long)hs, changed, n);
    if (c.dump) {
      printf(", \"in\": [");
      for (int i = 0; i < c.dump; ++i) printf("%s%u", i ? ", " : "", hin[i]);
      printf("], \"out\": [");
      for (int i = 0; i < c.dump; ++i) printf("%s%u", i ? ", " : "", ho[i]);
      printf("]");
    }
    printf("}\n"); fflush(stdout);
  }
  return 0;
}
"""


def emit(rec: dict) -> None:
    print(json.dumps(rec, default=str), flush=True)


def gen_source(variants: dict, cfgs: list, prm, in_and=0xFFFFFFFF, in_or=0) -> str:
    parts = ["#include <cstdint>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n"]
    for name, v in variants.items():
        parts.append(KTEMPLATE.format(name=name, body=v["body"]))
    cl = []
    for c in cfgs:
        cl.append('{"%s", (const void*)k_%s<%d, %d>, %d, %d, %d, %d, %d, %d}' % (
            c["label"], c["v"], c["K"], c["U"], c["K"], c["U"], c["grid"], c["block"], c["iters"], c.get("dump", 0)))
    host = HOST.replace("CFGS", ",\n    ".join(cl)).replace("PRM", ", ".join("%du" % (x & 0xFFFFFFFF) for x in prm))
    host = host.replace("IN_AND", "%du" % in_and).replace("IN_OR", "%du" % in_or)
    return "\n".join(parts) + host


def nvcc_build(src: str, workdir: str, arch: str = "sm_107a", exe: bool = True) -> tuple[str, str]:
    cu = os.path.join(workdir, f"k_{arch}.cu")
    out = os.path.join(workdir, f"k_{arch}" + ("" if exe else ".cubin"))
    with open(cu, "w") as f:
        f.write(src)
    cmd = [NVCC, f"-gencode=arch=compute_{arch[3:]},code=sm_{arch[3:]}", "-O3", "-std=c++17", "-o", out, cu]
    if not exe:
        cmd.insert(1, "-cubin")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    return out, r.stderr


def sass_functions(binary: str) -> dict:
    """{mangled function name: [opcode, ...]} from cuobjdump -sass."""
    txt = subprocess.run([CUOBJDUMP, "-sass", binary], capture_output=True, text=True).stdout
    funcs, cur = {}, None
    for line in txt.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            continue
        m = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", line)
        if m and cur:
            funcs[cur].append(m.group(2))
    return funcs


def sass_per_op(funcs: dict, vname: str, U: int = 32, K: int = 1) -> dict:  # from the U=32 latency kernel
    """Opcodes that occur >= U times in k_<vname><K,U>, as count per body (per op)."""
    key = f"k_{vname}ILi{K}ELi{U}E"
    for fn, ops in funcs.items():
        if key in fn:
            hist = collections.Counter(ops)
            return {op: round(c / (U * K), 2) for op, c in hist.most_common() if c >= U * K * 0.9}
    return {"missing": key}


def run_bin(binary: str) -> list[dict]:
    r = subprocess.run([binary], capture_output=True, text=True, timeout=1200)
    recs = []
    for line in r.stdout.splitlines():
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            recs.append({"raw": line})
    if r.returncode:
        recs.append({"rc": r.returncode, "stderr": r.stderr[-1000:]})
    return recs


LAT_ITERS = (8, 32, 128)  # x U=32 -> N = 256, 1024, 4096 dependent ops
TP_ITERS = (128, 512, 2048)  # x 64 ops per chain per trip


def lat_cfgs(vname: str, iters=LAT_ITERS) -> list[dict]:
    out = [dict(label=f"lat:{vname}:U32:it{it}", v=vname, K=1, U=32, grid=1, block=1, iters=it) for it in iters]
    # one U=8 point (same N=1024 as U32:it32) to show how much of the per-trip loop overhead leaks into the slope
    out.append(dict(label=f"lat:{vname}:U8:it128", v=vname, K=1, U=8, grid=1, block=1, iters=128))
    return out


def tput_cfgs(vname: str, ks=(1, 2, 4, 8, 16), ws=(1, 4, 8, 16, 32), iters=TP_ITERS, body_target: int = 64) -> list[dict]:
    out = []
    for k in ks:
        u = max(1, body_target // k)
        for w in ws:
            for it in iters:
                out.append(dict(label=f"tp:{vname}:K{k}:W{w}:it{it}", v=vname, K=k, U=u, grid=0, block=32 * w, iters=it))
    return out


def linfit(xs, ys):
    """Least squares y = a + b x; returns (b, a, r2, max |residual| / y)."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    res = [y - (a + b * x) for x, y in zip(xs, ys)]
    syy = sum((y - my) ** 2 for y in ys)
    r2 = 1 - sum(r * r for r in res) / syy if syy else 1.0
    return b, a, r2, max(abs(r) / y for r, y in zip(res, ys))


def check_cfg(vname: str, n: int = 256) -> dict:
    return dict(label=f"chk:{vname}", v=vname, K=1, U=1, grid=1, block=n, iters=1, dump=n)


def summarize(recs: list[dict], variants: dict) -> dict:
    """Slope method. Latency: cycles vs N dependent ops (N = 256, 1024, 4096), per-op = slope, fixed overhead =
    intercept. Throughput: per (K, W), CTA cycles vs ops per CTA at 3 trip counts, rate = 1 / slope.
    Spread: the fit is repeated on run 1, 2, 3 (each run = one launch per point, sorted) -> [min, max]."""
    res = collections.defaultdict(dict)
    by = {r["label"]: r for r in recs if "label" in r}
    for name, v in variants.items():
        ops = v.get("ops", 1)
        pts = [by[f"lat:{name}:U32:it{it}"] for it in LAT_ITERS if f"lat:{name}:U32:it{it}" in by]
        if len(pts) >= 3:
            xs = [p["iters"] * 32 * ops for p in pts]
            fits = [linfit(xs, [sorted(p["cyc_runs"])[i] for p in pts]) for i in range(3)]
            res[name]["lat_cyc"] = round(statistics.median(f[0] for f in fits), 2)
            res[name]["lat_spread"] = [round(min(f[0] for f in fits), 2), round(max(f[0] for f in fits), 2)]
            res[name]["lat_intercept_cyc"] = round(statistics.median(f[1] for f in fits), 1)
            res[name]["lat_r2"] = round(min(f[2] for f in fits), 6)
            res[name]["lat_max_rel_resid"] = round(max(f[3] for f in fits), 5)
            u8 = by.get(f"lat:{name}:U8:it128")
            if u8:
                u32 = by[f"lat:{name}:U32:it32"]
                res[name]["lat_U8_minus_U32_cyc_per_op_at_N1024"] = round(
                    (statistics.median(u8["cyc_runs"]) - statistics.median(u32["cyc_runs"])) / (1024 * ops), 2)
        # PRIMARY (clock64 single long run minus the empty-loop calibration at the same config)
        e = by.get(f"lat:empty:U32:it{LAT_ITERS[-1]}")
        p = by.get(f"lat:{name}:U32:it{LAT_ITERS[-1]}")
        if e and p:
            nops = p["iters"] * 32 * ops
            ce = statistics.median(e["cyc_runs"])
            vals = [(c - ce) / nops for c in p["cyc_runs"]]
            res[name]["lat_cal_cyc"] = round(statistics.median(vals), 2)
            res[name]["lat_cal_spread"] = [round(min(vals), 2), round(max(vals), 2)]
            res[name]["lat_raw_cyc"] = round(statistics.median(p["cyc_runs"]) / nops, 2)
            res[name]["lat_empty_loop_cyc_total"] = ce
        groups = collections.defaultdict(list)
        for lab, r in by.items():
            m = re.match(rf"tp:{re.escape(name)}:K(\d+):W(\d+):it(\d+)$", lab)
            if m:
                groups[(int(m.group(1)), int(m.group(2)))].append(r)
        tp = {}
        for (k, w), rs in groups.items():
            if len(rs) < 3:
                continue
            rs.sort(key=lambda r: r["iters"])
            xs = [r["block"] * r["K"] * r["U"] * r["iters"] * ops for r in rs]
            fits = [linfit(xs, [sorted(r["cyc_runs"])[i] for r in rs]) for i in range(3)]
            rates = [1 / f[0] if f[0] > 0 else float("inf") for f in fits]
            tp[(k, w)] = dict(rate=round(statistics.median(rates), 2), lo=round(min(rates), 2), hi=round(max(rates), 2),
                              icpt=round(statistics.median(f[1] for f in fits)), r2=min(f[2] for f in fits),
                              ok=all(r["distinct_sms"] == r["grid"] for r in rs),
                              single_point_longest=round(xs[-1] / statistics.median(rs[-1]["cyc_runs"]), 2))
        cal = {}
        for (k, w), rs in groups.items():
            rl = [r for r in rs if r["iters"] == TP_ITERS[-1]]
            el = by.get(f"tp:empty:K{k}:W{w}:it{TP_ITERS[-1]}")
            if rl and el and name != "empty":
                r = rl[0]
                ce = statistics.median(el["cyc_runs"])
                tot = r["block"] * r["K"] * r["U"] * r["iters"] * ops
                rates = [tot / (c - ce) for c in r["cyc_runs"]]
                cal[(k, w)] = (round(statistics.median(rates), 2), round(min(rates), 2), round(max(rates), 2), ce,
                               round(statistics.median(tot / c for c in r["cyc_runs"]), 2))
        if cal:
            bk = max(cal, key=lambda kw: cal[kw][0])
            best = cal[bk][0]
            sat = sorted([kw for kw, v_ in cal.items() if v_[0] >= 0.95 * best], key=lambda kw: (kw[0] * kw[1], kw[1]))
            res[name]["tp_cal_best"] = best
            res[name]["tp_cal_best_at"] = bk
            res[name]["tp_cal_spread"] = [cal[bk][1], cal[bk][2]]
            res[name]["tp_raw_best_cfg_rate"] = cal[bk][4]
            res[name]["tp_empty_cyc_at_best"] = cal[bk][3]
            res[name]["tp_cal_first_95pct"] = sat[0]
            res[name]["tp_cal_table"] = {f"K{k}W{w}": v_[0] for (k, w), v_ in sorted(cal.items())}
        if tp:
            best_kw = max(tp, key=lambda kw: tp[kw]["rate"])
            best = tp[best_kw]["rate"]
            sat = sorted([kw for kw, v_ in tp.items() if v_["rate"] >= 0.95 * best], key=lambda kw: (kw[0] * kw[1], kw[1]))
            res[name]["tput_best_per_clk_sm"] = best
            res[name]["tput_best_at"] = best_kw
            res[name]["tput_first_95pct"] = sat[0] if sat else None
            res[name]["tput_table"] = {f"K{k}W{w}": v_["rate"] for (k, w), v_ in sorted(tp.items())}
            res[name]["tput_spread_at_best"] = [tp[best_kw]["lo"], tp[best_kw]["hi"]]
            res[name]["tput_intercept_cyc_at_best"] = tp[best_kw]["icpt"]
            res[name]["tput_single_point_rate_at_best"] = tp[best_kw]["single_point_longest"]
            res[name]["tput_min_r2"] = round(min(v_["r2"] for v_ in tp.values()), 6)
            res[name]["one_cta_per_sm_ok"] = all(v_["ok"] for v_ in tp.values())
    return dict(res)


def run_suite(tag: str, variants: dict, cfgs: list, prm, in_and=0xFFFFFFFF, in_or=0, keep_dir: str | None = None,
              sass_sm100: dict | None = None):
    """Build + run; return (records, sass per variant)."""
    d = keep_dir or tempfile.mkdtemp(prefix=f"isa_alu_{tag}_")
    src = gen_source(variants, cfgs, prm, in_and, in_or)
    binary, warn = nvcc_build(src, d)
    funcs = sass_functions(binary)
    sass = {name: sass_per_op(funcs, name) for name in variants}
    recs = run_bin(binary)
    if sass_sm100:
        # compile the SM100 variants alone for sm_100a (cubin only) to show the SM100 SASS sequence
        cfg100 = [c for c in cfgs if c["v"] in sass_sm100 and c["label"].startswith("lat:")]
        try:
            cub, _ = nvcc_build(gen_source(sass_sm100, cfg100, prm), d, arch="sm_100a", exe=False)
            f100 = sass_functions(cub)
            for name in sass_sm100:
                sass[name + "@sm_100a"] = sass_per_op(f100, name)
        except RuntimeError as e:  # noqa: PERF203
            sass["sm_100a_error"] = str(e)[-500:]
    return recs, sass


EMPTY = dict(body='asm volatile("// empty" : "+r"(s[j]));', ops=1)


def baseline_variants() -> dict:
    return {"base_" + k.replace(".", "_"): dict(body=v, ops=1) for k, v in PARTNERS.items()}


def pair_variants(ops: dict) -> dict:
    """``ops``: {name: variant}; returns {pair_<name>__<partner>: variant} for all partners."""
    out = {}
    for n, v in ops.items():
        for pk, pb in PARTNERS.items():
            out[f"pair_{n}__{pk.replace('.', '_')}"] = dict(body=v["body"] + "\n        " + pb, ops=v.get("ops", 1),
                                                          op=n, partner="base_" + pk.replace(".", "_"))
    return out


def standard(feature: str, variants: dict, pair_ops: tuple = (), prm=(0,) * 8, in_and=0xFFFFFFFF, in_or=0,
             sm100_names: tuple = (), tput_ks=(1, 2, 4, 8, 16), tput_ws=(1, 4, 8, 16, 32), extra_cfgs=(), baselines=True):
    """Latency + throughput sweep for every variant, pairing for ``pair_ops`` (with baselines). Emits JSON."""
    allv = dict(variants)
    allv["empty"] = EMPTY
    if pair_ops:
        if baselines:
            allv.update(baseline_variants())
        pv = pair_variants({n: variants[n] for n in pair_ops})
        allv.update(pv)
    cfgs = []
    for n in allv:
        cfgs += lat_cfgs(n)
        if n.startswith("pair_"):
            cfgs += tput_cfgs(n, ks=(4, 8), ws=(16, 32))
        else:
            cfgs += tput_cfgs(n, tput_ks, tput_ws)
    for n in variants:
        cfgs.append(check_cfg(n))
    cfgs += list(extra_cfgs)
    recs, sass = run_suite(feature, allv, cfgs, prm, in_and, in_or,
                           sass_sm100={n: variants[n] for n in sm100_names} if sm100_names else None)
    for r in recs:
        if "label" not in r or not r["label"].startswith("chk:"):
            r2 = {k: v for k, v in r.items() if k not in ("in", "out")}
            emit({"feature": feature, "raw": r2})
    summ = summarize(recs, allv)
    for n in allv:
        rec = {"feature": feature, "variant": n, **summ.get(n, {}), "sass_per_op": sass.get(n)}
        if n + "@sm_100a" in sass:
            rec["sass_per_op_sm100a"] = sass[n + "@sm_100a"]
        emit(rec)
    if "sm_100a_error" in sass:
        emit({"feature": feature, "sm_100a_error": sass["sm_100a_error"]})
    # pairing interpretation
    for n, v in allv.items():
        if "partner" in v and v["op"] in summ and v["partner"] in summ and n in summ:
            rx = summ[v["op"]]["tp_cal_best"]
            rp = summ[v["partner"]]["tp_cal_best"]
            pr = summ[n]["tp_cal_best"]
            emit({"feature": feature, "pairing": n, "op_alone": rx, "partner_alone": rp, "pair_rate": pr,
                  "if_shared_pipe": round(1 / (1 / rx + 1 / rp), 2), "if_separate_pipes": round(min(rx, rp), 2)})
    return recs, summ, sass
