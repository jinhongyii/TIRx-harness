"""Helpers for the isa_move_* instruction-level benchmarks.

Each benchmark is a self-contained CUDA C++ program (host + device) whose timed
regions are ``asm volatile`` PTX bracketed by ``%clock64`` reads, compiled with
nvcc for sm_107a. The program prints JSON lines; this helper compiles it, runs
it, and dumps the SASS of the timed kernels so the intended opcode can be seen
inside the timed region.

usage from a benchmark:  run_cu(SRC, "name", sass_kernels=["k_..."], sass_grep=["UTMALDG", ...])
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

COMMON_H = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cmath>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("{\"error\": \"%s at %s:%d\"}\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while (0)
#define CKD(x) do { CUresult e = (x); if (e != CUDA_SUCCESS) { const char* s; cuGetErrorString(e, &s); printf("{\"error\": \"%s at %s:%d\"}\n", s, __FILE__, __LINE__); exit(1);} } while (0)

__device__ __forceinline__ uint64_t clk() { uint64_t c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory"); return c; }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(tx) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint64_t* b, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}" :: "r"(smem_u32(b)), "r"(parity) : "memory");
}

static void stats(const char* tag, std::vector<long long> v, const char* extra = "") {
  std::sort(v.begin(), v.end());
  long long med = v[v.size() / 2], mn = v.front(), mx = v.back(), p90 = v[(v.size() * 9) / 10];
  printf("{\"case\": \"%s\", \"median\": %lld, \"min\": %lld, \"p90\": %lld, \"max\": %lld, \"n\": %zu%s%s}\n",
         tag, med, mn, p90, mx, v.size(), extra[0] ? ", " : "", extra);
  fflush(stdout);
}
// least-squares fit y = a + b*x; prints slope b (per-op cost), intercept a (fixed overhead), R^2, max |residual|
static void fit(const char* tag, const std::vector<double>& x, const std::vector<double>& y, const char* extra = "") {
  double n = x.size(), sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (size_t i = 0; i < x.size(); ++i) { sx += x[i]; sy += y[i]; sxx += x[i] * x[i]; sxy += x[i] * y[i]; }
  double b = (n * sxy - sx * sy) / (n * sxx - sx * sx), a = (sy - b * sx) / n, ss = 0, st = 0, mr = 0;
  for (size_t i = 0; i < x.size(); ++i) { double r = y[i] - (a + b * x[i]); ss += r * r; st += (y[i] - sy / n) * (y[i] - sy / n); mr = std::max(mr, std::fabs(r)); }
  printf("{\"fit\": \"%s\", \"slope\": %.2f, \"intercept\": %.1f, \"r2\": %.5f, \"max_resid\": %.1f, \"pts\": [", tag, b, a, st > 0 ? 1 - ss / st : 1.0, mr);
  for (size_t i = 0; i < x.size(); ++i) printf("%s[%g, %g]", i ? ", " : "", x[i], y[i]);
  printf("]%s%s}\n", extra[0] ? ", " : "", extra);
  fflush(stdout);
}
static long long med(std::vector<long long> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
"""


def run_cu(src: str, name: str, args=(), sass_kernels=(), sass_grep=(), arch="sm_107a", extra_flags=()):
    d = tempfile.mkdtemp(prefix=f"isa_move_{name}_")
    cu = os.path.join(d, f"{name}.cu")
    with open(cu, "w") as f:
        f.write(COMMON_H + src)
    exe = os.path.join(d, name)
    cmd = ["nvcc", "-O3", "-gencode", f"arch={arch.replace('sm_', 'compute_')},code={arch}", "-std=c++17", "-o", exe, cu, "-lcuda", *extra_flags]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(json.dumps({"bench": name, "compile_error": r.stderr[-4000:]}), flush=True)
        return
    # SASS of timed kernels: opcode lines between the two CS2R clock reads
    if sass_kernels:
        s = subprocess.run(["cuobjdump", "-sass", exe], capture_output=True, text=True).stdout
        funcs = re.split(r"\n\s+Function : ", s)
        for fn in funcs[1:]:
            fname = fn.split("\n", 1)[0].strip()
            if not any(k in fname for k in sass_kernels):
                continue
            ops = []
            for line in fn.split("\n"):
                m = re.search(r"/\*[0-9a-f]{4,}\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]+)([^;]*);", line)
                if m:
                    ops.append((m.group(2) + m.group(3)).strip())
            hits = [o for o in ops if any(g in o for g in sass_grep)] if sass_grep else ops
            print(json.dumps({"bench": name, "sass_kernel": fname, "ops": hits[:40]}), flush=True)
    r = subprocess.run([exe, *map(str, args)], capture_output=True, text=True, timeout=300)
    sys.stdout.write(r.stdout)
    if r.returncode:
        print(json.dumps({"bench": name, "rc": r.returncode, "stderr": r.stderr[-2000:]}), flush=True)
    sys.stdout.flush()


def main_cli(src, name, **kw):
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    for rep in range(reps):
        print(json.dumps({"bench": name, "rep": rep}), flush=True)
        run_cu(src, name, sass_kernels=kw.get("sass_kernels", ()) if rep == 0 else (),
               sass_grep=kw.get("sass_grep", ()), args=kw.get("args", ()))
