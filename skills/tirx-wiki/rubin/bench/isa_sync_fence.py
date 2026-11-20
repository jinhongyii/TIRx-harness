"""ISA sync 1: fence cost (latency with a dependent memory op, multi-warp throughput, with traffic in flight).

One kernel per fence F (asm volatile, "memory" clobber). Modes (cycles/iter from %clock64, 2 reps, the
second timed; each config launched 3 times -> median and spread; fence cost = mode(F) - mode(none)):
  (all ld/st in the timed loops are .volatile: with plain ld/st ptxas forwards/removes them across the
   asm statements when no fence SASS sits between them, which made the no-fence baseline invalid)
  lat_s   1 thread : v = ld.shared [a]; st.shared [a], v+1; F          (dependent chain through smem)
  lat_g   1 thread : v = ld.relaxed.gpu [a]; st.relaxed.gpu [a], v+1; F (dependent chain through gmem/L1-bypass)
  tput_s  W warps  : every thread st.shared.v4 [own 16 B]; F            (max over threads of cycles/iter)
  tput_g  W warps  : every thread st.global.v4 [own 16 B]; F
  bulk    1 thread : cp.async.bulk.global.shared::cta.bulk_group 4 KB (smem -> distinct gmem slot); commit;
                     F; wait_group.read 2   (so ~2-3 bulk stores are in flight when F executes)
  stg8    1 thread : 8 x st.global.v4 to 8 different 128 B lines of a 64 MB buffer (cold, L2 misses); F
Correctness: lat_s/lat_g chains must end at iters*2 (two reps); bulk dst slot content is checked.
Usage: python isa_sync_fence.py
"""
import json
import sys

from isa_sync_common import CU_HEADER, build, run, sass_kernels

FENCES = {
    "none": "",
    # SM100 sequences
    "proxy_async": "fence.proxy.async;",
    "proxy_async_cta": "fence.proxy.async.shared::cta;",
    "proxy_alias": "fence.proxy.alias;",
    "acqrel_cta": "fence.acq_rel.cta;",
    "acqrel_gpu": "fence.acq_rel.gpu;",
    "acqrel_sys": "fence.acq_rel.sys;",
    # Rubin / PTX 9.x one-sided forms
    "async_rel_cta": "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;",
    "async_rdrel": "fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;",
    "alias_rel_sys": "fence.proxy.alias.release.sys;",
    "alias_acq_sys": "fence.proxy.alias.acquire.sys;",
    "alias_rdrel_sys": "fence.alias.sync_restrict::read.release.sys;",
}
SM100_OK = ["none", "proxy_async", "proxy_async_cta", "proxy_alias", "acqrel_cta", "acqrel_gpu", "acqrel_sys"]
MODES = ["lat_s", "lat_g", "tput_s", "tput_g", "bulk", "stg8"]

KERNEL = r"""
__global__ void s_NAME(int* p) { asm volatile("FENCE" ::: "memory"); p[0] = 1; }
__global__ void __launch_bounds__(1024) k_NAME(int mode, int iters, uint32_t* g, uint32_t* big, long long* out) {
  __shared__ __align__(128) uint32_t sm[1024 * 4 + 1024];
  int tid = threadIdx.x;
  uint32_t a = smem_u32(&sm[4096 + 0]);
  uint32_t ms = smem_u32(&sm[tid * 4]);
  uint32_t* gp = g + tid * 4;
  for (int i = tid; i < 4096 + 1024; i += blockDim.x) sm[i] = (i < 4096) ? i : 0;
  if (tid == 0) g[0] = 0;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  long long t0 = 0, t1 = 0;
  uint32_t v = 0;
  for (int rep = 0; rep < 2; ++rep) {
    __syncthreads();
    t0 = clk();
    if (mode == 0) { if (tid == 0) for (int i = 0; i < iters; ++i) {
        asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
        asm volatile("st.volatile.shared.u32 [%0], %1;" :: "r"(a), "r"(v + 1) : "memory");
        asm volatile("FENCE" ::: "memory"); } }
    else if (mode == 1) { if (tid == 0) for (int i = 0; i < iters; ++i) {
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(g) : "memory");
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(g), "r"(v + 1) : "memory");
        asm volatile("FENCE" ::: "memory"); } }
    else if (mode == 2) { for (int i = 0; i < iters; ++i) {
        asm volatile("st.volatile.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(ms), "r"(i) : "memory");
        asm volatile("FENCE" ::: "memory"); } }
    else if (mode == 3) { for (int i = 0; i < iters; ++i) {
        asm volatile("st.volatile.global.v4.u32 [%0], {%1, %1, %1, %1};" :: "l"(gp + 4096), "r"(i) : "memory");
        asm volatile("FENCE" ::: "memory"); } }
    else if (mode == 4) { if (tid == 0) for (int i = 0; i < iters; ++i) {
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 4096;"
                     :: "l"(big + (size_t)(i % 256) * 1024), "r"(smem_u32(sm)) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("FENCE" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 2;" ::: "memory"); }
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
    else if (mode == 5) { if (tid == 0) for (int i = 0; i < iters; ++i) {
        uint32_t* p = big + (size_t)((i * 8) % (1 << 19)) * 32;
#pragma unroll
        for (int u = 0; u < 8; ++u)
          asm volatile("st.volatile.global.v4.u32 [%0], {%1, %1, %1, %1};" :: "l"(p + u * 32), "r"(i) : "memory");
        asm volatile("FENCE" ::: "memory"); } }
    t1 = clk();
  }
  out[tid * 2] = t1 - t0;
  out[tid * 2 + 1] = (mode == 0) ? (long long)sm[4096] : (mode == 1 ? (long long)g[0] : 0);
}
"""

MAIN = r"""
int main(int argc, char** argv) {
  const char* names[] = {@NAMES@};
  void (*ks[])(int, int, uint32_t*, uint32_t*, long long*) = {@KS@};
  int nk = sizeof(ks) / sizeof(ks[0]);
  const char* modes[] = {"lat_s", "lat_g", "tput_s", "tput_g", "bulk", "stg8"};
  uint32_t *g, *big; long long* out;
  CK(cudaMalloc(&g, (4096 + 4096 * 4) * 4)); CK(cudaMalloc(&big, 64 << 20)); CK(cudaMalloc(&out, 1024 * 16));
  std::vector<long long> h(2048);
  for (int mode = 0; mode < 6; ++mode) {
    std::vector<int> warps = (mode == 2 || mode == 3) ? std::vector<int>{1, 4, 32} : std::vector<int>{1};
    for (int W : warps) {
      double base = 0;
      for (int k = 0; k < nk; ++k) {
        int iters = 1000;
        if (strstr(names[k], "alias") && !strstr(names[k], "acq") && !strstr(names[k], "rdrel")) iters = 200;
        if (strstr(names[k], "acqrel_sys") || strstr(names[k], "proxy_alias")) iters = 200;
        std::vector<double> s;
        long long chk = -1;
        for (int r = 0; r < 3; ++r) {
          CK(cudaMemset(g, 0, 4)); CK(cudaMemset(big, 0, 4096));
          ks[k]<<<1, W * 32>>>(mode, iters, g, big, out);
          CK(cudaDeviceSynchronize());
          CK(cudaMemcpy(h.data(), out, W * 32 * 16, cudaMemcpyDeviceToHost));
          long long mx = 0; for (int t = 0; t < W * 32; ++t) mx = std::max(mx, h[t * 2]);
          s.push_back((double)mx / iters); chk = h[1];
        }
        bool ok = true;
        if (mode == 0) ok = chk == 2LL * iters;  // sm[4096] starts at 0 (initialized to 0 in the 4096.. tail)
        if (mode == 1) ok = chk == 2LL * iters;
        if (mode == 4) { std::vector<uint32_t> hb(1024); CK(cudaMemcpy(hb.data(), big, 4096, cudaMemcpyDeviceToHost));
          for (int i = 0; i < 1024; ++i) ok &= hb[i] == (uint32_t)i; }
        double m = median(s), mn = *std::min_element(s.begin(), s.end()), mxs = *std::max_element(s.begin(), s.end());
        if (k == 0) base = m;
        printf("{\"bench\": \"isa_sync_fence\", \"mode\": \"%s\", \"warps\": %d, \"fence\": \"%s\", \"iters\": %d, "
               "\"cyc_per_iter\": %.2f, \"fence_cyc\": %.2f, \"spread\": %.2f, \"correct\": %s}\n",
               modes[mode], W, names[k], iters, m, m - base, mxs - mn, ok ? "true" : "false");
        fflush(stdout);
      }
    }
  }
  return 0;
}
"""


def source(fences):
    body = CU_HEADER + "#include <cstring>\n"
    for n in fences:
        body += KERNEL.replace("k_NAME", "k_" + n).replace("s_NAME", "s_" + n).replace("FENCE", FENCES[n])
    names = ", ".join(f'"{n}"' for n in fences)
    ks = ", ".join("k_" + n for n in fences)
    return body + MAIN.replace("@NAMES@", names).replace("@KS@", ks)


if __name__ == "__main__":
    names = list(FENCES)
    exe = build("isa_sync_fence", source(names))
    exe100 = build("isa_sync_fence100", source(SM100_OK), arch="sm_100a")
    for tag, e in (("sm_107a", exe), ("sm_100a", exe100)):
        if e is None:
            continue
        pat = r"FENCE|MEMBAR|CCTL|ERRBAR|CGAERRBAR|SYNCS|PROXY|FLUSH|UBLKCP|DEPBAR|WARPSYNC"
        for k, ops in sass_kernels(e).items():
            ops = [o for o in ops if not o.startswith(("NOP", "BRA", "EXIT"))]
            if not k.startswith("_Z6s_") and "s_" not in k[:8]:
                continue
            print(json.dumps({"bench": "isa_sync_fence", "sass_arch": tag, "kernel": k,
                              "ops": ops}), flush=True)
    if exe and "--sass-only" not in sys.argv:
        run(exe)
