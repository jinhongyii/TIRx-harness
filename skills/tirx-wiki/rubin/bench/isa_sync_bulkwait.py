"""ISA sync 2: cp.async.bulk.wait_group{,.read,.sync_restrict::proxy::async} cost vs outstanding bulk stores.

One thread (block = 32, lanes 1..31 idle). Per iteration (ITERS = 200, 2 reps, second timed; 3 launches/config):
  t0; K x { cp.async.bulk.global.shared::cta.bulk_group [dst + k*S], [smem + k*S], S; commit_group }   (K groups)
  t1; WAIT 0                      <- variant: plain / .read / .sync_restrict::proxy::async
  t2; FOLLOW                      <- what the thread does next with the buffer the first copy read:
        none    : nothing
        generic : st.volatile.shared.v4 [smem + 0] (generic write into the source buffer) ; ld.volatile back
        async   : cp.async.bulk.shared::cta.global.mbarrier::complete_tx [smem + 0], [src], S (TMA load
                  reuses the buffer) ; mbarrier try_wait until the phase flips
  t3
Reported: issue = (t1-t0)/K per bulk store, wait = t2-t1, follow = t3-t2, total = t3-t1 (all in cycles).
Correctness: dst slot 0 must equal the buffer content the last copy read (the generic value written in the
previous iteration / the TMA-loaded source), other slots the init pattern.
Usage: python isa_sync_bulkwait.py
"""
import json
import sys

from isa_sync_common import CU_HEADER, build, run, sass_kernels

WAITS = ["cp.async.bulk.wait_group 0;", "cp.async.bulk.wait_group.read 0;",
         "cp.async.bulk.wait_group.sync_restrict::proxy::async 0;"]

SRC = CU_HEADER + r"""
#include <cstring>
__global__ void s_wait0(int* p) { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); p[0] = 1; }
__global__ void s_wait1(int* p) { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); p[0] = 1; }
__global__ void s_wait2(int* p) { asm volatile("cp.async.bulk.wait_group.sync_restrict::proxy::async 0;" ::: "memory"); p[0] = 1; }

template <int V>
__device__ __forceinline__ void waitv() {
  if (V == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  if (V == 1) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  if (V == 2) asm volatile("cp.async.bulk.wait_group.sync_restrict::proxy::async 0;" ::: "memory");
}

template <int V, int F>
__global__ void k_bw(int S, int K, int iters, uint32_t* dst, const uint32_t* src, long long* out) {
  extern __shared__ __align__(128) uint32_t sm[];
  __shared__ __align__(8) uint64_t bar;
  int tid = threadIdx.x;
  for (int i = tid; i < K * S / 4; i += blockDim.x) sm[i] = i;
  if (tid == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&bar)) : "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (tid != 0) return;
  uint32_t sb = smem_u32(sm), mb = smem_u32(&bar);
  uint32_t phase = 0;
  long long a_iss = 0, a_wait = 0, a_fol = 0;
  for (int rep = 0; rep < 2; ++rep) {
    a_iss = a_wait = a_fol = 0;
    for (int it = 0; it < iters; ++it) {
      long long t0 = clk();
      for (int k = 0; k < K; ++k) {
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                     :: "l"(dst + (size_t)k * (S / 4)), "r"(sb + k * S), "r"(S) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
      long long t1 = clk();
      waitv<V>();
      long long t2 = clk();
      if (F == 1) {
        uint32_t w = rep * iters + it + 1, r0;
        asm volatile("st.volatile.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(sb), "r"(w) : "memory");
        asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(r0) : "r"(sb) : "memory");
        asm volatile("add.u32 %0, %0, 0;" : "+r"(r0));  // consume
        if (r0 != w) out[3] = -1;
      } else if (F == 2) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(S) : "memory");
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(sb), "l"(src), "r"(S), "r"(mb) : "memory");
        asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W%=; }"
                     :: "r"(mb), "r"(phase) : "memory");
        phase ^= 1;
      }
      long long t3 = clk();
      a_iss += t1 - t0; a_wait += t2 - t1; a_fol += t3 - t2;
    }
  }
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  out[0] = a_iss; out[1] = a_wait; out[2] = a_fol;
}

typedef void (*KF)(int, int, int, uint32_t*, const uint32_t*, long long*);
int main() {
  KF ks[3][3] = {{k_bw<0, 0>, k_bw<0, 1>, k_bw<0, 2>}, {k_bw<1, 0>, k_bw<1, 1>, k_bw<1, 2>}, {k_bw<2, 0>, k_bw<2, 1>, k_bw<2, 2>}};
  const char* vn[] = {"plain", "read", "restrict"};
  const char* fn[] = {"none", "generic", "async"};
  for (int v = 0; v < 3; ++v) for (int f = 0; f < 3; ++f)
    CK(cudaFuncSetAttribute(ks[v][f], cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024));
  uint32_t *dst, *src; long long* out;
  CK(cudaMalloc(&dst, 16 << 20)); CK(cudaMalloc(&src, 1 << 20)); CK(cudaMalloc(&out, 64));
  std::vector<uint32_t> hs(1 << 18); for (size_t i = 0; i < hs.size(); ++i) hs[i] = i; hs[0] = 0xABCD1234u;
  CK(cudaMemcpy(src, hs.data(), 1 << 20, cudaMemcpyHostToDevice));
  int iters = 200;
  int Ss[] = {256, 1024, 4096, 16384};
  int Kss[] = {1, 4, 8};
  for (int S : Ss) for (int K : Kss) {
    if (S * K > 160 * 1024) continue;
    for (int f = 0; f < 3; ++f) for (int v = 0; v < 3; ++v) {
      std::vector<double> si, sw, sf;
      bool ok = true;
      for (int r = 0; r < 3; ++r) {
        CK(cudaMemset(dst, 0, (size_t)S * K)); CK(cudaMemset(out, 0, 64));
        ks[v][f]<<<1, 32, S * K>>>(S, K, iters, dst, src, out);
        CK(cudaDeviceSynchronize());
        long long h[4]; CK(cudaMemcpy(h, out, 32, cudaMemcpyDeviceToHost));
        si.push_back((double)h[0] / iters / K); sw.push_back((double)h[1] / iters); sf.push_back((double)h[2] / iters);
        ok &= h[3] == 0;
        std::vector<uint32_t> hd((size_t)S * K / 4); CK(cudaMemcpy(hd.data(), dst, (size_t)S * K, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hd.size(); ++i) {
          uint32_t e = i;
          if (i < (size_t)S / 4) {
            if (f == 1 && i < 4) e = 2 * iters - 1;   // value written by the second-to-last iteration
            if (f == 2) e = hs[i];
          }
          if (hd[i] != e) { ok = false; }
        }
      }
      double w = median(sw);
      printf("{\"bench\": \"isa_sync_bulkwait\", \"wait\": \"%s\", \"follow\": \"%s\", \"bytes\": %d, \"groups\": %d, "
             "\"issue_cyc\": %.2f, \"wait_cyc\": %.2f, \"follow_cyc\": %.2f, \"total_cyc\": %.2f, "
             "\"wait_spread\": %.2f, \"correct\": %s}\n", vn[v], fn[f], S, K, median(si), w, median(sf), w + median(sf),
             *std::max_element(sw.begin(), sw.end()) - *std::min_element(sw.begin(), sw.end()), ok ? "true" : "false");
      fflush(stdout);
    }
  }
  return 0;
}
"""

if __name__ == "__main__":
    exe = build("isa_sync_bulkwait", SRC)
    if exe:
        for k, ops in sass_kernels(exe).items():
            if "s_wait" in k:
                print(json.dumps({"bench": "isa_sync_bulkwait", "kernel": k,
                                  "ops": [o for o in ops if not o.startswith(("NOP", "BRA", "EXIT"))]}), flush=True)
        if "--sass-only" not in sys.argv:
            run(exe)
