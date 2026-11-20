"""ISA sync 3: TMA validity report (hardware Lamport) vs the same bulk copy without report, and the
software Lamport poll, per instruction, for S = 16 B .. 4 KB.

Variants (one CTA of 32 threads; ITERS = 200 polls, 2 reps, second timed; 3 launches x 2 runs):
  V0 sm100_copy   lane 0: mbarrier.init (default layout); per poll:
                  t0 arrive.expect_tx S; cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [smem],[src],S
                  t1 spin mbarrier.try_wait.parity until complete
                  t2 mbarrier.test_wait.parity (re-check, the SM100 equivalent of "read the result") t3
  V1 rubin_report same, mbarrier.init.layout::v1, copy with .mbarrier::report::validity::per_16bytes::80000000,
                  t2..t3 = mbarrier.test_wait.parity.phase_type::primary -> waitComplete|reportPredicate
  V2 rubin_report_tw  V1 but the spin itself is mbarrier.try_wait.parity.phase_type::primary p|q (report comes with
                  the wait; t2..t3 = 0 work)
  V3 sw_lamport   all 32 lanes: per poll every lane ld.relaxed.gpu.global.v4 its 16-byte chunks (S/16 chunks over 32
                  lanes), compares the 4 words to 0x80000000, then vote.all (t0..t1 = the whole poll)
  V4 sw_lamport_lane0  one lane does all chunks of the poll (S/16 v4 loads, dependent compare chain)
  V5 sm100_copy_swcheck V0 + after the wait every lane checks its smem chunks for the sentinel and votes
                  (the SM100 way to get a validity bit out of a TMA copy) - t2..t3 = check
Source: L2-resident global buffer, 'valid' (no sentinel) or 'invalid' (last 16-byte chunk is -0.0); the
report / vote must say so (checked: correct). Also 'tput': 8 back-to-back copies on 8 barriers, cycles per
issue, with and without report.
Usage: python isa_sync_validity.py
"""
import json
import sys

from isa_sync_common import CU_HEADER, build, run, sass_kernels

SRC = CU_HEADER + r"""
#define SENT 0x80000000u
#define REP ".mbarrier::report::validity::per_16bytes::80000000"
template <int V>
__device__ __forceinline__ void init_bar(uint32_t b) {
  if (V == 1 || V == 2) asm volatile("mbarrier.init.layout::v1.shared::cta.b64 [%0], 1;" :: "r"(b) : "memory");
  else asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b) : "memory");
}
template <int V>
__device__ __forceinline__ void copy(uint32_t d, const void* s, int S, uint32_t b) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(S) : "memory");
  if (V == 1 || V == 2)
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes" REP " [%0], [%1], %2, [%3];"
                 :: "r"(d), "l"(s), "r"(S), "r"(b) : "memory");
  else
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(d), "l"(s), "r"(S), "r"(b) : "memory");
}
__device__ __forceinline__ void spin(uint32_t b, uint32_t ph) {
  asm volatile("{ .reg .pred p; W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W%=; }"
               :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ uint32_t spin_rep(uint32_t b, uint32_t ph) {
  uint32_t r;
  asm volatile("{ .reg .pred p, q; W%=: mbarrier.try_wait.parity.phase_type::primary.shared::cta.b64 p|q, [%1], %2;"
               " @!p bra W%=; selp.u32 %0, 1, 0, q; }" : "=r"(r) : "r"(b), "r"(ph) : "memory");
  return r;
}
__device__ __forceinline__ uint32_t chk(uint4 v) {
  return (v.x != SENT) & (v.y != SENT) & (v.z != SENT) & (v.w != SENT);
}

template <int V>
__global__ void k_val(int S, int iters, const uint32_t* src, long long* out) {
  __shared__ __align__(128) uint32_t sm[1024];
  __shared__ __align__(8) uint64_t bar;
  int lane = threadIdx.x;
  uint32_t sb = smem_u32(sm), b = smem_u32(&bar);
  if (lane == 0) init_bar<V>(b);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncwarp();
  long long a[3] = {0, 0, 0};
  uint32_t ph = 0, res = 0, acc = 0;
  for (int rep = 0; rep < 2; ++rep) {
    a[0] = a[1] = a[2] = 0;
    for (int it = 0; it < iters; ++it) {
      __syncwarp();
      if (V == 3) {
        long long t0 = clk();
        uint32_t ok = 1;
        for (int c = lane; c < S / 16; c += 32) {
          uint4 v;
          asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + c * 4) : "memory");
          ok &= chk(v);
        }
        res = __all_sync(0xffffffffu, ok);
        asm volatile("add.u32 %0, %0, 0;" : "+r"(res));
        long long t1 = clk();
        a[0] += t1 - t0;
      } else if (V == 4) {
        if (lane == 0) {
          long long t0 = clk();
          uint32_t ok = 1;
          for (int c = 0; c < S / 16; ++c) {
            uint4 v;
            asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + c * 4) : "memory");
            ok &= chk(v);
          }
          res = ok;
          asm volatile("add.u32 %0, %0, 0;" : "+r"(res));
          long long t1 = clk();
          a[0] += t1 - t0;
        }
      } else {
        long long t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        if (lane == 0) {
          t0 = clk();
          copy<V>(sb, src, S, b);
          t1 = clk();
          if (V == 2) { res = spin_rep(b, ph); t2 = clk(); t3 = clk(); }
          else {
            spin(b, ph);
            t2 = clk();
            if (V == 1) {
              uint32_t c, r;
              asm volatile("{ .reg .pred p, q; mbarrier.test_wait.parity.phase_type::primary.shared::cta.b64 p|q, [%2], %3;"
                           " selp.u32 %0, 1, 0, p; selp.u32 %1, 1, 0, q; }" : "=r"(c), "=r"(r) : "r"(b), "r"(ph) : "memory");
              res = r + 2 * c;
            } else {
              uint32_t c;
              asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                           : "=r"(c) : "r"(b), "r"(ph) : "memory");
              res = 2 * c;
            }
            asm volatile("add.u32 %0, %0, 0;" : "+r"(res));
            t3 = clk();
          }
        }
        if (V == 5) {
          __syncwarp();
          long long t4 = clk();
          uint32_t ok = 1;
          for (int c = lane; c < S / 16; c += 32) {
            uint4 v;
            asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(sb + c * 16) : "memory");
            ok &= chk(v);
          }
          res = __all_sync(0xffffffffu, ok);
          asm volatile("add.u32 %0, %0, 0;" : "+r"(res));
          t3 = t2 + (clk() - t4);
        }
        ph ^= 1;
        if (lane == 0) { a[0] += t1 - t0; a[1] += t2 - t1; a[2] += t3 - t2; acc += sm[S / 4 - 1]; }
        __syncwarp();
      }
    }
  }
  if (lane == 0) { out[0] = a[0]; out[1] = a[1]; out[2] = a[2]; out[3] = res; out[4] = acc; }
}

template <int R>
__global__ void k_tput(int S, int iters, const uint32_t* src, long long* out) {
  __shared__ __align__(128) uint32_t sm[8 * 1024];
  __shared__ __align__(8) uint64_t bar[8];
  if (threadIdx.x != 0) return;
  for (int k = 0; k < 8; ++k) init_bar<R>(smem_u32(&bar[k]));
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  long long a = 0; uint32_t ph = 0;
  for (int rep = 0; rep < 2; ++rep) {
    a = 0;
    for (int it = 0; it < iters; ++it) {
      long long t0 = clk();
#pragma unroll
      for (int k = 0; k < 8; ++k) copy<R>(smem_u32(&sm[k * 1024]), src, S, smem_u32(&bar[k]));
      long long t1 = clk();
      for (int k = 0; k < 8; ++k) spin(smem_u32(&bar[k]), ph);
      ph ^= 1;
      a += t1 - t0;
    }
  }
  out[0] = a;
}

__global__ void k_clk(long long* out) {
  long long a = 0;
  for (int i = 0; i < 100; ++i) { long long t0 = clk(); long long t1 = clk(); a += t1 - t0; }
  out[0] = a;
}

typedef void (*KF)(int, int, const uint32_t*, long long*);
int main() {
  KF ks[] = {k_val<0>, k_val<1>, k_val<2>, k_val<3>, k_val<4>, k_val<5>};
  const char* vn[] = {"sm100_copy", "rubin_report", "rubin_report_trywait", "sw_lamport_warp", "sw_lamport_lane0",
                      "sm100_copy_swcheck"};
  uint32_t *src; long long* out;
  CK(cudaMalloc(&src, 2 * 4096)); CK(cudaMalloc(&out, 64));
  std::vector<uint32_t> h(2048);
  for (int i = 0; i < 2048; ++i) h[i] = 0x3f800000u + i;
  long long hc; k_clk<<<1, 1>>>(out); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&hc, out, 8, cudaMemcpyDeviceToHost));
  printf("{\"bench\": \"isa_sync_validity\", \"clock_read_overhead_cyc\": %.2f}\n", hc / 100.0);
  int iters = 200;
  for (int S : {16, 64, 256, 1024, 4096}) for (int inval = 0; inval < 2; ++inval) {
    for (int i = 0; i < 1024; ++i) h[i] = 0x3f800000u + i;
    if (inval) for (int i = S / 4 - 4; i < S / 4; ++i) h[i] = SENT;
    CK(cudaMemcpy(src, h.data(), 4096, cudaMemcpyHostToDevice));
    for (int v = 0; v < 6; ++v) {
      std::vector<double> s0, s1, s2; long long res = 0, acc = 0;
      for (int r = 0; r < 3; ++r) {
        ks[v]<<<1, 32>>>(S, iters, src, out);
        CK(cudaDeviceSynchronize());
        long long o[5]; CK(cudaMemcpy(o, out, 40, cudaMemcpyDeviceToHost));
        s0.push_back((double)o[0] / iters); s1.push_back((double)o[1] / iters); s2.push_back((double)o[2] / iters);
        res = o[3]; acc = o[4];
      }
      // expected result: V0 res=2 (complete); V1: complete + report (q set when a sentinel was found?) recorded raw;
      // V2 raw q; V3/V4/V5 vote = !inval
      bool ok = true;
      if (v >= 3) ok = res == (inval ? 0 : 1);
      if (v == 0) ok = res == 2;
      uint32_t last = h[S / 4 - 1];
      if (v <= 2 || v == 5) ok &= acc == (long long)((unsigned long long)last * 2 * iters % (1ULL << 32));
      printf("{\"bench\": \"isa_sync_validity\", \"variant\": \"%s\", \"bytes\": %d, \"data\": \"%s\", "
             "\"issue_cyc\": %.2f, \"complete_cyc\": %.2f, \"report_read_cyc\": %.2f, \"spread\": %.2f, "
             "\"result\": %lld, \"correct\": %s}\n", vn[v], S, inval ? "invalid" : "valid", median(s0), median(s1),
             median(s2), *std::max_element(s1.begin(), s1.end()) - *std::min_element(s1.begin(), s1.end()) +
             *std::max_element(s0.begin(), s0.end()) - *std::min_element(s0.begin(), s0.end()), res, ok ? "true" : "false");
      fflush(stdout);
    }
  }
  KF kt[] = {k_tput<0>, k_tput<1>};
  for (int S : {16, 256, 4096}) for (int r = 0; r < 2; ++r) {
    std::vector<double> s;
    for (int i = 0; i < 3; ++i) { kt[r]<<<1, 32>>>(S, iters, src, out); CK(cudaDeviceSynchronize());
      long long o; CK(cudaMemcpy(&o, out, 8, cudaMemcpyDeviceToHost)); s.push_back((double)o / iters / 8); }
    printf("{\"bench\": \"isa_sync_validity\", \"variant\": \"tput_%s\", \"bytes\": %d, \"issue_cyc_per_copy\": %.2f}\n",
           r ? "report" : "sm100", S, median(s));
  }
  return 0;
}
"""

if __name__ == "__main__":
    exe = build("isa_sync_validity", SRC)
    if exe:
        for k, ops in sass_kernels(exe).items():
            if "k_tput" in k:
                sel = [o for o in ops if any(t in o for t in ("UBLKCP", "UTMA", "SYNCS", "BLK"))]
                print(json.dumps({"bench": "isa_sync_validity", "kernel": k, "ops": sorted(set(sel))}), flush=True)
            if "k_valILi1" in k or "k_valILi0" in k or "k_valILi2" in k:
                sel = [o for o in ops if any(t in o for t in ("UBLKCP", "UTMA", "SYNCS", "BLK"))]
                print(json.dumps({"bench": "isa_sync_validity", "kernel": k, "ops": sorted(set(sel))}), flush=True)
        if "--sass-only" not in sys.argv:
            run(exe)
