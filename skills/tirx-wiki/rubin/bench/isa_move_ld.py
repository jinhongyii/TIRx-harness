"""isa_move_ld: load latency by pointer chase for ld.global.proxy::readonly vs ld.global vs
ld.global.nc, and prefetch.global.L1::32B.valid_addr vs prefetch.global.L1 / .L2.

Chase (one thread): nodes are 128 B lines holding the address of the next node.
  L1 row : 64 nodes (8 KB) in random order, one warm lap, then 512 timed hops (all L1 hits)
  L2 row : 131072 nodes (16 MB) random order, warmed into L2 by a ld.global.cg sweep (no L1
           allocation), then 2048 timed hops, every node visited once (L1 miss, L2 hit)
  HBM row: 512 nodes at a 2304 B stride (1.2 MB, one 2 MB page region), L2 flushed by writing
           a 1 GB buffer just before the launch, 512 timed hops (L2 miss, little TLB effect)
Prefetch (one thread): per trial a fresh line (L2-resident, or HBM after flush): t_p = clock;
  prefetch [a]; spin until clock >= t_p + d; t0 = clock; v = ld.global [a];
  w = ld.shared [s + (v & 0)] (the data is 0, the shared load only makes the 2nd clock wait for v);
  t1 = clock. latency(d) = t1 - t0 (includes one shared load, ~30 cyc: see the "L1 hit" floor).
usage: python isa_move_ld.py [reps]
"""

from isa_move_util import main_cli

SRC = r"""
template <int V>
__device__ __forceinline__ uint64_t ldp(uint64_t a) {
  uint64_t v;
  if (V == 0) asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
  else if (V == 1) asm volatile("ld.global.nc.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
  else asm volatile("ld.global.u64.proxy::readonly %0, [%1];" : "=l"(v) : "l"(a) : "memory");
  return v;
}

template <int V>
__global__ void k_chase(uint64_t start, int warm, int hops, long long* res, uint64_t* sink) {
  uint64_t p = start;
  if (V == 3) p += (threadIdx.x & 1) * 4096;  // thread-dependent address (0 here): forces the non-uniform path
  for (int i = 0; i < warm; ++i) p = ldp<V>(p);
  uint64_t t0 = clk();
#pragma unroll 8
  for (int i = 0; i < hops; ++i) p = ldp<V>(p);
  uint64_t t1 = clk();
  res[0] = (long long)(t1 - t0);
  sink[0] = p;
}

__global__ void k_touch(const uint4* a, size_t n, uint64_t* sink) {
  uint64_t acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a + i));
    acc += v.x;
  }
  if (acc == 12345) sink[1] = acc;
}

constexpr int PT = 32;  // prefetch trials per launch
template <int P>
__global__ void k_pf(char* base, size_t stride, int d, long long* res) {
  __shared__ uint64_t s[4];
  if (threadIdx.x == 0) { s[0] = 0; s[1] = 0; }
  __syncthreads();
  uint32_t sb = smem_u32(s);
  for (int i = 0; i < PT; ++i) {
    uint64_t a = (uint64_t)(base + i * stride);
    uint64_t tp = clk();
    if (P == 1) asm volatile("prefetch.global.L1 [%0];" :: "l"(a) : "memory");
    if (P == 2) asm volatile("prefetch.global.L1::32B.valid_addr [%0];" :: "l"(a) : "memory");
    if (P == 3) asm volatile("prefetch.global.L2 [%0];" :: "l"(a) : "memory");
    uint64_t tq = clk();
    while (clk() < tp + d) {}
    uint64_t t0 = clk();
    uint64_t v; asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
    uint64_t w; asm volatile("ld.shared.u64 %0, [%1];" : "=l"(w) : "r"(sb + (uint32_t)(v & 7)) : "memory");
    uint64_t t1 = clk();
    res[i * 3] = (long long)(t1 - t0); res[i * 3 + 1] = (long long)(tq - tp); res[i * 3 + 2] = (long long)w;
  }
  // back-to-back prefetch issue: 32 prefetches to the next 32 lines
  uint64_t t0 = clk();
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    uint64_t a = (uint64_t)(base + (PT + i) * stride);
    if (P == 1) asm volatile("prefetch.global.L1 [%0];" :: "l"(a) : "memory");
    if (P == 2) asm volatile("prefetch.global.L1::32B.valid_addr [%0];" :: "l"(a) : "memory");
    if (P == 3) asm volatile("prefetch.global.L2 [%0];" :: "l"(a) : "memory");
  }
  uint64_t t1 = clk();
  res[PT * 3] = (long long)(t1 - t0);
}

typedef long long ll;
static uint8_t* g_flush; static size_t g_flush_n = (size_t)1 << 30;
static void flush() { CK(cudaMemset(g_flush, (int)(rand() & 0xff), g_flush_n)); CK(cudaDeviceSynchronize()); }

int main() {
  srand(1);
  CK(cudaMalloc(&g_flush, g_flush_n));
  ll* res; CK(cudaMalloc(&res, 4096 * 8));
  uint64_t* sink; CK(cudaMalloc(&sink, 64));
  const size_t BUF = (size_t)64 << 20;
  char* buf; CK(cudaMalloc(&buf, BUF));
  uint64_t dbase = (uint64_t)buf;
  void (*kc[4])(uint64_t, int, int, ll*, uint64_t*) = {k_chase<0>, k_chase<1>, k_chase<2>, k_chase<3>};
  const char* ln[4] = {"ld.global", "ld.global.nc", "ld.global.proxy::readonly(uniform addr)", "ld.global.proxy::readonly(per-thread addr)"};
  // ---- chase rows ----
  for (int row = 0; row < 3; ++row) {
    size_t n = row == 0 ? 64 : row == 1 ? 131072 : 4608, stride = row == 2 ? 2304 : 128;
    std::vector<size_t> ord(n); for (size_t i = 0; i < n; ++i) ord[i] = i;
    if (row < 2) for (size_t i = n - 1; i > 0; --i) std::swap(ord[i], ord[rand() % (i + 1)]);
    std::vector<uint64_t> h(BUF / 8, 0);
    for (size_t i = 0; i < n; ++i) h[ord[i] * stride / 8] = dbase + ord[(i + 1) % n] * stride;
    CK(cudaMemcpy(buf, h.data(), BUF, cudaMemcpyHostToDevice));
    int warm = row == 0 ? 64 : 0;
    const char* rn[3] = {"L1_hit", "L2_hit", "HBM"};
    int hl[3] = {256, 1024, 4096};
    for (int v = 0; v < 4; ++v) {
      std::vector<double> xs, ys; int ok = 1;
      for (int hi = 0; hi < 3; ++hi) {
        int hops = hl[hi];
        std::vector<ll> s;
        for (int t = 0; t < 5; ++t) {
          if (row == 1) { k_touch<<<264, 256>>>((const uint4*)buf, n * stride / 16, sink); CK(cudaDeviceSynchronize()); }
          if (row == 2) flush();
          kc[v]<<<1, 1>>>(dbase + ord[0] * stride, warm, hops, res, sink);
          CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
          ll r; CK(cudaMemcpy(&r, res, 8, cudaMemcpyDeviceToHost)); s.push_back(r);
        }
        uint64_t endp; CK(cudaMemcpy(&endp, sink, 8, cudaMemcpyDeviceToHost));
        size_t steps = (warm + hops) % n; ok &= endp == dbase + ord[steps] * stride;
        std::sort(s.begin(), s.end());
        xs.push_back(hops); ys.push_back((double)s[s.size() / 2]);
      }
      char ex[200]; snprintf(ex, sizeof ex, "\"unit\": \"total cyc vs hops (median of 5 launches)\", \"end_ok\": %d, \"spread_note\": \"\"", ok);
      char tag[96]; snprintf(tag, sizeof tag, "chase.%s.%s", rn[row], ln[v]); fit(tag, xs, ys, ex);
    }
  }
  // ---- prefetch ----
  CK(cudaMemset(buf, 0, BUF));
  void (*kp[4])(char*, size_t, int, ll*) = {k_pf<0>, k_pf<1>, k_pf<2>, k_pf<3>};
  const char* pn[4] = {"none", "prefetch.global.L1", "prefetch.global.L1::32B.valid_addr", "prefetch.global.L2"};
  int ds[8] = {0, 100, 200, 400, 600, 800, 1200, 2000};
  for (int src = 0; src < 2; ++src) {
    for (int p = 0; p < 4; ++p) {
      std::vector<ll> iss, b2b;
      for (int di = 0; di < 8; ++di) {
        std::vector<ll> lat;
        for (int t = 0; t < 2; ++t) {
          // fresh lines each launch: offset by launch so L1 never holds them
          char* base = buf + ((size_t)(src * 64 + p * 16 + di * 2 + t) << 18);
          if (src == 0) { k_touch<<<264, 256>>>((const uint4*)base, (64 * 4096) / 16, sink); CK(cudaDeviceSynchronize()); }
          else flush();
          kp[p]<<<1, 32>>>(base, 4096, ds[di], res);
          CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
          std::vector<ll> h(PT * 3 + 1); CK(cudaMemcpy(h.data(), res, h.size() * 8, cudaMemcpyDeviceToHost));
          for (int i = 1; i < PT; ++i) { lat.push_back(h[i * 3]); iss.push_back(h[i * 3 + 1]); }
          b2b.push_back(h[PT * 3]);
        }
        char ex[160]; snprintf(ex, sizeof ex, "\"src\": \"%s\", \"insn\": \"%s\", \"d\": %d", src ? "HBM" : "L2", pn[p], ds[di]);
        char tag[128]; snprintf(tag, sizeof tag, "pf.%s.%s.d%d", src ? "HBM" : "L2", pn[p], ds[di]); stats(tag, lat, ex);
      }
      char ex[160]; snprintf(ex, sizeof ex, "\"src\": \"%s\", \"insn\": \"%s\"", src ? "HBM" : "L2", pn[p]);
      char tag[128]; snprintf(tag, sizeof tag, "pf_issue.%s.%s", src ? "HBM" : "L2", pn[p]); stats(tag, iss, ex);
      snprintf(tag, sizeof tag, "pf_b2b32.%s.%s", src ? "HBM" : "L2", pn[p]); stats(tag, b2b, ex);
    }
  }
  return 0;
}
"""

if __name__ == "__main__":
    main_cli(SRC, "ld", sass_kernels=["k_chase", "k_pf"], sass_grep=["LDG", "CCTL", "LDS", "PREF", "LD."])
