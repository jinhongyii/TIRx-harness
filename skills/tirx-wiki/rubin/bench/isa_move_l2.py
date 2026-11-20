"""isa_move_l2: L2 hint instructions and tensormap allocation class, per instruction.

A) pointer chase, L2-hit row (16 MB random, warmed with ld.global.cg, 2048 hops, one thread):
   ld.global.u64 vs ld.global.L2::cache_hint.u64 (createpolicy evict_first / evict_last, 1.0)
   vs ld.global.L1::no_allocate.u64 -> cycles per hop. (ld.global.L2::evict_last as a qualifier
   is rejected by ptxas 13.5 for .u64: it requires .v8.b32/.v4.b64.)
B) issue cost (clock64 around one op, 32 trials) and back-to-back cost (32 ops to 32 lines):
   createpolicy.fractional.L2::evict_last.b64, applypriority.global.L2::evict_normal [a], 128.
C) tensormap allocation class on a smem descriptor image (lane 0, clock64 around one op):
   tensormap.replace.tile.global_address{,.alloc_large,.alloc_small,.alloc_same}.shared::cta.b1024.b64,
   tensormap.replace.tile.alloc_large.shared::cta.b1024 (no field), tensormap.query.alloc_class_large.global (on the slot, i.e. the previous trial's descriptor);
   then the descriptor is published (cp_fenceproxy + acquire) and a 2 KB TMA load timed issue -> flip
   for a small-class vs a large-class descriptor (both from L2).
usage: python isa_move_l2.py [reps]
"""

from isa_move_util import main_cli

SRC = r"""
template <int V>
__global__ void k_chase(uint64_t start, int hops, long long* res, uint64_t* sink) {
  uint64_t p = start, pol = 0;
  if (V == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  if (V == 2) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  uint64_t t0 = clk();
#pragma unroll 8
  for (int i = 0; i < hops; ++i) {
    if (V == 0) asm volatile("ld.global.u64 %0, [%1];" : "=l"(p) : "l"(p) : "memory");
    else if (V <= 2) asm volatile("ld.global.L2::cache_hint.u64 %0, [%1], %2;" : "=l"(p) : "l"(p), "l"(pol) : "memory");
    else asm volatile("ld.global.L1::no_allocate.u64 %0, [%1];" : "=l"(p) : "l"(p) : "memory");
  }
  uint64_t t1 = clk();
  res[0] = (long long)(t1 - t0); sink[0] = p;
}

__global__ void k_touch(const uint4* a, size_t n, uint64_t* sink) {
  uint64_t acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a + i));
    acc += v.x;
  }
  if (acc == 12345) sink[1] = acc;
}

__global__ void k_hint_issue(char* base, long long* res) {
  uint64_t pol = 0;
  for (int i = 0; i < 32; ++i) {
    uint64_t a = (uint64_t)(base + i * 128);
    uint64_t t0 = clk();
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol) :: "memory");
    uint64_t t1 = clk();
    asm volatile("applypriority.global.L2::evict_normal [%0], 128;" :: "l"(a) : "memory");
    uint64_t t2 = clk();
    res[i * 2] = (long long)(t1 - t0); res[i * 2 + 1] = (long long)(t2 - t1);
  }
  uint64_t t0 = clk();
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("applypriority.global.L2::evict_normal [%0], 128;" :: "l"((uint64_t)(base + 8192 + i * 128)) : "memory");
  uint64_t t1 = clk();
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(base + 16384 + i * 128)) : "memory");
  uint64_t t2 = clk();
  res[64] = (long long)(t1 - t0); res[65] = (long long)(t2 - t1); res[66] = (long long)pol;
}

constexpr int TROWS = 16, TK = 32, TILE = TROWS * TK, TR = 32;
#ifndef QUERY_FORM
#define QUERY_FORM 1
#endif
#if QUERY_FORM == 1
// the .shared::cta form is rejected by ptxas 13.5 ("Arguments mismatch"); query the published global slot
#define QUERY(dst, g) asm volatile("{\n .reg .pred q;\n tensormap.query.alloc_class_large.global.b1024 q, [%1];\n selp.u32 %0, 1, 0, q;\n}" : "=r"(dst) : "l"(g) : "memory")
#else
#define QUERY(dst, im) (dst = 0xffffffffu)
#endif
__global__ void __launch_bounds__(32) k_alloc(const __grid_constant__ CUtensorMap tm, CUtensorMap* slot, const float* X,
                                              float* out, long long* res) {
  __shared__ alignas(128) float buf[TILE];
  __shared__ alignas(128) uint8_t img[128];
  __shared__ alignas(8) uint64_t bar;
  int lane = threadIdx.x;
  if (lane == 0) mbar_init(&bar, 1);
  ((uint32_t*)img)[lane] = ((const uint32_t*)&tm)[lane];
  __syncwarp();
  uint32_t ph = 0, im = smem_u32(img);
  uint64_t xa = (uint64_t)X;
  for (int pass = 0; pass < 2; ++pass)
  for (int i = 0; i < TR; ++i) {
    long long q[9];
    if (lane == 0) {
      uint64_t t0 = clk();
      asm volatile("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%0], %1;" :: "r"(im), "l"(xa) : "memory");
      uint64_t t1 = clk();
      asm volatile("tensormap.replace.tile.global_address.alloc_small.shared::cta.b1024.b64 [%0], %1;" :: "r"(im), "l"(xa) : "memory");
      uint64_t t2 = clk();
      asm volatile("tensormap.replace.tile.global_address.alloc_same.shared::cta.b1024.b64 [%0], %1;" :: "r"(im), "l"(xa) : "memory");
      uint64_t t3 = clk();
      asm volatile("tensormap.replace.tile.global_address.alloc_large.shared::cta.b1024.b64 [%0], %1;" :: "r"(im), "l"(xa) : "memory");
      uint64_t t4 = clk();
      asm volatile("tensormap.replace.tile.alloc_small.shared::cta.b1024 [%0];" :: "r"(im) : "memory");
      uint64_t t5 = clk();
      asm volatile("tensormap.replace.tile.alloc_large.shared::cta.b1024 [%0];" :: "r"(im) : "memory");
      uint64_t t6 = clk();
      uint32_t isl;
      QUERY(isl, slot);
      uint64_t t7 = clk();
      if (i & 1) asm volatile("tensormap.replace.tile.alloc_small.shared::cta.b1024 [%0];" :: "r"(im) : "memory");
      q[0] = t1 - t0; q[1] = t2 - t1; q[2] = t3 - t2; q[3] = t4 - t3; q[4] = t5 - t4; q[5] = t6 - t5; q[6] = t7 - t6; q[7] = isl;
    }
    __syncwarp();
    asm volatile("tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [%0], [%1], 128;"
                 :: "l"(slot), "r"(im) : "memory");
    if (lane == 0) {
      asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"(slot) : "memory");
      uint32_t isl2;
      QUERY(isl2, slot);
      mbar_expect(&bar, TILE * 4);
      uint64_t t0 = clk();
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   :: "r"(smem_u32(buf)), "l"(slot), "r"(0), "r"(0), "r"(smem_u32(&bar)) : "memory");
      mbar_wait(&bar, ph);
      uint64_t t1 = clk();
      q[8] = (long long)(t1 - t0);
      if (pass == 1) { for (int k = 0; k < 8; ++k) res[i * 10 + k] = q[k]; res[i * 10 + 8] = q[8]; res[i * 10 + 9] = isl2; }
    }
    ph ^= 1;
    __syncwarp();
  }
  for (int e = lane; e < TILE; e += 32) out[e] = buf[e];
}

typedef long long ll;
int main() {
  srand(1);
  ll* res; CK(cudaMalloc(&res, 4096 * 8));
  uint64_t* sink; CK(cudaMalloc(&sink, 64));
  const size_t BUF = (size_t)32 << 20;
  char* buf; CK(cudaMalloc(&buf, BUF));
  uint64_t dbase = (uint64_t)buf;
  // A) chase
  size_t n = 131072, stride = 128; int hops = 2048;
  std::vector<size_t> ord(n); for (size_t i = 0; i < n; ++i) ord[i] = i;
  for (size_t i = n - 1; i > 0; --i) std::swap(ord[i], ord[rand() % (i + 1)]);
  std::vector<uint64_t> h(BUF / 8, 0);
  for (size_t i = 0; i < n; ++i) h[ord[i] * stride / 8] = dbase + ord[(i + 1) % n] * stride;
  CK(cudaMemcpy(buf, h.data(), BUF, cudaMemcpyHostToDevice));
  void (*kc[4])(uint64_t, int, ll*, uint64_t*) = {k_chase<0>, k_chase<1>, k_chase<2>, k_chase<3>};
  const char* cn[4] = {"ld.global", "ld.global.L2::cache_hint(evict_first)", "ld.global.L2::cache_hint(evict_last)", "ld.global.L1::no_allocate"};
  for (int v = 0; v < 4; ++v) {
    std::vector<ll> s;
    for (int t = 0; t < 5; ++t) {
      k_touch<<<264, 256>>>((const uint4*)buf, n * stride / 16, sink); CK(cudaDeviceSynchronize());
      kc[v]<<<1, 1>>>(dbase + ord[0] * stride, hops, res, sink);
      CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
      ll r; CK(cudaMemcpy(&r, res, 8, cudaMemcpyDeviceToHost)); s.push_back(r * 100 / hops);
    }
    uint64_t endp; CK(cudaMemcpy(&endp, sink, 8, cudaMemcpyDeviceToHost));
    char ex[160]; snprintf(ex, sizeof ex, "\"unit\": \"cyc/hop x100\", \"end_ok\": %d", (int)(endp == dbase + ord[hops % n] * stride));
    char tag[96]; snprintf(tag, sizeof tag, "chase.L2_hit.%s", cn[v]); stats(tag, s, ex);
  }
  // B) hint issue
  {
    k_hint_issue<<<1, 1>>>(buf, res); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<ll> hh(67); CK(cudaMemcpy(hh.data(), res, 67 * 8, cudaMemcpyDeviceToHost));
    std::vector<ll> a, b; for (int i = 0; i < 32; ++i) { a.push_back(hh[i * 2]); b.push_back(hh[i * 2 + 1]); }
    stats("issue.createpolicy.fractional.L2::evict_last", a); stats("issue.applypriority.L2::evict_normal", b);
    stats("b2b32_total.applypriority", std::vector<ll>{hh[64]}); stats("b2b32_total.prefetch.global.L2", std::vector<ll>{hh[65]});
  }
  // C) alloc class
  {
    float* X = (float*)buf;
    std::vector<float> hx(TILE); for (int i = 0; i < TILE; ++i) hx[i] = (float)i;
    CK(cudaMemcpy(X, hx.data(), TILE * 4, cudaMemcpyHostToDevice));
    CUtensorMap tm;
    cuuint64_t gdim[2] = {TK, TROWS}; cuuint64_t gstr[1] = {TK * 4};
    cuuint32_t box[2] = {TK, TROWS}, es[2] = {1, 1};
    CKD(cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, X, gdim, gstr, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                               CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    CUtensorMap* slot; CK(cudaMalloc(&slot, 128));
    float* out; CK(cudaMalloc(&out, TILE * 4)); CK(cudaMemset(out, 0, TILE * 4));
    k_alloc<<<1, 32>>>(tm, slot, X, out, res); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<ll> hh(TR * 10); CK(cudaMemcpy(hh.data(), res, hh.size() * 8, cudaMemcpyDeviceToHost));
    std::vector<float> ho(TILE); CK(cudaMemcpy(ho.data(), out, TILE * 4, cudaMemcpyDeviceToHost));
    int bad = 0; for (int e = 0; e < TILE; ++e) if (ho[e] != (float)e) ++bad;
    const char* nm[7] = {"replace.global_address", "replace.global_address.alloc_small", "replace.global_address.alloc_same",
                         "replace.global_address.alloc_large", "replace.alloc_small(no field)", "replace.alloc_large(no field)", "query.alloc_class_large"};
    char ex[64]; snprintf(ex, sizeof ex, "\"bad\": %d", bad);
    for (int k = 0; k < 7; ++k) { std::vector<ll> s; for (int i = 0; i < TR; ++i) s.push_back(hh[i * 10 + k]); char tag[96]; snprintf(tag, sizeof tag, "issue.%s", nm[k]); stats(tag, s, ex); }
    std::vector<ll> sm, lg; int ql = 0;
    for (int i = 0; i < TR; ++i) { (hh[i * 10 + 9] ? lg : sm).push_back(hh[i * 10 + 8]); ql += hh[i * 10 + 7]; }
    printf("{\"case\": \"query_after_alloc_large\", \"true_count\": %d, \"of\": %d}\n", ql, TR);
    if (!sm.empty()) stats("tma_complete.small_class_desc", sm, ex);
    if (!lg.empty()) stats("tma_complete.large_class_desc", lg, ex);
  }
  return 0;
}
"""

if __name__ == "__main__":
    main_cli(SRC, "l2", sass_kernels=["k_chase", "k_hint_issue", "k_alloc"],
             sass_grep=["LDG", "CCTL", "APPLY", "POLICY", "UTMALDG", "STS", "LDS", "ATOMG", "PLOP", "UTMACCTL"])
