"""isa_move_tma: per-instruction cost of a 2 KB TMA tile load (L2-resident source)
under the different ways of pointing a TMA at a new tensor.

Variants (one warp, lane 0 issues and times with %clock64):
  plain      cp.async.bulk.tensor.2d from a by-value __grid_constant__ descriptor
  ovr_addr   SM107 .override::global_address (by-value descriptor, new base per load)
  ovr_dims   SM107 .override::global_address.override::global_dim_stride
  gdesc_warm descriptor in global memory (&descs[0]), same one every time
  gdesc_cold descriptor in global memory, a different never-used copy every time
  retarget   SM100: tensormap.replace.global_address on a smem image ->
             tensormap.cp_fenceproxy (warp, smem->global slot, release.gpu) ->
             fence.proxy.tensormap::generic.acquire.gpu -> TMA through the slot
  retarget2  as retarget, also replacing global_dim (what ovr_dims does)

Per variant: issue (cycles lane 0 spends from before the op to after it; for
retarget the whole sequence), complete (op start -> mbarrier phase flip
observed by try_wait), and b2b (16 back-to-back issues into 16 buffers: issue
interval and the time to the last byte). Box 32 x 16 fp32 = 2 KB.
usage: python isa_move_tma.py [reps]
"""

from isa_move_util import main_cli

SRC = r"""
constexpr int TROWS = 16, TK = 32, TILE = TROWS * TK, NT = 8, TRIALS = 64, NB = 16;

template <int V>
__device__ __forceinline__ void issue(const CUtensorMap* desc, uint64_t* bar, float* dst, const float* X, int j) {
  uint32_t d = smem_u32(dst), b = smem_u32(bar);
  if (V == 0 || V == 3 || V == 4 || V == 5 || V == 6) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(d), "l"(desc), "r"(0), "r"(V >= 3 ? 0 : j * TROWS), "r"(b) : "memory");
  } else if (V == 1) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.override::global_address [%0], [%1, %2, {%3, %4}], [%5];"
                 :: "r"(d), "l"(desc), "l"(X + (size_t)j * TILE), "r"(0), "r"(0), "r"(b) : "memory");
  } else if (V == 2) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.override::global_address.override::global_dim_stride"
                 " [%0], [%1, %2, {%3, %4}, {%5}, %6, {%7, %7}], [%8];"
                 :: "r"(d), "l"(desc), "l"(X + (size_t)j * TILE), "h"((unsigned short)(TK - 1)), "h"((unsigned short)(TROWS - 1)),
                    "r"(TK * 4 / 16), "h"((unsigned short)0), "r"(0), "r"(b) : "memory");
  }
}

// SM100 retarget: lane 0 edits the smem image, warp copies it to the global slot with release, lane 0 acquires.
template <int V>
__device__ __forceinline__ void retarget(uint8_t* img, CUtensorMap* slot, const float* X, int j, int lane, uint64_t* st) {
  if (lane == 0) {
    asm volatile("tensormap.replace.tile.global_address.shared::cta.b1024.b64 [%0], %1;" :: "r"(smem_u32(img)), "l"(X + (size_t)j * TILE) : "memory");
    if (V == 6) asm volatile("tensormap.replace.tile.global_dim.shared::cta.b1024.b32 [%0], 1, %1;" :: "r"(smem_u32(img)), "r"(TROWS) : "memory");
  }
  __syncwarp();
  st[0] = clk();
  asm volatile("tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [%0], [%1], 128;"
               :: "l"(slot), "r"(smem_u32(img)) : "memory");
  st[1] = clk();
  if (lane == 0) asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"(slot) : "memory");
  st[2] = clk();
}

__device__ __forceinline__ uint32_t mbar_wait_count(uint64_t* b, uint32_t parity) {
  uint32_t n;
  asm volatile("{\n .reg .pred p;\n mov.u32 %0, 0;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n add.u32 %0, %0, 1;\n @!p bra W;\n}" : "=r"(n) : "r"(smem_u32(b)), "r"(parity) : "memory");
  return n;
}

template <int V>
__global__ void __launch_bounds__(32) k_tma(const __grid_constant__ CUtensorMap tm, CUtensorMap* gdescs, CUtensorMap* slots,
                                            const float* X, float* out, long long* res) {
  __shared__ alignas(128) float buf[NB][TILE];
  __shared__ alignas(128) uint8_t img[128];
  __shared__ alignas(8) uint64_t bar;
  int lane = threadIdx.x;
  if (lane == 0) { mbar_init(&bar, 1); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  if (lane < 32) ((uint32_t*)img)[lane] = ((const uint32_t*)&tm)[lane];
  __syncwarp();
  uint32_t phase = 0;
  // warm L2 with all tiles and the code path
  for (int j = 0; j < NT; ++j) {
    if (lane == 0) { mbar_expect(&bar, TILE * 4); issue<0>(&tm, &bar, buf[0], X, j); }
    mbar_wait(&bar, phase); phase ^= 1;
  }
  uint64_t st[3];
  long long* r = res;  // [TRIALS][6] issue, complete, s1, s2, s3, empty
  for (int pass = 0; pass < 2; ++pass) {
    for (int i = 0; i < TRIALS; ++i) {
      int j = i % NT;
      const CUtensorMap* desc = &tm;
      if (V == 3) desc = &gdescs[j];                       // warm: the 8 descriptors get reused
      if (V == 4) desc = &gdescs[NT + pass * TRIALS * (NB + 1) + i];  // cold: never touched before
      if (lane == 0) mbar_expect(&bar, TILE * 4);
      __syncwarp();
      uint64_t e0 = clk(); uint64_t e1 = clk();
      uint64_t t0 = clk();
      if (V >= 5) { retarget<V>(img, &slots[0], X, j, lane, st); desc = &slots[0]; }
      if (lane == 0) issue<V>(desc, &bar, buf[0], X, j);
      uint64_t t1 = clk();
      mbar_wait(&bar, phase); phase ^= 1;
      uint64_t t2 = clk();
      if (pass == 1 && lane == 0) {
        long long* q = r + i * 6;
        q[0] = t1 - t0; q[1] = t2 - t0; q[5] = e1 - e0;
        if (V >= 5) { q[2] = st[0] - t0; q[3] = st[1] - st[0]; q[4] = st[2] - st[1]; } else { q[2] = q[3] = q[4] = 0; }
      }
      __syncwarp();
    }
    // back-to-back: N in {1,2,4,8,16} issues to N buffers, one barrier for all bytes; slope over N
    for (int ni = 0; ni < 5; ++ni) {
      int N = 1 << ni;
      for (int i = 0; i < 8; ++i) {
        if (lane == 0) mbar_expect(&bar, N * TILE * 4);
        __syncwarp();
        uint64_t t0 = clk();
        for (int k = 0; k < N; ++k) {
          int j = (i + k) % NT;
          const CUtensorMap* desc = &tm;
          if (V == 3) desc = &gdescs[j];
          if (V == 4) desc = &gdescs[NT + pass * TRIALS * (NB + 1) + TRIALS + ((ni * 8 + i) * NB + k) % (NB * 8 + 1)];
          if (V >= 5) { retarget<V>(img, &slots[k], X, j, lane, st); desc = &slots[k]; }
          if (lane == 0) issue<V>(desc, &bar, buf[k], X, j);
        }
        uint64_t t1 = clk();
        uint32_t it = mbar_wait_count(&bar, phase); phase ^= 1;
        uint64_t t2 = clk();
        if (pass == 1 && lane == 0) { long long* q = res + TRIALS * 6 + (ni * 8 + i) * 3; q[0] = t1 - t0; q[1] = t2 - t0; q[2] = it; q[3 * 40] = t2 - t1; }
        __syncwarp();
      }
    }
  }
  // correctness: buf[k] holds tile (7 + k) % NT from the last b2b round
  for (int e = lane; e < NB * TILE; e += 32) out[e] = buf[e / TILE][e % TILE];
}

typedef long long ll;
int main() {
  const size_t NX = (size_t)NT * TILE + 65536;  // + 256 KB pad: override needs >=128 KB accessible after the address
  std::vector<float> hx(NX);
  for (size_t i = 0; i < NX; ++i) hx[i] = (float)i;
  float* X; CK(cudaMalloc(&X, NX * 4)); CK(cudaMemcpy(X, hx.data(), NX * 4, cudaMemcpyHostToDevice));
  float* out; CK(cudaMalloc(&out, NB * TILE * 4));
  ll* res; CK(cudaMalloc(&res, 4096 * 8));
  CUtensorMap tm;
  cuuint64_t gdim[2] = {TK, (cuuint64_t)NT * TROWS}; cuuint64_t gstr[1] = {TK * 4};
  cuuint32_t box[2] = {TK, TROWS}, es[2] = {1, 1};
  CKD(cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, X, gdim, gstr, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                             CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  // per-tile descriptors (for the global-descriptor variants): base = tile j, 16 rows
  const int NDESC = NT + 2 * TRIALS * (NB + 1) + TRIALS + NB * 8 + 256;
  std::vector<CUtensorMap> hd(NDESC);
  for (int d = 0; d < NDESC; ++d) {
    int j = d < NT ? d : 0;
    cuuint64_t gd[2] = {TK, TROWS};
    CKD(cuTensorMapEncodeTiled(&hd[d], CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, X + (size_t)j * TILE, gd, gstr, box, es,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  }
  CUtensorMap *gdescs, *slots;
  CK(cudaMalloc(&gdescs, NDESC * sizeof(CUtensorMap))); CK(cudaMalloc(&slots, NB * sizeof(CUtensorMap)));
  const char* names[7] = {"plain", "ovr_addr", "ovr_dims", "gdesc_warm", "gdesc_cold", "retarget", "retarget2"};
  void (*ks[7])(CUtensorMap, CUtensorMap*, CUtensorMap*, const float*, float*, ll*) = {
      k_tma<0>, k_tma<1>, k_tma<2>, k_tma<3>, k_tma<4>, k_tma<5>, k_tma<6>};
  for (int v = 0; v < 7; ++v) {
    // cold descriptors: the variant-4 copies point at tile 0 (coords 0); fill with tile-correct copies
    std::vector<CUtensorMap> hh = hd;
    if (v == 4) for (int d = NT; d < NDESC; ++d) hh[d] = hd[0];
    CK(cudaMemcpy(gdescs, hh.data(), NDESC * sizeof(CUtensorMap), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(slots, &tm, sizeof(CUtensorMap), cudaMemcpyHostToDevice));
    CK(cudaMemset(out, 0, NB * TILE * 4));
    ks[v]<<<1, 32>>>(tm, gdescs, slots, X, out, res);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<ll> h(4096); CK(cudaMemcpy(h.data(), res, 4096 * 8, cudaMemcpyDeviceToHost));
    std::vector<float> ho(NB * TILE); CK(cudaMemcpy(ho.data(), out, NB * TILE * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int k = 0; k < NB; ++k) {
      int j = (v == 4) ? 0 : (7 + k) % NT;  // cold copies all target tile 0
      for (int e = 0; e < TILE; ++e) if (ho[k * TILE + e] != (float)(j * TILE + e)) ++bad;
    }
    std::vector<ll> a, b, s1, s2, s3, emp;
    for (int i = 0; i < TRIALS; ++i) { a.push_back(h[i*6]); b.push_back(h[i*6+1]); s1.push_back(h[i*6+2]); s2.push_back(h[i*6+3]); s3.push_back(h[i*6+4]); emp.push_back(h[i*6+5]); }
    std::vector<double> xn, yi, yc; double polls = 0, waitc = 0;
    for (int ni = 0; ni < 5; ++ni) {
      std::vector<ll> bi, bc;
      for (int i = 0; i < 8; ++i) { ll* q = &h[TRIALS*6 + (ni*8+i)*3]; bi.push_back(q[0]); bc.push_back(q[1]); if (ni == 4) { polls += q[2]; waitc += q[120]; } }
      xn.push_back(1 << ni); yi.push_back(med(bi)); yc.push_back(med(bc));
    }
    char ex[128]; snprintf(ex, sizeof ex, "\"variant\": \"%s\", \"bad\": %d", names[v], bad);
    char tag[64];
    snprintf(tag, sizeof tag, "%s.issue", names[v]); stats(tag, a, ex);
    snprintf(tag, sizeof tag, "%s.complete", names[v]); stats(tag, b, ex);
    if (v >= 5) {
      snprintf(tag, sizeof tag, "%s.replace", names[v]); stats(tag, s1, ex);
      snprintf(tag, sizeof tag, "%s.cp_fenceproxy", names[v]); stats(tag, s2, ex);
      snprintf(tag, sizeof tag, "%s.acquire", names[v]); stats(tag, s3, ex);
    }
    snprintf(tag, sizeof tag, "%s.clk_overhead", names[v]); stats(tag, emp, ex);
    snprintf(tag, sizeof tag, "%s.issueN_span_vs_N", names[v]); fit(tag, xn, yi, ex);
    snprintf(tag, sizeof tag, "%s.completeN_vs_N", names[v]); fit(tag, xn, yc, ex);
    printf("{\"case\": \"%s.poll_period\", \"cyc_per_try_wait\": %.1f}\n", names[v], waitc / polls);
  }
  return 0;
}
"""

if __name__ == "__main__":
    main_cli(SRC, "tma", sass_kernels=["k_tma"], sass_grep=["UTMALDG", "UTMA", "CS2R", "UBLKCP", "FENCE", "TMACP", "UTMACCTL", "UTMACMDFLUSH", "SYNCS"])
