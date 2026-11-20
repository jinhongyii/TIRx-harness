"""isa_move_mcast: cluster-8 multicast TMA and multicast mbarrier arrive, per instruction.

One warp per CTA, cluster of 8 CTAs (portable size). Each trial:
  all CTAs arm their "full" barrier, cluster barrier (arrive.release / wait.acquire),
  every CTA reads ts = clock64 right after the cluster wait,
  CTA 0 lane 0 issues the op (t0 / t1 around it -> issue cost),
  every CTA spins on its own barrier and records tf - ts (flip seen at that receiver,
  relative to the cluster-barrier exit, which has the same skew for all variants),
  CTA 7 then does one remote arrive on CTA 0's ack barrier; CTA 0 records ack - t0
  (round trip; the return leg is the same for every variant, so deltas are exact).

Variants:
  tma_local   every CTA TMA-loads its own copy of the 2 KB tile (no multicast; reference)
  tma_mc16    CTA 0: cp.async.bulk.tensor ... .multicast::cluster (16-bit mask 0xff)
  tma_mc32    CTA 0: cp.async.bulk.tensor ... .multicast::cluster::32b (32-bit mask 0xff)
  arr_mc32_rel  CTA 0: mbarrier.arrive.release.cluster.shared::cluster.multicast::cluster::32b (mask 0xff)
  arr_mc32_rlx  same with .relaxed
  arr_mapa8     CTA 0: 8 x (mapa + mbarrier.arrive.release.cluster.shared::cluster)   [SM90/SM100 way]
  arr_fence_mapa8_rlx  CTA 0: fence.acq_rel.cluster + 8 x (mapa + mbarrier.arrive.relaxed.cluster) [best SM100 release-to-8]
  arr_mapa8_rlx        CTA 0: 8 x (mapa + relaxed arrive), no fence [SM100 equivalent of the relaxed multicast arrive]
  arr_local     every CTA: mbarrier.arrive.release.cta.shared::cta on its own barrier  [reference]
usage: python isa_move_mcast.py [reps]
"""

from isa_move_util import main_cli

SRC = r"""
constexpr int TROWS = 16, TK = 32, TILE = TROWS * TK, NC = 8, TRIALS = 48;

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t cta) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(cta)); return r; }
__device__ __forceinline__ void remote_arrive(uint32_t cl_addr) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(cl_addr) : "memory");
}

template <int V>
__global__ void __launch_bounds__(32) k_mc(const __grid_constant__ CUtensorMap tm, float* out, long long* res) {
  __shared__ alignas(128) float buf[TILE];
  __shared__ alignas(8) uint64_t full, ack;
  int lane = threadIdx.x; uint32_t rank = cta_rank();
  if (lane == 0) { mbar_init(&full, 1); mbar_init(&ack, 1); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  cluster_sync();
  uint32_t ph = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (int i = 0; i < TRIALS; ++i) {
      if (V <= 2 && lane == 0) mbar_expect(&full, TILE * 4);
      cluster_sync();
      uint64_t ts = clk(), t0 = 0, t1 = 0;
      if (lane == 0) {
        if (V == 0) {
          t0 = clk();
          asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                       :: "r"(smem_u32(buf)), "l"(&tm), "r"(0), "r"(0), "r"(smem_u32(&full)) : "memory");
          t1 = clk();
        } else if (V == 6) {
          t0 = clk();
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&full)) : "memory");
          t1 = clk();
        } else if (rank == 0) {
          t0 = clk();
          if (V == 1)
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
                         :: "r"(smem_u32(buf)), "l"(&tm), "r"(0), "r"(0), "r"(smem_u32(&full)), "h"((unsigned short)0xff) : "memory");
          else if (V == 2)
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster::32b [%0], [%1, {%2, %3}], [%4], %5;"
                         :: "r"(smem_u32(buf)), "l"(&tm), "r"(0), "r"(0), "r"(smem_u32(&full)), "r"(0xffu) : "memory");
          else if (V == 3)
            asm volatile("mbarrier.arrive.release.cluster.shared::cluster.multicast::cluster::32b.b64 _, [%0], 1, %1;"
                         :: "r"(smem_u32(&full)), "r"(0xffu) : "memory");
          else if (V == 4)
            asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.multicast::cluster::32b.b64 _, [%0], 1, %1;"
                         :: "r"(smem_u32(&full)), "r"(0xffu) : "memory");
          else if (V == 5) {
#pragma unroll
            for (int c = 0; c < NC; ++c) remote_arrive(mapa(smem_u32(&full), c));
          } else if (V == 7 || V == 8) {
            if (V == 7) asm volatile("fence.acq_rel.cluster;" ::: "memory");
#pragma unroll
            for (int c = 0; c < NC; ++c)
              asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(mapa(smem_u32(&full), c)) : "memory");
          }
          t1 = clk();
        }
      }
      mbar_wait_cluster(&full, ph);
      uint64_t tf = clk();
      if (rank == NC - 1 && lane == 0) remote_arrive(mapa(smem_u32(&ack), 0));
      uint64_t ta = 0;
      if (rank == 0) { mbar_wait_cluster(&ack, ph); ta = clk(); }
      ph ^= 1;
      if (pass == 1 && lane == 0) {
        long long* q = res + (i * NC + rank) * 4;
        q[0] = (long long)(tf - ts); q[1] = (long long)(t1 - t0); q[2] = rank == 0 ? (long long)(ta - t0) : 0; q[3] = 0;
      }
    }
  }
  cluster_sync();
  for (int e = lane; e < TILE; e += 32) out[rank * TILE + e] = buf[e];
}

typedef long long ll;
int main() {
  const size_t NX = TILE + 65536;
  std::vector<float> hx(NX); for (size_t i = 0; i < NX; ++i) hx[i] = (float)i;
  float* X; CK(cudaMalloc(&X, NX * 4)); CK(cudaMemcpy(X, hx.data(), NX * 4, cudaMemcpyHostToDevice));
  float* out; CK(cudaMalloc(&out, NC * TILE * 4));
  ll* res; CK(cudaMalloc(&res, TRIALS * NC * 4 * 8));
  CUtensorMap tm;
  cuuint64_t gdim[2] = {TK, TROWS}; cuuint64_t gstr[1] = {TK * 4};
  cuuint32_t box[2] = {TK, TROWS}, es[2] = {1, 1};
  CKD(cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, X, gdim, gstr, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                             CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  const char* names[9] = {"tma_local", "tma_mc16", "tma_mc32", "arr_mc32_rel", "arr_mc32_rlx", "arr_mapa8", "arr_local", "arr_fence_mapa8_rlx", "arr_mapa8_rlx"};
  void (*ks[9])(CUtensorMap, float*, ll*) = {k_mc<0>, k_mc<1>, k_mc<2>, k_mc<3>, k_mc<4>, k_mc<5>, k_mc<6>, k_mc<7>, k_mc<8>};
  for (int v = 0; v < 9; ++v) {
    CK(cudaMemset(out, 0, NC * TILE * 4));
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(NC); cfg.blockDim = dim3(32);
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NC; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    CK(cudaLaunchKernelEx(&cfg, ks[v], tm, out, res));
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<ll> h(TRIALS * NC * 4); CK(cudaMemcpy(h.data(), res, h.size() * 8, cudaMemcpyDeviceToHost));
    std::vector<float> ho(NC * TILE); CK(cudaMemcpy(ho.data(), out, ho.size() * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    if (v <= 2) for (int r = 0; r < NC; ++r) for (int e = 0; e < TILE; ++e) if (ho[r * TILE + e] != (float)e) ++bad;
    char ex[128]; snprintf(ex, sizeof ex, "\"variant\": \"%s\", \"bad\": %d", names[v], bad);
    char tag[96];
    std::vector<ll> iss, rtt, allf;
    for (int i = 0; i < TRIALS; ++i) { iss.push_back(h[(i * NC + 0) * 4 + 1]); rtt.push_back(h[(i * NC + 0) * 4 + 2]); }
    snprintf(tag, sizeof tag, "%s.issue_cta0", names[v]); stats(tag, iss, ex);
    snprintf(tag, sizeof tag, "%s.rtt_cta0_via_cta7", names[v]); stats(tag, rtt, ex);
    for (int r = 0; r < NC; ++r) {
      std::vector<ll> f; for (int i = 0; i < TRIALS; ++i) { f.push_back(h[(i * NC + r) * 4]); allf.push_back(h[(i * NC + r) * 4]); }
      snprintf(tag, sizeof tag, "%s.flip_after_sync.rank%d", names[v], r); stats(tag, f, ex);
    }
    snprintf(tag, sizeof tag, "%s.flip_after_sync.all", names[v]); stats(tag, allf, ex);
  }
  return 0;
}
"""

if __name__ == "__main__":
    main_cli(SRC, "mcast", sass_kernels=["k_mc"], sass_grep=["UTMALDG", "SYNCS", "UBLK", "MAPA", "MEMBAR", "FENCE"])
