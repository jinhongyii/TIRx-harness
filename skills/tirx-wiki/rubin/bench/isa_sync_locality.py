"""ISA sync 4: locality domains per instruction: pointer-chase load latency and per-SM read bandwidth from
own-domain localized memory, other-domain localized memory and default (cudaMalloc/torch) memory; cost of
reading %locality_domain_id; cost of two back-to-back %clock64 reads.

Allocation: b6_locality.alloc_domain (cuMemCreate with CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN).
Kernels are CUDA C++ (asm volatile PTX) compiled with nvcc -cubin and launched with the driver API.
Placement: a 200-CTA grid; the first CTA (atomic ticket) whose %locality_domain_id == want runs the
measurement, all others exit, so the measuring SM's domain is known (reported with its %smid).
- chase: 1 thread, idx = ld.global.cg.u32 [buf + idx] (L1 bypass); buffer = one word per 128-B line linked
  in a random cyclic order. 'L2' rows: 1 MB buffer (8192 lines), one full warm-up lap first. 'HBM' rows:
  1 GB buffer (8M lines, > 112 MB L2), chain visits <= 5.4k random lines, no warm-up (cold lines; includes
  TLB misses at random 2 MB pages). Chain lengths N = 256, 1024, 4096: cycles = slope of a linear fit
  (clock64 read only around each segment), intercept and R^2 reported; also total/N at N=4096
  (single clock64 pair around 4096 dependent loads, 1-cycle clock-pair overhead negligible). L2 is flushed
  (512 MB write) before every chase launch. Final index checked against the host.
- bw: 1 CTA x 32 warps on one SM; each thread keeps Q independent ld.global.cg.v4 in flight per step,
  streaming a contiguous 64 MB region (HBM). bytes/clk/SM = bytes / (clock64 end - start); sum checked.
- sreg: N x (mov.u32 %r, %locality_domain_id ; add) vs %smid vs nothing; slope over N.
Usage: python isa_sync_locality.py
"""
import ctypes
import json
import os

import numpy as np

from isa_sync_common import CU_HEADER, NVCC, OUT, sass_kernels
from b6_locality import _Dev, alloc_domain

SRC = CU_HEADER + r"""
__device__ unsigned ticket;
__device__ __forceinline__ uint32_t ldom() { uint32_t d; asm volatile("mov.u32 %0, %%locality_domain_id;" : "=r"(d)); return d; }
__device__ __forceinline__ uint32_t smid() { uint32_t d; asm volatile("mov.u32 %0, %%smid;" : "=r"(d)); return d; }
__device__ __forceinline__ bool elect(int want) {   // block-uniform
  __shared__ int go;
  if (threadIdx.x == 0) go = (ldom() == (uint32_t)want) && atomicAdd(&ticket, 1u) == 0u;
  __syncthreads();
  return go;
}
extern "C" __global__ void reset() { ticket = 0; }

extern "C" __global__ void chase(const uint32_t* buf, int want, int warm, long long* out) {
  if (!elect(want) || threadIdx.x) return;
  uint32_t idx = 0;
  for (int i = 0; i < warm; ++i) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(buf + idx) : "memory");
  const int Ns[3] = {256, 1024, 4096};
  for (int s = 0; s < 3; ++s) {
    long long t0 = clk();
    for (int i = 0; i < Ns[s]; ++i) asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(buf + idx) : "memory");
    asm volatile("add.u32 %0, %0, 0;" : "+r"(idx));
    long long t1;
    asm volatile("{ .reg .u32 z; and.b32 z, %1, 0; mov.u64 %0, %%clock64; }" : "=l"(t1) : "r"(idx) : "memory");
    out[s] = t1 - t0;
  }
  out[3] = idx; out[4] = smid(); out[5] = ldom();
}

extern "C" __global__ void __launch_bounds__(1024) bw(const uint4* buf, long long words_per_warp, int Q, int want, long long* out) {
  if (!elect(want)) return;
  int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const uint4* p = buf + (size_t)w * words_per_warp + l;
  long long steps = words_per_warp / 32 / Q;
  uint32_t acc = 0;
  __syncthreads();
  long long t0 = clk();
  for (long long s = 0; s < steps; ++s) {
    uint4 v[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) if (q < Q)
      asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v[q].x), "=r"(v[q].y), "=r"(v[q].z), "=r"(v[q].w)
                   : "l"(p + (s * Q + q) * 32) : "memory");
#pragma unroll
    for (int q = 0; q < 8; ++q) if (q < Q) acc += v[q].x + v[q].y + v[q].z + v[q].w;
  }
  __syncthreads();
  long long t1 = clk();
  atomicAdd((unsigned long long*)&out[2], (unsigned long long)acc);
  if (threadIdx.x == 0) { out[0] = t1 - t0; out[1] = smid(); out[3] = ldom(); }
}

extern "C" __global__ void sreg(int kind, long long* out) {
  uint32_t acc = 0;
  const int Ns[3] = {256, 1024, 4096};
  for (int s = 0; s < 3; ++s) {
    long long t0 = clk();
    for (int i = 0; i < Ns[s]; ++i) {
      uint32_t d = 0;
      if (kind == 1) asm volatile("mov.u32 %0, %%locality_domain_id;" : "=r"(d));
      else if (kind == 2) asm volatile("mov.u32 %0, %%smid;" : "=r"(d));
      asm volatile("add.u32 %0, %0, %1;" : "+r"(acc) : "r"(d));
    }
    long long t1;
    asm volatile("{ .reg .u32 z; and.b32 z, %1, 0; mov.u64 %0, %%clock64; }" : "=l"(t1) : "r"(acc) : "memory");
    out[s] = t1 - t0;
  }
  out[3] = acc;
}

extern "C" __global__ void clkpair(long long* out) {
  long long t0 = clk(); long long t1 = clk();
  out[0] = t1 - t0;
}
"""


def fit(ns, cyc):
    a, b = np.polyfit(ns, cyc, 1)
    pred = a * np.asarray(ns) + b
    ss = ((np.asarray(cyc) - pred) ** 2).sum()
    st = ((np.asarray(cyc) - np.mean(cyc)) ** 2).sum()
    return round(float(a), 2), round(float(b), 1), round(float(1 - ss / st), 6)


def main():
    import subprocess

    import torch
    from cuda.bindings import driver as drv

    torch.zeros(1, device="cuda")
    os.makedirs(OUT, exist_ok=True)
    cu, cubin = f"{OUT}/isa_sync_locality.cu", f"{OUT}/isa_sync_locality.cubin"
    open(cu, "w").write(SRC)
    r = subprocess.run([NVCC, "-cubin", "-O3", "-gencode=arch=compute_107a,code=sm_107a", "-o", cubin, cu],
                       capture_output=True, text=True)
    if r.returncode:
        print(json.dumps({"build_error": r.stderr[-2000:]}))
        return
    for k, ops in sass_kernels(cubin).items():
        if k in ("sreg", "clkpair"):
            print(json.dumps({"bench": "isa_sync_locality", "kernel": k,
                              "ops": [o for o in ops if any(t in o for t in ("S2R", "S2UR", "CS2R", "SR_"))]}), flush=True)
    err, mod = drv.cuModuleLoadData(open(cubin, "rb").read())
    fn = {n: drv.cuModuleGetFunction(mod, n.encode())[1] for n in ("reset", "chase", "bw", "sreg", "clkpair")}
    drv.cuFuncSetAttribute(fn["bw"], drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 0)
    out = torch.zeros(8, dtype=torch.int64, device="cuda")

    def launch(name, grid, block, args, types):
        drv.cuLaunchKernel(fn[name], grid, 1, 1, block, 1, 1, 0, 0, (tuple(args), tuple(types)), 0)
        torch.cuda.synchronize()

    def run(name, grid, block, args, types):
        launch("reset", 1, 1, (), ())
        out.zero_()
        launch(name, grid, block, list(args) + [out.data_ptr()], list(types) + [ctypes.c_void_p])
        return out.cpu().numpy().copy()

    V, I, LL = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
    # clock pair + sreg
    for rr in range(3):
        o = run("clkpair", 1, 1, [], [])
        print(json.dumps({"bench": "isa_sync_locality", "part": "clock64_pair", "cyc": int(o[0])}), flush=True)
    for kind, nm in ((0, "none"), (1, "locality_domain_id"), (2, "smid")):
        o = run("sreg", 1, 1, [kind], [I])
        a, b, r2 = fit([256, 1024, 4096], o[:3].astype(float))
        print(json.dumps({"bench": "isa_sync_locality", "part": "sreg", "sreg": nm, "cyc_per_iter_N4096": round(o[2] / 4096, 2), "cyc_per_read_slope": a,
                          "intercept": b, "r2": r2, "totals": o[:3].tolist()}), flush=True)

    G = 200
    sizes = {"L2_1MB": 1 << 20, "HBM_1GB": 1 << 30}
    bufs = {}
    for d in (0, 1):
        ptr, size, ordinal = alloc_domain(1 << 30, d)
        bufs[d] = torch.as_tensor(_Dev(ptr, 1 << 30), device="cuda")
        print(json.dumps({"bench": "isa_sync_locality", "alloc_domain": d, "ordinal": str(ordinal)}), flush=True)
    bufs["default"] = torch.empty((1 << 30) // 4, dtype=torch.int32, device="cuda")
    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")   # > 112 MB L2
    # pointer chase
    for tag, nbytes in sizes.items():
        nl = nbytes // 128
        g = torch.Generator().manual_seed(1)
        perm = torch.randperm(nl, generator=g)
        nxt = torch.empty(nl, dtype=torch.int64)
        nxt[perm] = torch.roll(perm, -1)          # line perm[i] -> perm[i+1]
        nxt_words = (nxt * 32).to(torch.int32).cuda()
        warm = nl if tag.startswith("L2") else 0
        # expected final index: start at line 0, follow warm + 256 + 1024 + 4096 links
        steps = warm + 256 + 1024 + 4096
        pos = np.where(perm.numpy() == 0)[0][0]
        exp = int(perm[(pos + steps) % nl]) * 32
        for want in (0, 1):
            for mem in ("own", "other", "default"):
                key = "default" if mem == "default" else (want if mem == "own" else 1 - want)
                b = bufs[key]
                b.view(-1, 32)[:nl, 0] = nxt_words
                torch.cuda.synchronize()
                for rep in range(2):
                    flush.add_(1)          # evict the chain lines from L2 (HBM rows start cold every rep)
                    torch.cuda.synchronize()
                    o = run("chase", G, 32, [b.data_ptr(), want, warm], [V, I, I])
                    a, c, r2 = fit([256, 1024, 4096], o[:3].astype(float))
                    print(json.dumps({"bench": "isa_sync_locality", "part": "chase", "level": tag, "sm_domain": want,
                                      "memory": mem, "rep": rep, "cyc_per_load_N4096": round(o[2] / 4096, 2), "cyc_per_load": a, "intercept": c, "r2": r2,
                                      "smid": int(o[4]), "ldom": int(o[5]), "correct": int(o[3]) == exp}), flush=True)
    # bandwidth
    for k in (0, 1):
        bufs[k].fill_(k + 1)
    bufs["default"].fill_(3)
    per_warp_words = (64 << 20) // 16 // 32
    for want in (0, 1):
        for mem in ("own", "other", "default"):
            key = "default" if mem == "default" else (want if mem == "own" else 1 - want)
            val = {0: 1, 1: 2, "default": 3}[key]
            for Q in (1, 2, 4, 8):
                for rep in range(2):
                    o = run("bw", G, 1024, [bufs[key].data_ptr(), per_warp_words, Q, want], [V, LL, I, I])
                    nbytes = 64 << 20
                    exp = (nbytes // 4 * val)
                    print(json.dumps({"bench": "isa_sync_locality", "part": "bw", "sm_domain": want, "memory": mem,
                                      "Q": Q, "rep": rep, "bytes_in_flight": 1024 * 16 * Q, "cycles": int(o[0]),
                                      "B_per_clk_per_SM": round(nbytes / o[0], 2), "smid": int(o[1]),
                                      "correct": int(o[2]) == exp}), flush=True)


if __name__ == "__main__":
    main()
