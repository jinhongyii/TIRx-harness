"""Clock sanity checks for the isa_alu_* harness.

1. Cost of two back-to-back clock reads (clock64 -> CS2R SR_CLOCKLO 64-bit; clock() / %clock -> S2R or CS2R.32),
   one thread, with the SASS of the measured kernel.
2. clock64 rate vs CUDA-event wall time and nvidia-smi SM clock on long throughput runs, and how a single
   short run can mislead (why the benchmarks use the slope over 3 lengths)."""
import os
import subprocess
import tempfile

from isa_alu_util import CUOBJDUMP, PARTNERS, emit, nvcc_build, run_suite

B2B = r"""
#include <cstdio>
#include <cstdint>
__global__ void b2b64(long long* o) {
  long long a = clock64(); long long b = clock64(); long long c = clock64();
  o[0] = b - a; o[1] = c - b;
}
__global__ void b2b32(long long* o) {
  unsigned a, b, c;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(a)); asm volatile("mov.u32 %0, %%clock;" : "=r"(b));
  asm volatile("mov.u32 %0, %%clock;" : "=r"(c));
  o[0] = b - a; o[1] = c - b;
}
__global__ void glob(long long* o) {
  unsigned long long a, b;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(a)); asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(b));
  o[0] = b - a; o[1] = 0;
}
int main() {
  long long* d; cudaMalloc(&d, 16); long long h[2];
  const char* names[] = {"clock64_x2", "clock32_x2", "globaltimer_x2"};
  void (*ks[])(long long*) = {b2b64, b2b32, glob};
  for (int k = 0; k < 3; ++k) for (int r = 0; r < 5; ++r) {
    ks[k]<<<1, 1>>>(d); cudaMemcpy(h, d, 16, cudaMemcpyDeviceToHost);
    printf("{\"kernel\": \"%s\", \"rep\": %d, \"delta1\": %lld, \"delta2\": %lld}\n", names[k], r, h[0], h[1]);
  }
}
"""


def main():
    d = tempfile.mkdtemp()
    binary, _ = nvcc_build(B2B, d)
    for line in subprocess.run([binary], capture_output=True, text=True).stdout.splitlines():
        print(line, flush=True)
    sass = subprocess.run([CUOBJDUMP, "-sass", binary], capture_output=True, text=True).stdout
    for fn in sass.split("Function : ")[1:]:
        name = fn.split()[0]
        ops = [ln.split("*/")[1].strip().rstrip(";").strip() for ln in fn.splitlines()
               if "*/" in ln and ("CLOCK" in ln or "GLOBALTIMER" in ln or "S2UR" in ln)]
        emit({"sass_kernel": name, "clock_instrs": ops})

    V = {"viadd": dict(body='asm volatile("add.sat.s8x4 %0, %0, %1;" : "+r"(s[j]) : "r"(c0));'),
         "lop3": dict(body=PARTNERS["LOP3"]), "ffma2": dict(body=PARTNERS["FFMA2"])}
    cfgs = []
    for n in V:
        for k, w in ((8, 16), (1, 32)):
            for it in (64, 640, 20000):
                cfgs.append(dict(label=f"{n}:K{k}W{w}:it{it}", v=n, K=k, U=max(1, 64 // k), grid=0, block=32 * w, iters=it))
    recs, _ = run_suite("clk", V, cfgs, [0x3F81C305, 0x3F10F020, 0, 0, 0, 0, 0, 0x3FC00000])
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    emit({"nvidia_smi": subprocess.run(["nvidia-smi", "-i", dev, "--query-gpu=clocks.sm,clocks.max.sm", "--format=csv"],
                                         capture_output=True, text=True).stdout})
    for r in recs:
        if "label" in r:
            cyc = sorted(r["cyc_runs"])[1]
            us = sorted(r["event_us"])[1]
            ops = r["block"] * r["K"] * r["U"] * r["iters"]
            emit({"label": r["label"], "clock64_cyc": cyc, "event_us": us, "implied_MHz": round(cyc / us, 1),
                  "ops_per_clk_sm_clock64": round(ops / cyc, 2), "ops_per_clk_sm_event_at_1728MHz": round(ops / (us * 1728), 2)})
        else:
            emit(r)


if __name__ == "__main__":
    main()
