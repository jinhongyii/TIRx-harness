"""isa_move_iket: the same L1-hit pointer chase as isa_move_ld.py, written in TIRx, timed with
clock64 AND an IKET range around the identical region, side by side.

Kernel (1 warp, every lane chases the same chain; lane 0's numbers reported): warm lap, then
  t0 = clock64; tok = iket.range_start("chase"); p = chase(p, hops); iket.range_end(tok); t1 = clock64
hops in {0, 256, 1024, 4096}: hops = 0 is the calibration of both methods (empty region).
The chase body is an inline-asm device function (T.cuda.func_call) so nothing is folded.
usage:  python isa_move_iket.py            (replays itself under run-iket, then parses the JSON trace)
        python isa_move_iket.py plain      (clock64 only, ordinary compile)
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

from common import emit, from_source

CHASE_SRC = r"""
__device__ __forceinline__ unsigned long long mv_chase(unsigned long long p, int hops) {
  #pragma unroll 8
  for (int i = 0; i < hops; ++i) asm volatile("ld.global.u64 %0, [%1];" : "=l"(p) : "l"(p) : "memory");
  return p;
}
"""
NODES = 64
HOPS = [0, 256, 1024, 4096]


def kernel(hops: int):
    return from_source(f"""
@T.function
def chase_iket(buf: T.Tensor(({NODES * 16},), "uint64"), res: T.Tensor((32, 4), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    tid = T.cuda.thread_idx("x")
    p = T.alloc_local((1,), "uint64")
    t0 = T.alloc_local((1,), "int64")
    tok = T.alloc_local((1,), "uint32")
    p[0] = buf[0]
    p[0] = T.cuda.func_call("mv_chase", p[0], T.int32({NODES}), {CHASE_SRC!r}, ty="uint64")
    t0[0] = T.cuda.mov_sreg(64, "clock64")
    tok[0] = T.cuda.iket.range_start("chase{hops}")
    p[0] = T.cuda.func_call("mv_chase", p[0], T.int32({hops}), {CHASE_SRC!r}, ty="uint64")
    T.evaluate(T.cuda.iket.range_end(tok[0]))
    res[tid, 0] = T.cuda.mov_sreg(64, "clock64") - t0[0]
    res[tid, 1] = T.int64(p[0])
""")


def make_buf():
    import torch
    rng = np.random.default_rng(1)
    order = rng.permutation(NODES)
    buf = torch.zeros(NODES * 16, dtype=torch.int64, device="cuda")  # one node per 128 B line
    base = buf.data_ptr()
    host = np.zeros(NODES * 16, dtype=np.int64)
    for i in range(NODES):
        host[order[i] * 16] = base + int(order[(i + 1) % NODES]) * 128
    buf.copy_(torch.from_numpy(host))
    # start must be the first node in order: rotate so buf[0] holds the pointer to node order[1]... simpler:
    return buf, order, base


def run_all(use_iket: bool):
    import torch
    import tvm_tirx
    from tvm_tirx.backend.cuda import iket

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_107a"})
    buf, order, base = make_buf()
    out = {}
    for hops in HOPS:
        mod = tvm_tirx.IRModule({"main": kernel(hops)})
        ex = iket.IketProfiler().compile(mod, target=target) if use_iket else tvm_tirx.compile(mod, target=target, pipeline="tirx")
        res = torch.zeros(32, 4, dtype=torch.int64, device="cuda")
        samples = []
        for _ in range(5):
            ex(buf.view(torch.uint64) if hasattr(torch, "uint64") else buf, res)
            torch.cuda.synchronize()
            samples.append(int(res[0, 0].item()))
        out[hops] = samples
        emit({"bench": "iket_chase", "method": "clock64", "iket_compiled": use_iket, "hops": hops,
              "clock64_cyc": samples, "median": int(np.median(samples))})
    return out


def parse_trace(path: Path):
    data = json.loads(path.read_text())
    return data


def main_iket():
    run_all(True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plain":
        run_all(False)
        sys.exit(0)
    from tvm_tirx.backend.cuda import iket
    outdir = Path(os.environ.get("IKET_OUT", "/tmp/isa_move_iket_out"))
    result = iket.run(main_iket, output_dir=outdir, postprocess="json", clobber=True)
    for tj in result.json_traces:
        print(json.dumps({"bench": "iket_chase", "trace_json": str(tj), "bytes": tj.stat().st_size}), flush=True)
        d = json.loads(tj.read_text())
        # dump the structure head so the format can be inspected
        print(json.dumps({"bench": "iket_chase", "trace_head": json.dumps(d)[:3000]}), flush=True)
