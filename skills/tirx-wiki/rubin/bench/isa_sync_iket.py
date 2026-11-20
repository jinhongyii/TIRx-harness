"""ISA sync: IKET cross-check of the fence latency (lat_s) rows, side by side with clock64.

TVMScript kernel (1 thread): for rep in 0..2 { tok[0] = prof.range_start(name); t0 = clock64;
v = func_call(<the same asm volatile loop as isa_sync_fence.py lat_s: ITERS x (ld.volatile.shared;
st.volatile.shared v+1; FENCE)>); res[rep] = clock64 - t0; prof.range_end(tok[0]) }.
So the IKET range and the clock64 pair bracket exactly the same loop (the IKET range also brackets the two
clock reads). Calibration: 'empty' = the same with ITERS = 0 (no loop body) -> fixed overhead of each method.
Compiled with IketProfiler.compile, run under tvm_tirx.backend.cuda.iket.run(postprocess="json").
Usage: python isa_sync_iket.py [out_dir]
"""
import glob
import json
import os
import sys

import numpy as np

import tvm_tirx
from tvm_tirx.backend.cuda import iket
from tvm_tirx.backend.cuda.iket import IketProfiler
from tvm_tirx.script import tirx as T

from isa_sync_fence import FENCES

NAMES = ["none", "proxy_async_cta", "async_rel_cta", "async_rdrel", "proxy_async", "alias_acq_sys",
         "alias_rdrel_sys", "proxy_alias", "alias_rel_sys"]
ITERS = {n: (200 if n in ("proxy_alias", "alias_rel_sys") else 1000) for n in NAMES}


def dev_src(name):
    return ("__device__ __forceinline__ unsigned lat_%s(unsigned* p, int iters) {"
            " unsigned a = (unsigned)__cvta_generic_to_shared(p), v = 0;"
            " for (int i = 0; i < iters; ++i) {"
            ' asm volatile("ld.volatile.shared.u32 %%0, [%%1];" : "=r"(v) : "r"(a) : "memory");'
            ' asm volatile("st.volatile.shared.u32 [%%0], %%1;" :: "r"(a), "r"(v + 1) : "memory");'
            ' asm volatile("%s" ::: "memory"); }'
            " return v; }") % (name, FENCES[name])


def kernel(prof, name, iters):
    src = f"""
@T.function
def k(res: T.Tensor((8,), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    tid = T.cuda.thread_idx("x")
    sm = T.alloc_shared((64,), "uint32", align=128)
    t0 = T.alloc_local((1,), "int64")
    v = T.alloc_local((1,), "uint32")
    tok = T.alloc_local((1,), "uint32")
    if tid == 0:
        sm[0] = T.uint32(0)
        for rep in T.serial(3):
            tok[0] = prof.range_start("{name}_{iters}")
            t0[0] = T.cuda.mov_sreg(64, "clock64")
            v[0] = T.cuda.func_call("lat_{name}", sm.ptr_to([0]), {iters}, DEV, ty="uint32")
            res[rep] = T.cuda.mov_sreg(64, "clock64") - t0[0]
            prof.range_end(tok[0])
        res[4] = T.int64(v[0])
"""
    return tvm_tirx.script.from_source(src, extra_vars={"T": T, "prof": prof, "DEV": dev_src(name)})


def main():
    import torch

    prof = IketProfiler()
    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_107a"})
    for name in NAMES:
        for iters in (0, ITERS[name]):
            if iters == 0 and name != "none":
                continue
            ex = prof.compile(kernel(prof, name, iters), target)
            res = torch.zeros(8, dtype=torch.int64, device="cuda")
            for _ in range(3):
                ex(res)
                torch.cuda.synchronize()
            r = res.cpu().numpy()
            print(json.dumps({"bench": "isa_sync_iket", "part": "clock64", "fence": name, "iters": iters,
                              "clock64_cyc": r[:3].tolist(), "chain_ok": int(r[4]) == 3 * iters}), flush=True)


def parse(out_dir):
    files = glob.glob(os.path.join(out_dir, "**", "*.json"), recursive=True)
    print(json.dumps({"bench": "isa_sync_iket", "trace_files": files}), flush=True)
    for f in files:
        with open(f) as fh:
            data = json.load(fh)
        print(json.dumps({"bench": "isa_sync_iket", "file": os.path.basename(f),
                          "top_keys": list(data)[:20] if isinstance(data, dict) else type(data).__name__}), flush=True)
        txt = json.dumps(data)
        print(txt[:3000], flush=True)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "/root-vol/rubin-harness/isa_sync_iket_out"
    if "--compile-only" in sys.argv:
        prof = IketProfiler()
        target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_107a"})
        m = kernel(prof, "async_rdrel", 1000)
        ex = prof.compile(m, target)
        print("compiled", type(ex))
        sys.exit(0)
    res = iket.run(main, output_dir=out, postprocess="json", clobber=True)
    print(json.dumps({"bench": "isa_sync_iket", "json_traces": [str(p) for p in res.json_traces]}), flush=True)
    parse(out)
