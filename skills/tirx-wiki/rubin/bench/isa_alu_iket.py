"""isa_alu_iket: the ALU rows of results_isa_alu.md re-timed in TIRx with clock64 AND an IKET range around the
identical timed region (side by side, no slope fitting).

Kernel per (variant, mode):
  load state; cta_sync; t0 = clock64; tok = iket.range_start(name); for it: <U*K ops>; iket.range_end(tok);
  cta_sync; t1 = clock64  (clock64 delta from thread 0 of each CTA)
Each op is a forceinline device function with the same asm volatile PTX as isa_alu_<item>.py, called through
T.cuda.func_call. Modes:
  lat : grid 1 x block 32 (one warp; every lane runs the same dependent chain), K=1, U=16, ITERS_LAT trips
  tp  : grid = #SMs x block 512 (16 warps), K=8 chains, U=8, ITERS_TP trips
"empty" (no op in the loop) calibrates both methods: it measures the loop + clock/IKET overhead.
usage: python isa_alu_iket.py          (replays itself under run-iket, parses the JSON trace)
       python isa_alu_iket.py plain    (clock64 only, ordinary compile)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

from common import emit, from_source

ITERS_LAT, ITERS_TP = 1024, 512
U_LAT, K_TP, U_TP = 16, 8, 8

HDR = ""  # NVRTC: no system headers; use builtin integer types
OPS = {
    # name: (state dtype, C body using s and c0..c5 -> new s)
    "empty": ("uint32", None),
    "lop3": ("uint32", 'asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(s) : "r"(c0), "r"(c1));'),
    "ffma2": ("uint64", 'asm volatile("fma.rn.f32x2 %0, %0, %1, %2;" : "+l"(s) : "l"(((unsigned long long)c1 << 32) | c0), "l"(((unsigned long long)c3 << 32) | c2));'),
    "R_mixed": ("uint32", 'asm volatile("{.reg .b64 y; fma.rn.f32x2.bf16x2.f32x2.f32x2 y, %1, %2, %3; add.rz.bf16x2.f32x2.f32x2 %0, y, %4;}" '
                          ': "=r"(s) : "r"(s), "l"(((unsigned long long)c1 << 32) | c0), "l"(((unsigned long long)c3 << 32) | c2), "l"(((unsigned long long)c5 << 32) | c4));'),
    "S_unpack_f2": ("uint32", 'asm volatile("{.reg .b32 lo, hi; .reg .b64 x; shl.b32 lo, %1, 16; and.b32 hi, %1, 0xffff0000; '
                              'mov.b64 x, {lo, hi}; fma.rn.f32x2 x, x, %2, %3; add.rz.f32x2 x, x, %4; mov.b64 {lo, hi}, x; '
                              'cvt.rz.bf16x2.f32 %0, hi, lo;}" : "=r"(s) : "r"(s), "l"(((unsigned long long)c1 << 32) | c0), '
                              '"l"(((unsigned long long)c3 << 32) | c2), "l"(((unsigned long long)c5 << 32) | c4));'),
    "R_add_s8x4": ("uint32", 'asm volatile("add.sat.s8x4 %0, %0, %1;" : "+r"(s) : "r"(c0));'),
    "S_vaddss4": ("uint32", 's = __vaddss4(s, c0);'),
    "R_max_s8x4": ("uint32", 'asm volatile("max.s8x4 %0, %0, %1;" : "+r"(s) : "r"(c2));'),
    "S_vmaxs4": ("uint32", 's = __vmaxs4(s, c2);'),
}
# constants: mixed g,b,r = (0.5,0.75),(0.25,-0.125),(0.375,0.5); int8 add constant 0x3F81C305 in c0 is not used
# by mixed (mixed uses c0..c5 as floats) -> int8 variants use their own prm (see PRM_INT8)
PRM_MIX = [0x3F000000, 0x3F400000, 0x3E800000, 0xBE000000, 0x3EC00000, 0x3F000000, 0, 0]
PRM_INT8 = [0x3F81C305, 0x3F10F020, 0, 0, 0, 0, 0, 0]


def fsrc(name):
    dt, body = OPS[name]
    ct = "unsigned long long" if dt == "uint64" else "unsigned int"
    b = body or ""
    return (HDR + f"__device__ __forceinline__ {ct} alu_{name}({ct} s, unsigned int c0, unsigned int c1, unsigned int c2, unsigned int c3, "
            f"unsigned int c4, unsigned int c5) {{ {b} return s; }}")


def kernel(name, mode, grid):
    dt, body = OPS[name]
    K, U, iters, block = (1, U_LAT, ITERS_LAT, 32) if mode == "lat" else (K_TP, U_TP, ITERS_TP, 512)
    nt = grid * block
    call = (f'        v[JJ] = T.cuda.func_call("alu_{name}", v[JJ], c0, c1, c2, c3, c4, c5, {fsrc(name)!r}, ty="{dt}")'
            if body else "")
    lines = "\n".join(call.replace("v[JJ]", f"v[{j}]") for _ in range(U) for j in range(K)) if body else "        T.evaluate(0)"
    return from_source(f"""
@T.function
def alu_iket(inp: T.Tensor(({K * nt},), "{dt}"), out: T.Tensor(({K * nt},), "{dt}"), prm: T.Tensor((8,), "uint32"),
             cyc: T.Tensor(({grid},), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block={block}))
    bx = T.cuda.block_idx("x")
    tid = T.cuda.thread_idx("x")
    gid = bx * {block} + tid
    v = T.alloc_local(({K},), "{dt}")
    t0 = T.alloc_local((1,), "int64")
    tok = T.alloc_local((1,), "uint32")
    c0: T.let = prm[0]
    c1: T.let = prm[1]
    c2: T.let = prm[2]
    c3: T.let = prm[3]
    c4: T.let = prm[4]
    c5: T.let = prm[5]
    for j in T.unroll({K}):
        v[j] = inp[j * {nt} + gid]
    T.cuda.cta_sync()
    t0[0] = T.cuda.mov_sreg(64, "clock64")
    tok[0] = T.cuda.iket.range_start("{mode}_{name}")
    for it in T.serial({iters}):
{lines}
    T.evaluate(T.cuda.iket.range_end(tok[0]))
    T.cuda.cta_sync()
    if tid == 0:
        cyc[bx] = T.cuda.mov_sreg(64, "clock64") - t0[0]
    for j in T.unroll({K}):
        out[j * {nt} + gid] = v[j]
""")


def ops_per_launch(mode, grid):
    if mode == "lat":
        return U_LAT * ITERS_LAT  # dependent ops in the chain
    return grid * 512 * K_TP * U_TP * ITERS_TP


def run_all(use_iket: bool):
    import torch
    import tvm_tirx
    from tvm_tirx.backend.cuda import iket

    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_107a"})
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    for mode in ("lat", "tp"):
        grid = 1 if mode == "lat" else sms
        for name, (dt, _) in OPS.items():
            mod = tvm_tirx.IRModule({"main": kernel(name, mode, grid)})
            ex = iket.IketProfiler().compile(mod, target=target) if use_iket else tvm_tirx.compile(mod, target=target, pipeline="tirx")
            K = 1 if mode == "lat" else K_TP
            n = K * grid * (32 if mode == "lat" else 512)
            tdt = torch.int64 if dt == "uint64" else torch.int32
            rng = np.random.default_rng(1)
            inp = torch.from_numpy(((rng.integers(0, 2**32, n, dtype=np.uint64) & 0x3FFF3FFF) | 0x3F003F00).astype(
                np.int64 if dt == "uint64" else np.uint32).view(np.int64 if dt == "uint64" else np.int32)).cuda()
            out = torch.zeros_like(inp)
            utype = torch.uint64 if dt == "uint64" else torch.uint32
            pv = np.array(PRM_INT8 if "s8x4" in name or name.startswith("S_v") else PRM_MIX, dtype=np.uint32).view(np.int32)
            prm = torch.from_numpy(pv).cuda().view(torch.uint32)
            cyc = torch.zeros(grid, dtype=torch.int64, device="cuda")
            samples = []
            for _ in range(4):
                ex(inp.view(utype), out.view(utype), prm, cyc)
                torch.cuda.synchronize()
                samples.append(int(cyc.median().item()))
            emit({"bench": "alu_iket", "mode": mode, "variant": name, "iket_compiled": use_iket, "grid": grid,
                  "clock64_cyc_runs": samples[1:], "ops": ops_per_launch(mode, grid),
                  "out_changed": bool((out != inp).any().item())})


def main_iket():
    run_all(True)


def summarize_trace(path: Path):
    d = json.loads(path.read_text())
    emit({"bench": "alu_iket", "trace_json": str(path), "top_keys": list(d)[:20] if isinstance(d, dict) else type(d).__name__,
          "head": json.dumps(d)[:2500]})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plain":
        run_all(False)
        sys.exit(0)
    from tvm_tirx.backend.cuda import iket
    outdir = Path(os.environ.get("IKET_OUT", "/root-vol/rubin-harness/iket_out/alu"))
    result = iket.run(main_iket, output_dir=outdir, postprocess="json", clobber=True)
    for tj in result.json_traces:
        summarize_trace(tj)
