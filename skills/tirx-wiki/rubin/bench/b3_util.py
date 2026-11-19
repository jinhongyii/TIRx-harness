"""Shared helpers for the G3 ALU benchmarks (b3_*.py).

* ``build(src)``: TVMScript source -> (executable, generated CUDA source).
* ``sass_hist(cuda_src)``: recompile the generated CUDA with nvcc for sm_107a
  (same flags as TIRx's NVRTC: --use_fast_math) and return a histogram of the
  SASS opcodes, so we can confirm which instructions a variant really emits.
  Returns None when nvcc / cuobjdump are not available (local x86 venv).
* ``throughput_kernel(...)``: a register-resident, issue-bound loop. Every
  thread holds ``K`` independent chains (ILP) and runs ``ITERS`` iterations of
  the variant body; the chain state is written out at the end so nothing is
  dead.  Block 0 / thread 0 records clock64 around the loop, so the result can
  be reported per SM per cycle independent of the clock.
"""

from __future__ import annotations

import collections
import os
import re
import shutil
import subprocess
import tempfile

from common import compile_kernel, from_source

BLOCK = 256
BLOCKS_PER_SM = 4  # 32 warps / SM, one wave


def build(src: str):
    exe = compile_kernel(from_source(src))
    cuda = exe.mod.imports[0].inspect_source("")
    return exe, cuda


def sass_hist(cuda_src: str) -> dict | None:
    nvcc = shutil.which("nvcc")
    cuobjdump = shutil.which("cuobjdump")
    if not nvcc or not cuobjdump:
        return None
    with tempfile.TemporaryDirectory() as d:
        cu = os.path.join(d, "k.cu")
        cubin = os.path.join(d, "k.cubin")
        with open(cu, "w") as f:
            f.write(cuda_src)
        r = subprocess.run(
            [nvcc, "-cubin", "-arch=sm_107a", "-O3", "--use_fast_math", "-std=c++17", "-o", cubin, cu],
            capture_output=True, text=True,
        )
        if r.returncode:
            return {"nvcc_error": r.stderr[-800:]}
        out = subprocess.run([cuobjdump, "-sass", cubin], capture_output=True, text=True).stdout
    hist = collections.Counter()
    for line in out.splitlines():
        m = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", line)
        if m:
            hist[m.group(2)] += 1
    return dict(hist.most_common(40))


def sass_text(cuda_src: str) -> str | None:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return None
    with tempfile.TemporaryDirectory() as d:
        cu = os.path.join(d, "k.cu")
        cubin = os.path.join(d, "k.cubin")
        with open(cu, "w") as f:
            f.write(cuda_src)
        subprocess.run([nvcc, "-cubin", "-arch=sm_107a", "-O3", "--use_fast_math", "-std=c++17", "-o", cubin, cu],
                       capture_output=True, text=True)
        return subprocess.run(["cuobjdump", "-sass", cubin], capture_output=True, text=True).stdout


def throughput_src(name: str, grid: int, k: int, iters: int, decls: str, body: str, state_dtype: str = "uint32",
                   tail: str = "") -> str:
    """``decls``: extra lines at kernel scope (4-space indent).
    ``body``: per-chain body using ``{j}`` for the chain index and ``v[{j}]`` for
    its state (8-space indent).  The state array ``v`` has ``k`` elements."""
    nt = grid * BLOCK
    unrolled = "\n".join(body.format(j=j) for j in range(k))
    tails = "\n".join(tail.format(j=j) for j in range(k)) if tail else ""
    return f"""
@T.function
def {name}(inp: T.Tensor(({k * nt},), "{state_dtype}"), out: T.Tensor(({k * nt},), "{state_dtype}"),
           cyc: T.Tensor((2,), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block={BLOCK}))
    bx = T.cuda.block_idx("x")
    tid = T.cuda.thread_idx("x")
    gid = bx * {BLOCK} + tid
    v = T.alloc_local(({k},), "{state_dtype}")
    t0 = T.alloc_local((1,), "int64")
{decls}
    for j in T.unroll({k}):
        v[j] = inp[j * {nt} + gid]
    t0[0] = T.cuda.clock64()
    for it in T.serial({iters}):
{unrolled}
    if gid == 0:
        cyc[0] = T.cuda.clock64() - t0[0]
{tails}
    for j in T.unroll({k}):
        out[j * {nt} + gid] = v[j]
"""


def sm_clock_mhz() -> dict:
    """SM clock from nvidia-smi (max and current) for the visible GPU."""
    try:
        dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        r = subprocess.run(["nvidia-smi", "-i", dev, "--query-gpu=clocks.sm,clocks.max.sm,clocks.applications.graphics",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        cur, mx, app = (x.strip() for x in r.stdout.strip().split(","))
        return {"sm_mhz_now": cur, "sm_mhz_max": mx, "sm_mhz_app": app}
    except Exception as e:  # noqa: BLE001
        return {"sm_clock_error": str(e)[:200]}


def run_throughput(exe, inp_np, grid: int, k: int, iters: int, ops_per_chain_iter: int, sms: int,
                   mhz: float | None = None):
    """Returns timing + derived numbers and the output state (numpy)."""
    import numpy as np
    import torch

    from common import time_launches

    inp = torch.from_numpy(inp_np).cuda()
    out = torch.zeros_like(inp)
    cyc = torch.zeros(2, dtype=torch.int64, device="cuda")
    t = time_launches(exe, inp, out, cyc, warmup=5, iters=20, repeats=5)
    exe(inp, out, cyc)
    torch.cuda.synchronize()
    cycles = int(cyc[0].item())
    chains = grid * BLOCK * k
    ops = chains * iters * ops_per_chain_iter  # "logical ops" (one element-pair op each)
    t["gops_per_s"] = round(ops / (t["us_median"] * 1e3), 1)
    t["gops_per_s_per_sm"] = round(ops / sms / (t["us_median"] * 1e3), 2)
    t["loop_cycles_cta0"] = cycles  # informational only (CTA0's own loop; not the kernel span)
    if mhz:
        # per SM per clock, assuming the SM ran at `mhz` for the whole launch
        t["ops_per_sm_per_clk_at_mhz"] = round(ops / sms / (t["us_median"] * mhz), 2)
        t["assumed_mhz"] = mhz
    return t, out.cpu().numpy()
