"""Shared driver for the isa_sync_* benchmarks.

Each benchmark is a self-contained CUDA C++ source whose timed loops are ``asm volatile`` PTX. The
driver compiles it with nvcc for sm_107a (and optionally sm_100a for the SM100 sequences), dumps the
SASS of every kernel (opcode list of the timed loop is printed by ``sass_ops``), runs the binary and
forwards its JSON lines (one per measurement) to stdout.
"""

import json
import os
import re
import subprocess
import sys
import tempfile

NVCC = "/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else "nvcc"
OUT = os.environ.get("ISA_SYNC_OUT", "/root-vol/rubin-harness/isa_sync_build"
                     if os.path.isdir("/root-vol/rubin-harness") else os.path.join(tempfile.gettempdir(), "isa_sync"))


def build(name: str, src: str, arch: str = "sm_107a", extra=()):
    os.makedirs(OUT, exist_ok=True)
    cu = os.path.join(OUT, f"{name}.cu")
    exe = os.path.join(OUT, f"{name}_{arch}")
    with open(cu, "w") as f:
        f.write(src)
    cmd = [NVCC, "-O3", "-std=c++17", f"-gencode=arch=compute_{arch[3:]},code={arch}", "-lineinfo", "-o", exe, cu, "-lcuda", *extra]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(json.dumps({"build_error": name, "arch": arch, "stderr": r.stderr[-3000:]}), flush=True)
        return None
    return exe


def sass(exe: str) -> str:
    return subprocess.run(["cuobjdump", "-sass", exe], capture_output=True, text=True).stdout


def sass_kernels(exe: str):
    """{kernel name: [opcode lines]}"""
    out, cur = {}, None
    for line in sass(exe).splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            cur = m.group(1)
            out[cur] = []
            continue
        m = re.match(r"\s*/\*[0-9a-f]{4}\*/\s+(.*?);", line)
        if m and cur:
            out[cur].append(m.group(1).strip())
    return out


def sass_ops(exe: str, pattern=r"FENCE|MEMBAR|CCTL|SYNCS|UBLKCP|UTMA|LDG|STG|LDS|STS|ERRBAR|CS2R|S2R|S2UR|DEPBAR|ARRIVES|UCGABAR|BAR|FLUSH|PROXY"):
    """Per kernel, the opcodes matching ``pattern`` (the memory / sync instructions of interest)."""
    res = {}
    for k, ops in sass_kernels(exe).items():
        sel = [o for o in ops if re.search(pattern, o.split()[0] if o.split() else "")
               or re.search(pattern, o)]
        res[k] = [re.sub(r"\s+", " ", o) for o in sel]
    return res


def run(exe: str, *args, timeout=600):
    r = subprocess.run([exe, *map(str, args)], capture_output=True, text=True, timeout=timeout)
    sys.stdout.write(r.stdout)
    if r.returncode != 0:
        print(json.dumps({"run_error": exe, "rc": r.returncode, "stderr": r.stderr[-2000:]}), flush=True)
    sys.stdout.flush()
    return r.stdout


CU_HEADER = r"""
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("{\"cuda_error\": \"%s\", \"line\": %d}\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while (0)
__device__ __forceinline__ long long clk() { long long c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory"); return c; }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
"""
