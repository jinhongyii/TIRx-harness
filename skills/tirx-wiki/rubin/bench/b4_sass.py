"""Show which SASS load each b4_gather load variant becomes (needs nvcc/cuobjdump).

usage: python b4_sass.py   -> prints the distinct LDG/CCTL/prefetch SASS opcodes per variant.
"""
import os
import re
import subprocess
import tempfile

import common
import b4_gather as b


def source(ex):
    m = ex.mod if hasattr(ex, "mod") else ex
    for im in m.imports:
        try:
            return im.inspect_source()
        except Exception:  # noqa: BLE001
            pass
    raise RuntimeError("no source")


for load in b.LOADS:
    for pf in ("none", "L1", "L1_32B_valid"):
        src = source(common.compile_kernel(b.kernel(load, pf, 1 << 17, 32, 1 << 20, 800)))
        with tempfile.TemporaryDirectory() as d:
            cu = os.path.join(d, "k.cu")
            open(cu, "w").write(src)
            r = subprocess.run(["nvcc", "-cubin", "-arch=sm_107a", "-o", os.path.join(d, "k.cubin"), cu],
                               capture_output=True, text=True)
            if r.returncode:
                print(load, pf, "nvcc failed:", r.stderr[-600:])
                continue
            sass = subprocess.run(["cuobjdump", "-sass", os.path.join(d, "k.cubin")], capture_output=True,
                                  text=True).stdout
            ops = sorted({m.group(1) for m in re.finditer(r"\b((?:LDG|CCTL|LD|PREFETCH|LDGSTS)[\.\w]*)", sass)})
            print(f"{load:9s} {pf:13s} {ops}", flush=True)
