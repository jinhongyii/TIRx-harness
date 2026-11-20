"""SASS of the isa_mma_lat.py kernels (needs nvcc/cuobjdump): the tcgen05 opcodes (UTC*), the clock reads
(CS2R) and the mbarrier ops (SYNCS) in order, so the timed region can be checked by eye.

usage: python isa_mma_sass.py
"""
import collections
import os
import re
import subprocess
import tempfile

import common
import isa_mma_lat as L

CONFIGS = [  # kind, n, a_src, reuse, collector, nm, order
    ("f16", 128, "ss", 4, False, 2, "PR"),
    ("f16", 128, "ss", 4, True, 2, "P"),
    ("f16", 128, "ts", 4, False, 1, "P"),
    ("ti16", 128, "ss", 1, False, 1, "P"),
    ("f8k32", 128, "ss", 1, False, 1, "P"),
    ("f8k64", 128, "ss", 1, False, 1, "P"),
    ("lut", 128, "ss", 1, False, 1, "P"),
]


def source(ex):
    m = ex.mod if hasattr(ex, "mod") else ex
    for im in m.imports:
        try:
            return im.inspect_source()
        except Exception:  # noqa: BLE001
            pass
    raise RuntimeError("no source")


for kind, n, a_src, reuse, coll, nm, order in CONFIGS:
    prim, _ = L.build(1, kind, n, a_src, reuse, 16, coll, nm, order, 8)
    src = source(common.compile_kernel(prim))
    with tempfile.TemporaryDirectory() as d:
        cu = os.path.join(d, "k.cu")
        open(cu, "w").write(src)
        r = subprocess.run(["nvcc", "-cubin", "-arch=sm_107a", "-o", os.path.join(d, "k.cubin"), cu],
                           capture_output=True, text=True)
        if r.returncode:
            print(kind, "nvcc failed:", r.stderr[-600:])
            continue
        sass = subprocess.run(["cuobjdump", "-sass", os.path.join(d, "k.cubin")], capture_output=True, text=True).stdout
    ops = [m.group(1) for m in re.finditer(r"/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?((?:UTC|CS2R|SYNCS)[\w\.]*)", sass)]
    print(f"== {kind} N={n} {a_src} reuse={reuse} collector_b={coll} nm={nm} order={order}")
    print("   histogram:", dict(collections.Counter(ops)))
    print("   sequence :", " ".join(ops))
    mma_lines = sorted({l.strip().split(";")[0].split("*/", 1)[-1].strip() for l in sass.splitlines() if "UTC" in l and "MMA" in l})
    for l in mma_lines[:6]:
        print("     ", re.sub(r"\s+", " ", l))
