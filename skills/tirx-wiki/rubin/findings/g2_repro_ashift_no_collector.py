"""Repro (G2): TIRx rejects `tcgen05.mma...ashift` without a collector::b qualifier.

PTX 9.5 syntax: tcgen05.mma.cta_group.kind.ashift{.collector_a_usage}{.collector_b_usage}
(collector usage optional), but the only registered TS ashift entries require
collector_b.  Run:
    cd <worktree>/skills/tirx-wiki/rubin
    PYTHONPATH=<worktree>/tools:. ../../../.venv/bin/python findings/g2_repro_ashift_no_collector.py
Expected: parses.  Actual: ValueError "no ptx instruction matches these operands ...
tcgen05_mma_ashift_collector_b_ts: missing required modifier(s): collector_b".
Workaround: spell `.ashift.collector::b::discard` (semantically identical).
"""
from kernels.case import from_source

from_source("""
@T.function
def k(out: T.Tensor((1,), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    tmem = T.alloc_shared((1,), "uint32")
    desc: T.uint64
    T.ptx["tcgen05.mma.cta_group::1.kind::f16.ashift"](
        tmem[0], tmem[0] + T.uint32(64), desc, T.uint32(0), T.uint32(0), T.uint32(0),
        T.uint32(0), T.uint32(0), T.ptx.pred(T.uint32(0)))
""")
print("parsed OK")
