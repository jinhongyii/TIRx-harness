"""Run a b4 benchmark under Nsight Compute for HBM/L2 traffic counters.

usage: python b4_ncu.py <kernel-name-regex> <bench.py> [bench args...]
(bench_run.sh only runs ``python``; this re-execs ncu with the same python.)
"""
import os
import sys

METRICS = ",".join([
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "lts__t_sectors_srcunit_tex_op_read.sum",
    "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
    "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum",
    "gpu__time_duration.sum",
])
regex, *rest = sys.argv[1:]
os.execvp("ncu", ["ncu", "--kernel-name", f"regex:{regex}", "--cache-control", "none", "--csv",
                  "--metrics", os.environ.get("NCU_METRICS", METRICS), sys.executable, *rest])
