"""IKET cross-check of isa_mma_lat.py: the same kernel with IKET ranges (range_push/pop, issuing thread only):
"empty" (calibration), "clk2" (two back-to-back clock64 reads), "tput" (the whole throughput loop incl. the
commit wait; same region as clock64 `cyc`), and one "lat" range per latency rep (t0 -> plain-commit wait returned).
Run on the GPU node: python isa_mma_iket.py [--kinds ..] [--ns ..]; it replays itself under run-iket and then
prints one JSON line per config with both the clock64 numbers and the IKET range durations.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import tvm_tirx
from tvm_tirx.backend.cuda import iket

import isa_mma_lat as L
from common import emit

OUT = os.environ.get("ISA_MMA_IKET_OUT", "/root-vol/rubin-harness/iket_out/mma/run")


def configs(args):
    for kind in args.kinds:
        for n in args.ns:
            for reuse in args.reuse:
                for coll in args.collector:
                    if coll == "1" and (reuse < 2 or kind != "f16"):
                        continue
                    yield dict(kind=kind, n=n, a_src="ss", reuse=reuse, collector=coll == "1", nm=1, order="P")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="*", default=["f16"])
    ap.add_argument("--ns", type=int, nargs="*", default=[128])
    ap.add_argument("--reuse", type=int, nargs="*", default=[1])
    ap.add_argument("--collector", nargs="*", default=["0"])
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--mmas", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=34)
    ap.add_argument("--tag", default="run")
    return ap.parse_args()


def main():
    import torch

    args = parse()
    target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_107a"})
    for i, c in enumerate(configs(args)):
        iters = max(1, args.mmas // c["reuse"])
        prim, nacc = L.build(1, c["kind"], c["n"], c["a_src"], c["reuse"], iters, c["collector"], c["nm"], c["order"],
                             args.reps, iket=True)
        fn = iket.IketProfiler().compile(prim, target)
        runs = L.run(fn, c["kind"], c["n"], c["reuse"], iters, c["nm"], args.reps, 1, nacc, runs=args.runs)
        rec = {"cfg": i, **c, "iters": iters, "correct": runs[0][0],
               "clk_tput_cyc_per_mma": [round(float(o[1][0]) / (iters * c["reuse"]), 2) for o in runs],
               "clk_tput_total": [float(o[1][0]) for o in runs], "nmma": iters * c["reuse"], **L.summarize(runs, c["order"])}
        print("CLOCK64 " + json.dumps(rec, default=str), flush=True)


if __name__ == "__main__":
    a = parse()
    out = f"{OUT}_{a.tag}"
    res = iket.run(main, output_dir=out, postprocess="json", clobber=True)
    p = res.trace_json
    print("TRACE", p)
    tr = json.load(open(p))
    names = tr["stringTable"]
    cfgs = list(configs(a))
    launches = [l for l in tr["launches"] if l.get("kernelName", "").startswith("isa_mma")]
    for k, l in enumerate(launches):
        c = cfgs[k // a.runs]
        by = {}
        for r in l["ranges"]:
            by.setdefault(names[r["rangeNameIdx"]], []).append(r["endTs"] - r["startTs"])
        iters = max(1, a.mmas // c["reuse"])
        nmma = iters * c["reuse"]
        tput = by.get("tput", [0])[0]
        lat = by.get("lat", [])[2:]
        emit({"iket": True, "cfg": k // a.runs, "run": k % a.runs, **c, "nmma": nmma,
              "iket_tput_ns": tput, "iket_ns_per_mma": round(tput / nmma, 3),
              "iket_empty_ns": by.get("empty"), "iket_clk2_ns": by.get("clk2"),
              "iket_lat_ns_mean": round(statistics.fmean(lat), 1) if lat else None,
              "iket_lat_ns_min": min(lat) if lat else None})
