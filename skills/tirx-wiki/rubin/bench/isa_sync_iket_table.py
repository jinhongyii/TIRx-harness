"""Combine an IKET JSON trace with the clock64 log of isa_sync_iket.py into per-op rows.
Usage: python isa_sync_iket_table.py <trace.json> <clock64 log .jsonl>
For each range name: the last launch with that name (L2-chase warm-up launches come first), median of its
3 range durations (ns) and of the 3 clock64 values (cyc). Per-op = (value - baseline) / iters, baseline =
fence_none for fences, 0 otherwise. IKET ns are also given in cycles at f = clock64/IKET of the fence_none row.
"""
import json
import sys

import numpy as np

tr = json.load(open(sys.argv[1]))
names = tr["stringTable"]
last = {}
for l in tr["launches"]:
    for r in l["ranges"]:
        pass
    if l["ranges"]:
        nm = names[l["ranges"][0]["rangeNameIdx"]]
        last[nm] = [r["endTs"] - r["startTs"] for r in l["ranges"]]
rows = [json.loads(x) for x in open(sys.argv[2])]
pids = sorted({r["pid"] for r in rows})
cap = [r for r in rows if r["pid"] == pids[-1] and "clock64_cyc" in r]
clk = {r["name"]: r for r in cap}
f = np.median(clk["fence_none"]["clock64_cyc"]) / np.median(last["fence_none"])
print(json.dumps({"ghz_clock64_over_iket": round(float(f), 4), "iket_empty_ns": last.get("empty"),
                  "clock64_empty_cyc": clk["empty"]["clock64_cyc"]}))
for nm, c in clk.items():
    if nm not in last:
        continue
    it = c["iters"]
    base_c = np.median(clk["fence_none"]["clock64_cyc"]) if nm.startswith("fence_") else 0
    base_i = np.median(last["fence_none"]) if nm.startswith("fence_") else 0
    ci = (np.median(c["clock64_cyc"]) - base_c) / it
    ii = (np.median(last[nm]) - base_i) / it
    spread_i = (max(last[nm]) - min(last[nm])) / it
    print(json.dumps({"name": nm, "iters": it, "clock64_cyc_per_op": round(float(ci), 2), "iket_ns_per_op": round(float(ii), 2),
                      "iket_cyc_per_op": round(float(ii * f), 2), "iket_spread_ns_per_op": round(float(spread_i), 3),
                      "ok": c["ok"]}))
