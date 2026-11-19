"""B4.4: irregular indexed row gather (embedding / paged-KV style).

out[i, :] = table[idx[i], :], idx uniform random. One warp per output row at a
time (grid-stride over rows); lane l loads words l, l+32, ... of the row with
an explicit PTX scalar load so the compiler cannot pick the load form:

- load  ``plain``    : ``ld.global.f32``
        ``nc``       : ``ld.global.nc.f32``            (SM35+ read-only path)
        ``readonly`` : ``ld.global.f32.proxy::readonly`` (PTX 9.4)
- prefetch of the NEXT row this warp will gather (its index is loaded early):
        ``none``, ``L1`` = ``prefetch.global.L1`` (pre-Rubin form),
        ``L1_32B_valid`` = ``prefetch.global.L1::32B.valid_addr`` (PTX 9.4), one per
        32-byte sector of the row (lanes 0..row_bytes/32-1).

Sweep: table L2-resident (16 MB) vs HBM (4 GB), row size 128 B / 512 B,
occupancy 4 vs 32 warps per SM. ``ld.proxy::readonly`` has no vector form
(TIRx/ptxas reject .v*/.b128 with it), so every variant uses scalar f32 loads
for an equal comparison.
"""

from __future__ import annotations

import sys

from common import compile_kernel, device_info, emit, from_source, time_launches

LOADS = {
    "plain": "ld.global.f32",
    "nc": "ld.global.nc.f32",
    "readonly": "ld.global.f32.proxy::readonly",
}
PREFETCH = {"none": None, "L1": "prefetch.global.L1", "L1_32B_valid": "prefetch.global.L1::32B.valid_addr"}


def kernel(load: str, pf: str, nrows: int, rw: int, nout: int, grid: int, block: int = 128):
    warps = grid * block // 32
    iters = (nout + warps - 1) // warps
    sectors = rw * 4 // 32
    if PREFETCH[pf]:
        pf_code = f"""
            nxt = row + {warps}
            if nxt < {nout}:
                r2 = idx[nxt]
                if lane < {sectors}:
                    T.ptx["{PREFETCH[pf]}"](table.ptr_to([r2, lane * 8]))"""
    else:
        pf_code = ""
    return from_source(f"""
@T.function
def gather(table: T.Tensor(({nrows}, {rw}), "float32"), idx: T.Tensor(({nout},), "int32"),
           out: T.Tensor(({nout}, {rw}), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block={block}))
    lane = T.cuda.lane_id()
    w = T.cuda.block_idx("x") * {block // 32} + T.cuda.warp_id()
    v = T.alloc_local(({rw // 32},), "float32")
    for i in T.serial({iters}):
        row = w + i * {warps}
        if row < {nout}:
            r = idx[row]{pf_code}
            for j in T.serial({rw // 32}):
                T.ptx["{LOADS[load]}"](v[j], table.ptr_to([r, j * 32 + lane]))
            for j in T.serial({rw // 32}):
                out[row, j * 32 + lane] = v[j]
""")


def main():
    import torch

    info = device_info()
    emit({"device_info": info})
    sms = info["sms"]
    quick = "--quick" in sys.argv
    for table_bytes in (16 << 20, 4 << 30):
        for rw in (32, 128):
            nrows = table_bytes // (rw * 4)
            nout = (128 << 20) // (rw * 4)
            table = torch.randn((nrows, rw), device="cuda")
            idx = torch.randint(0, nrows, (nout,), device="cuda", dtype=torch.int32)
            ref = table[idx.long()]
            out = torch.empty((nout, rw), device="cuda")
            for wps in (4, 32):
                grid = sms * wps // 4
                for pf in PREFETCH:
                    for load in LOADS:
                        if quick and (pf != "none" and load != "plain"):
                            continue
                        rec = {"feature": "gather", "load": load, "prefetch": pf, "table_MB": table_bytes >> 20,
                               "row_bytes": rw * 4, "warps_per_sm": wps, "rows": nout}
                        try:
                            fn = compile_kernel(kernel(load, pf, nrows, rw, nout, grid))
                        except Exception as e:  # noqa: BLE001
                            rec["error"] = str(e)[-400:]
                            emit(rec)
                            continue
                        out.zero_()
                        fn(table, idx, out)
                        torch.cuda.synchronize()
                        ok = bool(torch.equal(out, ref))
                        runs = [time_launches(fn, table, idx, out, warmup=3, iters=10, repeats=3)
                                for _ in range(2)]
                        us = sorted(r["us_median"] for r in runs)[0]
                        rec.update(correct=ok, us=us, us_runs=[r["us_median"] for r in runs],
                                   gather_GBps=round(nout * rw * 4 / (us * 1e3), 1))
                        emit(rec)
            del table, idx, ref, out
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
