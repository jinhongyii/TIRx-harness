"""ISA round (agent mma), item 5: TMA tile-load completion latency vs box size, and TMEM alloc/dealloc cost.

TMA (part "tma"): grid = 1, one thread. A 2D int32 tensor map, 256 columns (1 KB rows), box = 256 x R rows
(S = R KB: 2, 8, 32, 128 KB). Per rep: t0 = clock64; mbarrier.arrive.expect_tx(Q*S); Q x
cp.async.bulk.tensor.2d (all on one mbarrier, destination slot q mod (192 KB / S)); t1 = clock64;
blocking mbarrier try_wait loop; t2 = clock64. issue = t1 - t0, completion = t2 - t0.
  L2 hit: every rep loads the same Q tiles (rep 0 = warm-up, dropped).
  HBM miss: every rep loads Q fresh tiles of a 512 MB tensor, and a 256 MB scratch buffer is written before
  each launch to evict the 117 MB L2.
Checked: the last slot's first int32 equals the expected source element (tiles hold their row index).

TMEM (part "tmem"): grid = 1, one warp. Per rep: t0; tcgen05.alloc(cols) [.exclusive for 576 and one 512 row];
tcgen05.fence::before_thread_sync; read the slot; t1; tcgen05.dealloc; t2. alloc = t1 - t0, dealloc = t2 - t1.
"""
from __future__ import annotations

import argparse
import ctypes
import statistics

from common import compile_kernel, device_info, emit, from_source

COLS = 256  # int32 per row -> 1 KB rows
SLOT_BYTES = 192 * 1024


def tma_kernel(box_rows, q, reps, miss):
    S = box_rows * COLS * 4
    nslot = max(1, min(q, SLOT_BYTES // S))
    smem = nslot * S + 1024
    loads = "\n".join(
        f"""            T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
                buf.ptr_to([{(i % nslot) * S // 4}]), T.address_of(m), 0, base + {i * box_rows}, bar.ptr_to([0]))"""
        for i in range(q))
    base = f"(rep * {q * box_rows})" if miss else "0"
    return from_source(f"""
@T.function
def tma_lat(m: T.Ptr(T.TensorMap), res: T.Tensor(({reps}, 4), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32, dynamic_smem_bytes={smem}, shared_memory_mode="allow_oversized"))
    lane = T.cuda.lane_id()
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    buf = T.decl_tensor(T.ptr_byte_offset(pool.data, 0, ty=T.Ptr("int32", "shared.dyn")),
        ty_args=[T.Tensor(({nslot * S // 4},), "int32", scope="shared.dyn")])
    bar = T.decl_tensor(T.ptr_byte_offset(pool.data, {nslot * S}, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor((1,), "uint64", scope="shared.dyn")])
    t0 = T.alloc_local((1,), "int64")
    t1 = T.alloc_local((1,), "int64")
    if lane == 0:
        T.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), 1)
        T.ptx.fence.mbarrier_init.release.cluster()
        T.ptx.fence.proxy.async_.shared__cta()
        for rep in T.serial({reps}):
            base = {base}
            t0[0] = T.cuda.clock64()
            T.ptx.mbarrier.arrive.expect_tx.shared.b64(bar.ptr_to([0]), {q * S})
{loads}
            t1[0] = T.cuda.clock64()
            T.cuda.mbarrier_wait(bar.ptr_to([0]), rep % 2)
            res[rep, 2] = T.cuda.clock64() - t0[0]
            res[rep, 1] = t1[0] - t0[0]
            res[rep, 3] = T.Cast("int64", buf[{((q - 1) % nslot) * S // 4}])
""")


def tmem_kernel(cols, exclusive, reps):
    ex = ".exclusive" if exclusive else ""
    return from_source(f"""
@T.function
def tmem_cost(res: T.Tensor(({reps}, 4), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    slot = T.alloc_shared((1,), "uint32")
    t0 = T.alloc_local((1,), "int64")
    t1 = T.alloc_local((1,), "int64")
    for rep in T.serial({reps}):
        t0[0] = T.cuda.clock64()
        T.ptx.tcgen05.alloc.cta_group__1{ex}.sync.aligned.shared__cta.b32(T.address_of(slot[0]), {cols})
        T.ptx.tcgen05.fence__before_thread_sync()
        T.cuda.warp_sync()
        T.ptx.tcgen05.fence__after_thread_sync()
        a = slot[0]
        t1[0] = T.cuda.clock64()
        T.ptx.tcgen05.dealloc.cta_group__1{ex}.sync.aligned.b32(a, {cols})
        if lane == 0:
            res[rep, 0] = t1[0] - t0[0]
            res[rep, 1] = T.cuda.clock64() - t1[0]
            res[rep, 2] = T.Cast("int64", a)
    T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
""")


def tensor_map(base, rows, box_rows):
    import tvm_ffi

    storage = (ctypes.c_uint8 * (128 + 63))()
    addr = (ctypes.addressof(storage) + 63) & ~63
    desc = ctypes.c_void_p(addr)
    tvm_ffi.get_global_func("runtime.cuTensorMapEncodeTiled")(
        desc, tvm_ffi.dtype("int32"), 2, ctypes.c_void_p(base.data_ptr()),
        COLS, rows, COLS * 4, COLS, box_rows, 1, 1, 0, 0, 0, 0)  # no swizzle
    return storage, desc


def stats(x):
    x = [float(v) for v in x]
    return {"mean": round(statistics.fmean(x), 1), "med": round(statistics.median(x), 1), "min": min(x), "max": max(x)}


def run_tma(args):
    import torch

    rows = (512 << 20) // (COLS * 4)
    g = torch.arange(rows, dtype=torch.int32, device="cuda").view(rows, 1).repeat(1, COLS).contiguous()
    scratch = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    for kb in args.kbs:
        box_rows = kb  # 1 KB per row
        _k, m = tensor_map(g, rows, box_rows)
        for q in args.qs:
            for miss in (False, True):
                reps = args.reps
                rec = {"part": "tma", "box_KB": kb, "Q": q, "src": "HBM_miss" if miss else "L2_hit", "reps": reps}
                try:
                    if miss and reps * q * box_rows > rows:
                        reps = rows // (q * box_rows)
                    fn = compile_kernel(tma_kernel(box_rows, q, reps, miss))
                    out = []
                    for _ in range(2):
                        scratch.fill_(1)
                        res = torch.zeros(reps, 4, dtype=torch.int64, device="cuda")
                        fn(m, res)
                        torch.cuda.synchronize()
                        out.append(res.cpu())
                    exp_last = [((r * q * box_rows) if miss else 0) + (q - 1) * box_rows for r in range(reps)]
                    rec["correct"] = all(int(o[r, 3]) == exp_last[r] for o in out for r in range(reps))
                    for i, name in ((1, "issue"), (2, "complete")):
                        rec[name] = [stats(o[2:, i].tolist()) for o in out]
                    c = statistics.fmean(float(v) for o in out for v in o[2:, 2].tolist())
                    rec["bytes_per_clk"] = round(q * kb * 1024 / c, 1)
                except Exception as e:  # noqa: BLE001
                    rec["error"] = f"{type(e).__name__}: {str(e).strip().splitlines()[-1][:300]}"
                emit(rec)


def run_tmem(args):
    import torch

    for cols, excl in ((32, False), (128, False), (256, False), (512, False), (512, True), (576, True)):
        rec = {"part": "tmem", "cols": cols, "exclusive": excl}
        try:
            fn = compile_kernel(tmem_kernel(cols, excl, args.reps))
            out = []
            for _ in range(2):
                res = torch.zeros(args.reps, 4, dtype=torch.int64, device="cuda")
                fn(res)
                torch.cuda.synchronize()
                out.append(res.cpu())
            rec["tmem_addr"] = int(out[0][0, 2])
            rec["alloc"] = [stats(o[1:, 0].tolist()) for o in out]
            rec["dealloc"] = [stats(o[1:, 1].tolist()) for o in out]
            rec["correct"] = all(int(o[r, 2]) == 0 for o in out for r in range(args.reps))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {str(e).strip().splitlines()[-1][:300]}"
        emit(rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["tmem", "tma"])
    ap.add_argument("--kbs", type=int, nargs="*", default=[2, 8, 32, 128])
    ap.add_argument("--qs", type=int, nargs="*", default=[1, 2, 4, 8])
    ap.add_argument("--reps", type=int, default=18)
    ap.add_argument("--compile-only", action="store_true")
    args = ap.parse_args()
    if args.compile_only:
        for kb in args.kbs:
            for q in args.qs:
                compile_kernel(tma_kernel(kb, q, 4, True))
        for c, e in ((32, False), (576, True)):
            compile_kernel(tmem_kernel(c, e, 4))
        print("compiled")
        return
    emit({"bench": "isa_mma_tma", **device_info()})
    if "tmem" in args.parts:
        run_tmem(args)
    if "tma" in args.parts:
        run_tma(args)


if __name__ == "__main__":
    main()
