"""B1: oversized shared memory -> deeper TMA ring. Does stage depth beyond 227KB raise HBM streaming GB/s?

Kernel: one CTA per SM on every SM (grid = #SMs), 160 threads. Warp 4 lane 0 is a
TMA producer that streams this CTA's share of a >=1 GiB int32 array through a
ring of STAGES x STAGE_BYTES shared-memory slots (full/empty mbarriers, the same
structure as kernels/g1_oversized_smem.py). Warps 0-3 consume each stage:

* consume="sum": every consumer thread reads its 1/128 of the stage (coalesced
  32-bit LDS) and accumulates (a reduction / GEMV-like consumer);
* consume="touch": each consumer thread reads one word of the stage (the stage
  is released almost immediately; isolates the TMA/latency side).

Variant A = SM100-style: smem <= 227KB, no shared_memory_mode.
Variant B = SM107: shared_memory_mode="allow_oversized" (needed > 227KB).
The control "A with the mode" (same stages, mode set) checks that the mode
itself does not change speed. Correctness: total wrapping int32 sum vs torch.
"""

from __future__ import annotations

import argparse
import ctypes

from common import compile_kernel, device_info, emit, from_source, time_launches

SMEM_227K = 227 * 1024
SMEM_327K = 327 * 1024
COLS = 256  # int32 columns per row; a TMA box row = 1 KB


def build(grid, stages, stage_bytes, tiles_per_cta, mode, consume):
    rows_per_stage = stage_bytes // (COLS * 4)
    words = stage_bytes // 4
    bar_off = stages * stage_bytes
    smem = bar_off + 1024
    launch = f"grid={grid}, block=160, dynamic_smem_bytes={smem}"
    if mode:
        launch += f', shared_memory_mode="{mode}"'
    if consume == "sum":
        body = f"""            for i in T.unroll({words // 128}):
                acc[0] = acc[0] + ring[s, i * 128 + tid]"""
    else:
        body = """            acc[0] = acc[0] + ring[s, tid]"""
    src = f"""
@T.function
def stream(x_map: T.Ptr(T.TensorMap), out: T.Tensor(({grid * 128},), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig({launch}))
    cta = T.cuda.block_idx("x")
    tid = T.cuda.thread_idx("x")
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    ring = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 0, ty=T.Ptr("int32", "shared.dyn")),
        ty_args=[T.Tensor(({stages}, {words}), "int32", scope="shared.dyn")],
    )
    full = T.decl_tensor(
        T.ptr_byte_offset(pool.data, {bar_off}, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor(({stages},), "uint64", scope="shared.dyn")],
    )
    empty = T.decl_tensor(
        T.ptr_byte_offset(pool.data, {bar_off + 8 * stages}, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor(({stages},), "uint64", scope="shared.dyn")],
    )
    acc = T.alloc_local((1,), "int32")
    if tid == 0:
        for s in T.serial({stages}):
            T.ptx.mbarrier.init.shared.b64(T.address_of(full[s]), 1)
            T.ptx.mbarrier.init.shared.b64(T.address_of(empty[s]), 128)
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    if tid == 128:
        T.ptx.prefetch.tensormap(T.address_of(x_map))
        for k in T.serial({tiles_per_cta}):
            s = k % {stages}
            if k >= {stages}:
                T.cuda.mbarrier_wait(T.address_of(empty[s]), (k // {stages} - 1) % 2)
            T.ptx.mbarrier.arrive.expect_tx.shared.b64(T.address_of(full[s]), {stage_bytes})
            T.evaluate(
                T.ptx[
                    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1"
                ](T.address_of(ring[s, 0]), T.address_of(x_map), 0, (cta + k * {grid}) * {rows_per_stage},
                  T.address_of(full[s]))
            )
    elif tid < 128:
        acc[0] = 0
        for k in T.serial({tiles_per_cta}):
            s = k % {stages}
            T.cuda.mbarrier_wait(T.address_of(full[s]), (k // {stages}) % 2)
{body}
            T.ptx.fence.proxy.async_.shared__cta()
            T.ptx.mbarrier.arrive.shared.b64(T.address_of(empty[s]))
        out[cta * 128 + tid] = acc[0]
"""
    return from_source(src), smem


def tensor_map(base, rows, rows_per_stage):
    import tvm_ffi

    storage = (ctypes.c_uint8 * (128 + 63))()
    addr = (ctypes.addressof(storage) + 63) & ~63
    desc = ctypes.c_void_p(addr)
    encode = tvm_ffi.get_global_func("runtime.cuTensorMapEncodeTiled")
    # dims innermost-first: (COLS, rows); stride of dim1 in bytes; box (COLS, rows_per_stage)
    encode(desc, tvm_ffi.dtype("int32"), 2, ctypes.c_void_p(base.data_ptr()),
           COLS, rows, COLS * 4, COLS, rows_per_stage, 1, 1, 0, 0, 0, 0)
    return storage, desc


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--gib", type=float, default=1.0)
    ap.add_argument("--stage-kb", type=int, nargs="*", default=[32])
    ap.add_argument("--consume", nargs="*", default=["sum", "touch"])
    ap.add_argument("--control", action="store_true", help="also run <=227KB configs with the mode set")
    ap.add_argument("--grids", type=int, nargs="*", default=[0], help="CTAs (1/SM); 0 = all SMs")
    ap.add_argument("--stages", type=int, nargs="*", default=None, help="subset of stage counts")
    args = ap.parse_args()

    info = device_info()
    emit({"bench": "b1", **info})
    # Reference: torch read-only reduction and copy over the same footprint.
    y = torch.randint(-100, 100, (int(args.gib * 2**28),), dtype=torch.int32, device="cuda")
    z = torch.empty_like(y)
    t = time_launches(lambda: torch.sum(y, dtype=torch.int64), warmup=3, iters=10, repeats=5)
    emit({"feature": "oversized_smem", "variant": "ref_torch_sum", "bytes": y.numel() * 4, **t,
          "GBps": round(y.numel() * 4 / (t["us_median"] * 1e-6) / 1e9, 1)})
    t = time_launches(lambda: z.copy_(y), warmup=3, iters=10, repeats=5)
    emit({"feature": "oversized_smem", "variant": "ref_torch_copy", "bytes_rw": y.numel() * 8, **t,
          "GBps_rw": round(y.numel() * 8 / (t["us_median"] * 1e-6) / 1e9, 1)})
    del y, z
    for grid, stage_kb in [(g or info["sms"], kb) for g in args.grids for kb in args.stage_kb]:
        stage_bytes = stage_kb * 1024
        rows_per_stage = stage_bytes // (COLS * 4)
        tiles_per_cta = int(args.gib * 2**30) // (grid * stage_bytes)
        rows = grid * tiles_per_cta * rows_per_stage
        total_bytes = rows * COLS * 4
        x = torch.randint(-(2**31), 2**31 - 1, (rows, COLS), dtype=torch.int32, device="cuda")
        _keep, desc = tensor_map(x, rows, rows_per_stage)
        flat = x.view(grid * tiles_per_cta, stage_bytes // 4)
        ref = {
            "sum": int(x.to(torch.int64).sum().item()) % 2**32,
            "touch": int(flat[:, :128].to(torch.int64).sum().item()) % 2**32,
        }
        max_stages = (SMEM_327K - 1024) // stage_bytes
        for consume in args.consume:
            for stages in (args.stages or range(2, max_stages + 1)):
                if stages > max_stages:
                    continue
                fits = stages * stage_bytes + 1024 <= SMEM_227K
                modes = [None, "allow_oversized"] if (fits and args.control) else [None if fits else "allow_oversized"]
                for mode in modes:
                    rec = {"feature": "oversized_smem", "variant": "B_oversized" if not fits else ("A_ctrl_mode" if mode else "A_sm100"),
                           "consume": consume, "stage_kb": stage_kb, "stages": stages, "mode": mode,
                           "bytes": total_bytes, "grid": grid}
                    try:
                        prim, smem = build(grid, stages, stage_bytes, tiles_per_cta, mode, consume)
                        rec["smem_bytes"] = smem
                        fn = compile_kernel(prim)
                        out = torch.zeros(grid * 128, dtype=torch.int32, device="cuda")
                        fn(desc, out)
                        torch.cuda.synchronize()
                        got = int(out.to(torch.int64).sum().item()) % 2**32
                        rec["correct"] = got == ref[consume]
                        t = time_launches(fn, desc, out, warmup=3, iters=10, repeats=5)
                        rec.update(t)
                        rec["GBps"] = round(total_bytes / (t["us_median"] * 1e-6) / 1e9, 1)
                    except Exception as e:  # noqa: BLE001
                        rec["error"] = f"{type(e).__name__}: {str(e).strip().splitlines()[-1][:300]}"
                    emit(rec)
        del x, flat


if __name__ == "__main__":
    main()
