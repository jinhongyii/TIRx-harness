"""B3 (agent mma): tcgen05.commit.sync_restrict::shared::read::mma::a -- early release of A slots.

Kernel: grid = #SMs, 128 threads. B (N x 64, f16) is loaded once and stays in shared
memory. A streams through a ring of STAGES slots; one slot = a 128 x 64 f16 A tile
(4 sub-tiles of K=16, 32B-swizzled, 16 KB). Warp 0 lane 0 is the TMA producer: per
k-tile it waits the slot's `empty` mbarrier, then TMA-loads the tile (from a 1 MB
L2-resident pool of 64 tiles, cycled). Warp 1 lane 0 waits `full`, issues 4
tcgen05.mma.kind::f16 (M=128, N, K=16) into one TMEM accumulator, and signals the
slot's `empty` barrier with

  variant A: tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64
             (arrives when the MMAs complete), or
  variant B: tcgen05.commit...sync_restrict::shared::read::mma::a... (arrives when the
             MMAs have finished reading A from shared memory).

A final ordinary commit gates the epilogue in both variants. Sweep: STAGES (1..4)
and N (64..256: longer MMA execution after the A read). Metric: launch time per
k-tile (event time / KT) and the TFLOP/s it implies.

Correctness: values in {-1,0,1}; CTA 0's accumulator == sum_k A_(k mod 64) @ B^T, bit-exact.
"""

from __future__ import annotations

import argparse
import ctypes

from common import compile_kernel, device_info, emit, from_source, time_launches

M = 128
KSUB = 4  # K=16 MMAs per k-tile -> 128 x 64 A tile
POOL = 64  # distinct A tiles (L2-resident)
A_TILE = M * 16 * KSUB  # f16 elements per slot


def build(grid, n, stages, kt, restrict):
    commit = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
    release = ("tcgen05.commit.cta_group::1.mbarrier::arrive::one.sync_restrict::shared::read::mma::a"
               ".shared::cluster.b64") if restrict else commit
    idesc = (1 << 4) | ((n >> 3) << 17) | ((M >> 4) << 24)
    tx = A_TILE * 2
    src = f"""
@T.function
def ring_a(a_map: T.Ptr(T.TensorMap), b_map: T.Ptr(T.TensorMap), d: T.Tensor(({M}, {n}), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block=128))
    cta = T.cuda.block_idx("x")
    warp = T.cuda.warp_in_warpgroup()
    lane = T.cuda.lane_id()
    a_s = T.alloc_shared(({stages}, {A_TILE}), "float16", align=1024)
    b_s = T.alloc_shared(({KSUB * n * 16},), "float16", align=1024)
    full = T.alloc_shared(({stages},), "uint64")
    empty = T.alloc_shared(({stages},), "uint64")
    bars = T.alloc_shared((2,), "uint64")
    tmem = T.alloc_shared((1,), "uint32")
    regs = T.alloc_local((32,), "float32")
    desc_a: T.uint64
    desc_b: T.uint64
    if warp == 0:
        T.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](tmem.ptr_to([0]), 256)
        if lane == 0:
            for i in T.serial({stages}):
                T.ptx.mbarrier.init.shared.b64(full.ptr_to([i]), 1)
                T.ptx.mbarrier.init.shared.b64(empty.ptr_to([i]), 1)
            T.ptx.mbarrier.init.shared.b64(bars.ptr_to([0]), 1)
            T.ptx.mbarrier.init.shared.b64(bars.ptr_to([1]), 1)
        T.ptx.tcgen05.fence__before_thread_sync()
    T.ptx.fence.proxy.async_.shared__cta()
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    T.ptx.tcgen05.fence__after_thread_sync()

    if warp == 0 and lane == 0:
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(bars.ptr_to([0]), {KSUB * n * 32})
        for j in T.unroll({KSUB}):
            T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
                b_s.ptr_to([j * {n * 16}]), T.address_of(b_map), 0, j * {n}, bars.ptr_to([0]))
        for k in T.serial({kt}):
            s = k % {stages}
            if k >= {stages}:
                T.cuda.mbarrier_wait(empty.ptr_to([s]), (k // {stages} - 1) % 2)
            T.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([s]), {tx})
            for j in T.unroll({KSUB}):
                T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
                    a_s.ptr_to([s, j * {M * 16}]), T.address_of(a_map), 0, ((k % {POOL}) * {KSUB} + j) * {M},
                    full.ptr_to([s]))
    elif warp == 1 and lane == 0:
        T.cuda.mbarrier_wait(bars.ptr_to([0]), 0)
        for k in T.serial({kt}):
            s = k % {stages}
            T.cuda.mbarrier_wait(full.ptr_to([s]), (k // {stages}) % 2)
            T.ptx.tcgen05.fence__after_thread_sync()
            for j in T.unroll({KSUB}):
                T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_a), a_s.ptr_to([s, j * {M * 16}]), ldo=1, sdo=16, swizzle=1)
                T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_b), b_s.ptr_to([j * {n * 16}]), ldo=1, sdo=16, swizzle=1)
                T.ptx["tcgen05.mma.cta_group::1.kind::f16"](tmem[0], desc_a, desc_b, T.uint32({idesc}),
                    T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0), T.ptx.pred(k > 0 or j > 0))
            T.ptx["{release}"](empty.ptr_to([s]))
        T.ptx["{commit}"](bars.ptr_to([1]))

    T.cuda.mbarrier_wait(bars.ptr_to([1]), 0)
    T.ptx.tcgen05.fence__after_thread_sync()
    if cta == 0:
        for c in T.serial({n // 32}):
            T.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                *[regs[i] for i in range(32)], tmem[0] + T.uint32(warp * 32 << 16) + T.Cast("uint32", c * 32))
            T.ptx.tcgen05.wait__ld.sync.aligned()
            for i in T.unroll(32):
                d[warp * 32 + lane, c * 32 + i] = regs[i]
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    if warp == 0:
        T.ptx.tcgen05.fence__after_thread_sync()
        T.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem[0], 256)
        T.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
"""
    return from_source(src)


def tensor_map(base, rows, box_rows):
    import tvm_ffi

    storage = (ctypes.c_uint8 * (128 + 63))()
    addr = (ctypes.addressof(storage) + 63) & ~63
    desc = ctypes.c_void_p(addr)
    tvm_ffi.get_global_func("runtime.cuTensorMapEncodeTiled")(
        desc, tvm_ffi.dtype("float16"), 2, ctypes.c_void_p(base.data_ptr()),
        16, rows, 32, 16, box_rows, 1, 1, 0, 1, 0, 0)
    return storage, desc


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=int, nargs="*", default=[64, 128, 256])
    ap.add_argument("--stages", type=int, nargs="*", default=[1, 2, 3, 4, 6])
    ap.add_argument("--kt", type=int, default=2048)
    ap.add_argument("--grid", type=int, default=0)
    args = ap.parse_args()
    info = device_info()
    grid = args.grid or info["sms"]
    emit({"bench": "b2_commit_restrict_a", **info})
    g = torch.Generator().manual_seed(7)
    # A pool: POOL tiles x KSUB sub-tiles x (128 x 16); logical A_t = [sub0 | sub1 | sub2 | sub3] along K.
    a = torch.randint(-1, 2, (POOL * KSUB * M, 16), generator=g).to(torch.float32)
    a_d = a.half().cuda()
    _ka, am = tensor_map(a_d, POOL * KSUB * M, M)
    reps = args.kt // POOL
    assert reps * POOL == args.kt
    for n in args.ns:
        b = torch.randint(-1, 2, (KSUB * n, 16), generator=g).to(torch.float32)
        b_d = b.half().cuda()
        _kb, bm = tensor_map(b_d, KSUB * n, n)
        ref = torch.zeros(M, n)
        for t in range(POOL):
            for j in range(KSUB):
                ref += a[(t * KSUB + j) * M:(t * KSUB + j + 1) * M] @ b[j * n:(j + 1) * n].T
        ref *= reps
        for stages in args.stages:
            for restrict in (False, True):
                rec = {"feature": "commit_sync_restrict_mma_a", "variant": "B_restrict_a" if restrict else "A_commit",
                       "N": n, "stages": stages, "kt": args.kt, "grid": grid}
                try:
                    fn = compile_kernel(build(grid, n, stages, args.kt, restrict))
                    d = torch.full((M, n), float("nan"), device="cuda")
                    fn(am, bm, d)
                    torch.cuda.synchronize()
                    rec["correct"] = bool(torch.equal(d.cpu(), ref))
                    t = time_launches(fn, am, bm, d, warmup=3, iters=10, repeats=5)
                    rec.update(t)
                    rec["ns_per_ktile"] = round(t["us_median"] * 1e3 / args.kt, 1)
                    rec["TFLOPs"] = round(2.0 * M * n * 64 * args.kt * grid / (t["us_median"] * 1e-6) / 1e12, 1)
                except Exception as e:  # noqa: BLE001
                    rec["error"] = f"{type(e).__name__}: {str(e).strip().splitlines()[-1][:300]}"
                emit(rec)


if __name__ == "__main__":
    main()
