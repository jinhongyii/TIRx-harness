"""B2: collector::b -- does latching B in the collector speed up B-stationary MMA loops?

Kernel: grid = #SMs, 128 threads. Each CTA TMA-loads R A sub-tiles (128 x K) and one
B tile (N x K, 32B-swizzled K-major) into shared memory once (outside the timed loop).
A is either read from shared memory ("ss") or first copied into Tensor Memory with
tcgen05.cp.128x256b ("ts", TMEM-resident A). One thread then issues ITERS x R
tcgen05.mma, cycling over the R A sub-tiles against the same B:

    for it: for r in 0..R-1: D[r % NACC] += A_r * B^T

Variant A: no collector qualifier (each MMA reads B from smem).
Variant B: .collector::b::fill on r=0, ::use on 0<r<R-1, ::lastuse on r=R-1.
Everything else (operands, issue order, accumulators) is identical. The timed region
is thread-local clock64 around the issue loop up to the commit-mbarrier completion,
plus CUDA-event time of the whole launch (all SMs). No global traffic in the loop.

Correctness: values in {-1,0,1} so FP32 accumulation is exact; CTA 0's accumulators
are compared bit-exactly against ITERS * sum_{r = j mod NACC} A_r @ B^T.
"""

from __future__ import annotations

import argparse
import ctypes

from common import compile_kernel, device_info, emit, from_source, time_launches

M = 128


def _idesc(kind, n):
    if kind == "f16":  # F32 accum, F16 A/B
        return (1 << 4) | ((n >> 3) << 17) | ((M >> 4) << 24)
    if kind == "f8f6f4":  # F32 accum, E4M3 A/B
        return (1 << 4) | ((n >> 3) << 17) | ((M >> 4) << 24)
    if kind == "ti16":  # S32 accum, S1Z4M11 A/B (PTX Table 51)
        return (2 << 4) | (3 << 7) | (3 << 10) | ((n >> 3) << 17) | ((M >> 4) << 24)
    if kind == "i8":  # S32 accum, signed int8 A/B
        return (2 << 4) | (1 << 7) | (1 << 10) | ((n >> 3) << 17) | ((M >> 4) << 24)
    raise ValueError(kind)


def _kdim(kind):
    return 16 if kind in ("f16", "ti16") else 32


def _elem(kind):
    return {"f16": "float16", "ti16": "uint16"}.get(kind, "uint8")


def _encode(x, kind):
    """float tensor of small ints -> device tensor in the operand format."""
    import torch

    if kind == "f16":
        return x.half()
    if kind == "f8f6f4":
        return x.to(torch.float8_e4m3fn).view(torch.uint8)
    if kind == "i8":
        return x.to(torch.int8).view(torch.uint8)
    if kind == "ti16":  # S1Z4M11: sign bit 15, magnitude in bits 0-10
        xi = x.to(torch.int32)
        code = xi.abs() | ((xi < 0).to(torch.int32) << 15)
        return code.to(torch.int16).view(torch.uint16)
    raise ValueError(kind)


def build(grid, kind, n, reuse, iters, a_src, collector):
    nacc = max(1, min(reuse, 256 // n))  # leave TMEM room for A tiles
    a_cols = 8 * reuse if a_src == "ts" else 0
    a_base = nacc * n
    tmem_cols = 512
    assert a_base + a_cols <= tmem_cols
    elem = _elem(kind)
    kdim = _kdim(kind)  # 32 bytes of K per row in every kind
    mma = f"tcgen05.mma.cta_group::1.kind::{kind}"
    idesc = _idesc(kind, n)
    lines = []
    for r in range(reuse):
        if collector and reuse > 1:
            q = ".collector::a::discard" + (".collector::b::fill" if r == 0 else (".collector::b::lastuse" if r == reuse - 1 else ".collector::b::use"))
        else:
            q = ""
        a_arg = f"tmem[0] + T.uint32({a_base + 8 * r})" if a_src == "ts" else f"desc_a{r}"
        acc = f"tmem[0] + T.uint32({(r % nacc) * n})"
        first = "it > 0" if r < nacc else "T.uint32(1)"
        lines.append(
            f'T.ptx["{mma}{q}"]({acc}, {a_arg}, desc_b, T.uint32({idesc}), '
            f"T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0), T.ptx.pred({first}))"
        )
    issue = "\n".join("            " + l for l in lines)
    decls = "\n".join(f"    desc_a{r}: T.uint64" for r in range(reuse))
    enc = "\n".join(
        f"        T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_a{r}), a_s.ptr_to([{r * M * kdim}]), ldo=1, sdo=16, swizzle=1)"
        for r in range(reuse))
    cps = "\n".join(
        f'            T.ptx["tcgen05.cp.cta_group::1.128x256b"](tmem[0] + T.uint32({a_base + 8 * r}), desc_a{r})'
        for r in range(reuse)) if a_src == "ts" else "            pass"
    tx = reuse * M * 32 + n * 32
    src = f"""
@T.function
def collector_b(a_map: T.Ptr(T.TensorMap), b_map: T.Ptr(T.TensorMap),
                d: T.Tensor(({nacc}, {M}, {n}), "float32"), cyc: T.Tensor(({grid},), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block=128))
    cta = T.cuda.block_idx("x")
    warp = T.cuda.warp_in_warpgroup()
    lane = T.cuda.lane_id()
    a_s = T.alloc_shared(({reuse * M * kdim},), "{elem}", align=1024)
    b_s = T.alloc_shared(({n * kdim},), "{elem}", align=1024)
    bars = T.alloc_shared((2,), "uint64")
    tmem = T.alloc_shared((1,), "uint32")
    regs = T.alloc_local((32,), "float32")
    t0 = T.alloc_local((1,), "int64")
    desc_b: T.uint64
{decls}
    if warp == 0:
        T.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](tmem.ptr_to([0]), {tmem_cols})
        if lane == 0:
            T.ptx.mbarrier.init.shared.b64(bars.ptr_to([0]), 1)
            T.ptx.mbarrier.init.shared.b64(bars.ptr_to([1]), 1)
        T.ptx.tcgen05.fence__before_thread_sync()
    T.ptx.fence.proxy.async_.shared__cta()
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    T.ptx.tcgen05.fence__after_thread_sync()

    if warp == 0 and lane == 0:
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(bars.ptr_to([0]), {tx})
        for r in T.unroll({reuse}):
            T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
                a_s.ptr_to([r * {M * kdim}]), T.address_of(a_map), 0, r * {M}, bars.ptr_to([0]))
        T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
            b_s.ptr_to([0]), T.address_of(b_map), 0, 0, bars.ptr_to([0]))
    elif warp == 1 and lane == 0:
        T.cuda.mbarrier_wait(bars.ptr_to([0]), 0)
        T.ptx.tcgen05.fence__after_thread_sync()
{enc}
        T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_b), b_s.ptr_to([0]), ldo=1, sdo=16, swizzle=1)
        if True:
{cps}
        t0[0] = T.cuda.clock64()
        for it in T.serial({iters}):
{issue}
        T.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](bars.ptr_to([1]))
        T.cuda.mbarrier_wait(bars.ptr_to([1]), 0)
        cyc[cta] = T.cuda.clock64() - t0[0]

    T.cuda.mbarrier_wait(bars.ptr_to([1]), 0)
    T.ptx.tcgen05.fence__after_thread_sync()
    if cta == 0:
        for j in T.serial({nacc}):
            for c in T.serial({n // 32}):
                T.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                    *[regs[i] for i in range(32)], tmem[0] + T.uint32(warp * 32 << 16) + T.Cast("uint32", j * {n} + c * 32))
                T.ptx.tcgen05.wait__ld.sync.aligned()
                for i in T.unroll(32):
                    d[j, warp * 32 + lane, c * 32 + i] = regs[i]
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    if warp == 0:
        T.ptx.tcgen05.fence__after_thread_sync()
        T.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem[0], {tmem_cols})
        T.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
"""
    return from_source(src), nacc


def tensor_map(base, dtype, cols, rows, box_rows):
    """2D K-major map, 32 B inner box, 32B swizzle."""
    import tvm_ffi

    storage = (ctypes.c_uint8 * (128 + 63))()
    addr = (ctypes.addressof(storage) + 63) & ~63
    desc = ctypes.c_void_p(addr)
    esz = base.element_size()
    tvm_ffi.get_global_func("runtime.cuTensorMapEncodeTiled")(
        desc, tvm_ffi.dtype(dtype), 2, ctypes.c_void_p(base.data_ptr()),
        cols, rows, cols * esz, cols, box_rows, 1, 1, 0, 1, 0, 0)
    return storage, desc


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="*", default=["f16", "f8f6f4"])
    ap.add_argument("--ns", type=int, nargs="*", default=[64, 128, 256])
    ap.add_argument("--reuse", type=int, nargs="*", default=[1, 2, 4, 8])
    ap.add_argument("--asrc", nargs="*", default=["ss", "ts"])
    ap.add_argument("--mmas", type=int, default=8192, help="MMAs per CTA in the timed loop")
    ap.add_argument("--grid", type=int, default=0)
    args = ap.parse_args()
    info = device_info()
    grid = args.grid or info["sms"]
    emit({"bench": "b2_collector_b", **info})
    g = torch.Generator().manual_seed(107)
    for kind in args.kinds:
        kdim = _kdim(kind)
        integer = kind in ("ti16", "i8")
        for a_src in args.asrc:
            if a_src == "ts" and kind != "f16":
                continue  # tcgen05.cp 128x256b A copy layout verified for f16 only
            for n in args.ns:
                for reuse in args.reuse:
                    iters = max(1, args.mmas // reuse)
                    a = torch.randint(-1, 2, (reuse * M, kdim), generator=g).to(torch.float32)
                    b = torch.randint(-1, 2, (n, kdim), generator=g).to(torch.float32)
                    a_raw = _encode(a, kind).cuda()
                    b_raw = _encode(b, kind).cuda()
                    tdt_name = _elem(kind)
                    ka, am = tensor_map(a_raw, tdt_name, kdim, reuse * M, M)
                    kb, bm = tensor_map(b_raw, tdt_name, kdim, n, n)
                    for collector in ([False, True] if reuse > 1 else [False]):
                        rec = {"feature": "collector_b", "variant": "B_collector" if collector else "A_plain",
                               "kind": kind, "a_src": a_src, "M": M, "N": n, "K": kdim, "reuse": reuse,
                               "iters": iters, "grid": grid}
                        try:
                            prim, nacc = build(grid, kind, n, reuse, iters, a_src, collector)
                            rec["nacc"] = nacc
                            fn = compile_kernel(prim)
                            d = torch.full((nacc, M, n), float("nan"), device="cuda")
                            cyc = torch.zeros(grid, dtype=torch.int64, device="cuda")
                            fn(am, bm, d, cyc)
                            torch.cuda.synchronize()
                            ref = torch.zeros(nacc, M, n)
                            for r in range(reuse):
                                ref[r % nacc] += a[r * M:(r + 1) * M] @ b.T
                            ref *= iters
                            got = d.cpu().view(torch.int32).double() if integer else d.cpu()
                            rec["correct"] = bool(torch.equal(got, ref.double() if integer else ref))
                            t = time_launches(fn, am, bm, d, cyc, warmup=3, iters=10, repeats=5)
                            rec.update(t)
                            c = cyc.cpu().double()
                            nmma = iters * reuse
                            rec["cyc_per_mma_med"] = round(float(c.median()) / nmma, 2)
                            rec["cyc_per_mma_max"] = round(float(c.max()) / nmma, 2)
                            flops = 2.0 * M * n * kdim * nmma * grid
                            rec["TFLOPs"] = round(flops / (t["us_median"] * 1e-6) / 1e12, 1)
                        except Exception as e:  # noqa: BLE001
                            rec["error"] = f"{type(e).__name__}: {str(e).strip().splitlines()[-1][:300]}"
                        emit(rec)


if __name__ == "__main__":
    main()
