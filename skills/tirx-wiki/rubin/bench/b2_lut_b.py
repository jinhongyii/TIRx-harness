"""B4 (agent mma): decompress::lut::b vs an FP8 GEMM with pre-expanded weights (same math).

Weight-streaming GEMM, the decode-time linear layer: y[128, Ntot] = act[128, K] @ W[Ntot, K]^T,
Ntot = 256 x #SMs, one CTA per SM owning 256 output channels. Each CTA streams its weight
slice through a STAGES-deep TMA ring (64B swizzle) together with the activation k-tile
(L2-resident, shared by all CTAs). One thread issues the MMAs, commit frees the slot.

Variant A (SM100 way): W stored as E4M3 (1 byte/elem, the codebook values pre-expanded);
  per 128-wide k-tile: 2 x tcgen05.mma.kind::f8f6f4 (K=64), two 256x64B W boxes.
Variant B (SM107): W stored as packed 3-bit codebook indices, one 64-byte row per 128 K
  (48 B used + 16 B pad, the layout of kernels/g2_lut_b_spcompress.py), so 0.5 byte/elem in
  HBM and smem; per k-tile 2 x tcgen05.mma.kind::f8f6f4.decompress::lut::b on the same
  256x64B box, descriptor bit 53 selecting the 24-byte segment. Codebook: 8 E4M3 values per
  8 output channels, held in TMEM.

Everything else (A tiles, ring depth, issue order, epilogue) is identical. Both must equal
the float64 reference exactly (small integer/half-integer values).
"""

from __future__ import annotations

import argparse
import ctypes

import numpy as np

from common import compile_kernel, device_info, emit, from_source, time_launches

M, NB, KT_W = 128, 256, 128  # rows, output channels per CTA, K per k-tile
LUT_COL = NB
E4M3 = {0: 0x00, 0.5: 0x30, 1: 0x38, 1.5: 0x3C, 2: 0x40, 2.5: 0x42, 3: 0x44, 3.5: 0x46,
        4: 0x48, 5: 0x4A, 6: 0x4C, 7: 0x4E}


def e4m3(values):
    v = np.asarray(values, np.float64)
    out = np.array([E4M3[abs(float(x))] | (0x80 if x < 0 else 0) for x in v.ravel()], np.uint8)
    return out.reshape(v.shape)


def build(grid, kt, stages, lut, fp8_k64=True):
    a_bytes = 2 * M * 64
    w_bytes = NB * 64 if lut else 2 * NB * 64
    tx = a_bytes + w_bytes
    w_tile = NB * 64 * (1 if lut else 2)
    # bit 29 = dense K=64 (sm_107f); without it f8f6f4 is K=32 per MMA (the SM100 shape).
    idesc = (1 << 4) | ((NB >> 3) << 17) | ((M >> 4) << 24) | ((1 << 29) if (lut or fp8_k64) else 0)
    ntot = grid * NB
    smem = stages * (a_bytes + w_tile) + 4096
    mode = ', shared_memory_mode="allow_oversized"' if smem > 227 * 1024 else ""
    if lut:
        loads_w = f"""            T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
                w_s.ptr_to([s, 0]), T.address_of(w_map), k * 64, cta * {NB}, full.ptr_to([s]))"""
        mmas = f"""            T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_b), w_s.ptr_to([s, 0]), ldo=0, sdo=32, swizzle=2)
            T.ptx["tcgen05.mma.cta_group::1.kind::f8f6f4.decompress::lut::b"](
                tmem[0], desc_a0, desc_b, tmem[0] + T.uint32({LUT_COL}), T.uint32({idesc}),
                T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0), T.ptx.pred(k > 0))
            T.ptx["tcgen05.mma.cta_group::1.kind::f8f6f4.decompress::lut::b"](
                tmem[0], desc_a1, desc_b | T.uint64({1 << 53}), tmem[0] + T.uint32({LUT_COL}), T.uint32({idesc}),
                T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0), T.ptx.pred(T.uint32(1)))"""
        lut_setup = f"""        T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_lut), lut_s.ptr_to([0]), ldo=0, sdo=8, swizzle=0)
        T.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](tmem[0] + T.uint32({LUT_COL}), desc_lut)"""
    else:
        loads_w = f"""            for h in T.unroll(2):
                T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
                    w_s.ptr_to([s, h * {NB * 64}]), T.address_of(w_map), k * {KT_W} + h * 64, cta * {NB}, full.ptr_to([s]))"""
        mmas = f"""            T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_b), w_s.ptr_to([s, 0]), ldo=0, sdo=32, swizzle=2)
            T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_b1), w_s.ptr_to([s, {NB * 64}]), ldo=0, sdo=32, swizzle=2)
""" + ("""
            T.ptx["tcgen05.mma.cta_group::1.kind::f8f6f4"](
                tmem[0], desc_a0, desc_b, T.uint32({idesc}),
                T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0), T.ptx.pred(k > 0))
            T.ptx["tcgen05.mma.cta_group::1.kind::f8f6f4"](
                tmem[0], desc_a1, desc_b1, T.uint32({idesc}),
                T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0), T.ptx.pred(T.uint32(1)))""" if fp8_k64 else """
            for h in T.unroll(2):
                for q in T.unroll(2):
                    T.ptx["tcgen05.mma.cta_group::1.kind::f8f6f4"](
                        tmem[0], T.Select(h == 0, desc_a0, desc_a1) + T.uint64(q * 2),
                        T.Select(h == 0, desc_b, desc_b1) + T.uint64(q * 2), T.uint32({idesc}),
                        T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0), T.ptx.pred(k > 0 or h > 0 or q > 0))""").format(idesc=idesc)
        lut_setup = "        pass"
    src = f"""
@T.function
def wstream(a_map: T.Ptr(T.TensorMap), w_map: T.Ptr(T.TensorMap), lut: T.Tensor((512,), "uint8"),
            y: T.Tensor(({M}, {ntot}), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block=128, dynamic_smem_bytes={smem}{mode}))
    cta = T.cuda.block_idx("x")
    warp = T.cuda.warp_in_warpgroup()
    lane = T.cuda.lane_id()
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    a_s = T.decl_tensor(T.ptr_byte_offset(pool.data, 0, ty=T.Ptr("uint8", "shared.dyn")),
        ty_args=[T.Tensor(({stages}, {a_bytes}), "uint8", scope="shared.dyn")])
    w_s = T.decl_tensor(T.ptr_byte_offset(pool.data, {stages * a_bytes}, ty=T.Ptr("uint8", "shared.dyn")),
        ty_args=[T.Tensor(({stages}, {w_tile}), "uint8", scope="shared.dyn")])
    lut_s = T.decl_tensor(T.ptr_byte_offset(pool.data, {stages * (a_bytes + w_tile)}, ty=T.Ptr("uint8", "shared.dyn")),
        ty_args=[T.Tensor((512,), "uint8", scope="shared.dyn")])
    full = T.decl_tensor(T.ptr_byte_offset(pool.data, {stages * (a_bytes + w_tile) + 512}, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor(({stages},), "uint64", scope="shared.dyn")])
    empty = T.decl_tensor(T.ptr_byte_offset(pool.data, {stages * (a_bytes + w_tile) + 512 + 8 * stages}, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor(({stages},), "uint64", scope="shared.dyn")])
    bars = T.decl_tensor(T.ptr_byte_offset(pool.data, {stages * (a_bytes + w_tile) + 512 + 16 * stages}, ty=T.Ptr("uint64", "shared.dyn")),
        ty_args=[T.Tensor((2,), "uint64", scope="shared.dyn")])
    tmem = T.decl_tensor(T.ptr_byte_offset(pool.data, {stages * (a_bytes + w_tile) + 512 + 16 * stages + 16}, ty=T.Ptr("uint32", "shared.dyn")),
        ty_args=[T.Tensor((1,), "uint32", scope="shared.dyn")])
    regs = T.alloc_local((32,), "float32")
    desc_a0: T.uint64
    desc_a1: T.uint64
    desc_b: T.uint64
    desc_b1: T.uint64
    desc_lut: T.uint64
    if warp == 0:
        T.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](tmem.ptr_to([0]), 512)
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
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(bars.ptr_to([0]), 512)
        T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
            lut_s.ptr_to([0]), lut.ptr_to([0]), 512, bars.ptr_to([0]))
        for k in T.serial({kt}):
            s = k % {stages}
            if k >= {stages}:
                T.cuda.mbarrier_wait(empty.ptr_to([s]), (k // {stages} - 1) % 2)
            T.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([s]), {tx})
            for h in T.unroll(2):
                T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"](
                    a_s.ptr_to([s, h * {M * 64}]), T.address_of(a_map), k * {KT_W} + h * 64, 0, full.ptr_to([s]))
{loads_w}
    elif warp == 1 and lane == 0:
        T.cuda.mbarrier_wait(bars.ptr_to([0]), 0)
        T.ptx.tcgen05.fence__after_thread_sync()
{lut_setup}
        for k in T.serial({kt}):
            s = k % {stages}
            T.cuda.mbarrier_wait(full.ptr_to([s]), (k // {stages}) % 2)
            T.ptx.tcgen05.fence__after_thread_sync()
            T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_a0), a_s.ptr_to([s, 0]), ldo=0, sdo=32, swizzle=2)
            T.cuda.tcgen05.encode_matrix_descriptor(T.address_of(desc_a1), a_s.ptr_to([s, {M * 64}]), ldo=0, sdo=32, swizzle=2)
{mmas}
            T.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](empty.ptr_to([s]))
        T.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](bars.ptr_to([1]))

    T.cuda.mbarrier_wait(bars.ptr_to([1]), 0)
    T.ptx.tcgen05.fence__after_thread_sync()
    for c in T.serial({NB // 32}):
        T.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
            *[regs[i] for i in range(32)], tmem[0] + T.uint32(warp * 32 << 16) + T.Cast("uint32", c * 32))
        T.ptx.tcgen05.wait__ld.sync.aligned()
        for i in T.unroll(32):
            y[warp * 32 + lane, cta * {NB} + c * 32 + i] = regs[i]
    T.ptx.tcgen05.fence__before_thread_sync()
    T.cuda.cta_sync()
    if warp == 0:
        T.ptx.tcgen05.fence__after_thread_sync()
        T.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](tmem[0], 512)
        T.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
"""
    return from_source(src)


def tensor_map(base, cols, rows, box_cols, box_rows):
    import tvm_ffi

    storage = (ctypes.c_uint8 * (128 + 63))()
    addr = (ctypes.addressof(storage) + 63) & ~63
    desc = ctypes.c_void_p(addr)
    tvm_ffi.get_global_func("runtime.cuTensorMapEncodeTiled")(
        desc, tvm_ffi.dtype("uint8"), 2, ctypes.c_void_p(base.data_ptr()),
        cols, rows, cols, box_cols, box_rows, 1, 1, 0, 2, 0, 0)  # 64B swizzle
    return storage, desc


def make_data(kt, pat_kt=8, seed=1073):
    rng = np.random.default_rng(seed)
    k = kt * KT_W
    act = rng.integers(-3, 4, (M, k)).astype(np.float64)
    choices = np.array(sorted(E4M3))
    codebooks = np.stack([rng.choice(choices, 8, replace=False) * rng.choice([-1, 1], 8)
                          for _ in range(NB // 8)])  # (32, 8)
    idx = rng.integers(0, 8, (NB, pat_kt, KT_W))  # weight pattern, tiled along K and across CTAs
    w_pat = codebooks[np.arange(NB)[:, None, None] // 8, idx]  # (NB, pat_kt, 128)
    # packed 3-bit indices, 48 B + 16 B pad per (row, k-tile)
    bits = ((idx[..., None] >> np.arange(3)) & 1).astype(np.uint8).reshape(NB, pat_kt, KT_W * 3)
    packed = np.zeros((NB, pat_kt, 64), np.uint8)
    packed[..., :48] = np.packbits(bits, axis=-1, bitorder="little")
    atom = np.zeros((32, 16), np.uint8)
    atom[: NB // 8, :8] = e4m3(codebooks)
    return act, w_pat, packed, atom.reshape(-1)


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--kt", type=int, default=160, help="k-tiles of 128 (K = 128*kt)")
    ap.add_argument("--stages", type=int, nargs="*", default=[2, 4])
    ap.add_argument("--grid", type=int, default=0)
    args = ap.parse_args()
    info = device_info()
    grid = args.grid or info["sms"]
    emit({"bench": "b2_lut_b", **info})
    kt, pat = args.kt, 8
    act, w_pat, packed, atom = make_data(kt, pat)
    reps = kt // pat
    assert reps * pat == kt
    w_full = np.tile(w_pat.reshape(NB, pat * KT_W), (1, reps))  # (NB, K)
    ref = torch.from_numpy(act) @ torch.from_numpy(w_full).T  # float64 (M, NB)
    assert torch.equal(ref.float().double(), ref)
    ntot = grid * NB
    a_d = torch.from_numpy(e4m3(act)).cuda()
    w8 = torch.from_numpy(e4m3(w_full)).cuda().repeat(grid, 1).contiguous()  # (ntot, K) bytes
    wl = torch.from_numpy(packed.reshape(NB, pat * 64)).cuda().repeat(grid, reps).contiguous()  # (ntot, kt*64)
    lut_d = torch.from_numpy(atom).cuda()
    _ka, am = tensor_map(a_d, kt * KT_W, M, 64, M)
    _k8, w8m = tensor_map(w8, kt * KT_W, ntot, 64, NB)
    _kl, wlm = tensor_map(wl, kt * 64, ntot, 64, NB)
    expect = ref.float().repeat(1, grid)
    for stages in args.stages:
        for lut, k64 in ((False, False), (False, True), (True, True)):
            wbytes = (wl if lut else w8).numel()
            variant = "B_lut3bit_k64" if lut else ("A2_fp8_k64_sm107" if k64 else "A1_fp8_k32_sm100")
            rec = {"feature": "decompress_lut_b", "variant": variant,
                   "M": M, "N": ntot, "K": kt * KT_W, "stages": stages, "grid": grid, "weight_bytes": wbytes,
                   "smem_bytes": stages * (2 * M * 64 + NB * 64 * (1 if lut else 2)) + 4096}
            try:
                fn = compile_kernel(build(grid, kt, stages, lut, k64))
                y = torch.full((M, ntot), float("nan"), device="cuda")
                wm = wlm if lut else w8m
                fn(am, wm, lut_d, y)
                torch.cuda.synchronize()
                rec["correct"] = bool(torch.equal(y.cpu(), expect))
                t = time_launches(fn, am, wm, lut_d, y, warmup=3, iters=10, repeats=5)
                rec.update(t)
                rec["weight_GBps"] = round(wbytes / (t["us_median"] * 1e-6) / 1e9, 1)
                rec["fp8_equiv_weight_GBps"] = round(w8.numel() / (t["us_median"] * 1e-6) / 1e9, 1)
                rec["TFLOPs"] = round(2.0 * M * ntot * kt * KT_W / (t["us_median"] * 1e-6) / 1e12, 1)
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {str(e).strip().splitlines()[-1][:300]}"
            emit(rec)


if __name__ == "__main__":
    main()
