"""B3.2 Scaled conversion ``cvt.rn.satfinite.scaled::n1::ue8m0.{e4m3x2,e2m1x2}.f32`` (sm_107f)
vs multiply-by-inverse-scale + plain ``cvt.rn.satfinite.{e4m3x2,e2m1x2}.f32``.

The UE8M0 scale is a run-time register value (code 130 -> 2^3 on even CTAs, 131 on odd
CTAs) so ptxas cannot fold it.  The inverse scale 2^-(code-127) for variant A is built
once outside the loop with integer bit math (exact; a power-of-two multiply is exact here,
so A and B must be bit-identical).

1. Throughput loop: per chain, a pair (x0 from state, x1 per-chain constant) is quantized
   and the code's LSB is fed back into x0's LSB (one LOP3 shared by all variants), so the
   chain is loop-carried and nothing is hoisted or dead.
   * A_mul2_cvt   : mul.rn.f32x2 (x * inv) + cvt
   * A_mul_cvt    : 2 x mul.rn.f32 + cvt
   * B_scaled_cvt : cvt...scaled::n1::ue8m0
2. Realistic MXFP8 quantizer: f32 activations [N] -> e4m3 codes + one UE8M0 per 32 elements
   (8 lanes x 4 elements, amax by 3 shfl.bfly, scale = floor(log2 amax) - 8).
"""

import numpy as np

from b3_util import BLOCK, BLOCKS_PER_SM, build, run_throughput, sass_hist, sm_clock_mhz, throughput_src
from common import device_info, emit, time_launches

FEATURE = "cvt_scaled_ue8m0"

FMTS = {"e4m3x2": "uint16", "e2m1x2": "uint8"}


def decls(fmt, k):
    return f"""    q = T.alloc_local(({k},), "{FMTS[fmt]}")
    p = T.alloc_local(({2 * k},), "float32")
    pu = p.view("uint64")
    # thread-varying on purpose: a block-uniform scale (blockIdx-derived) makes ptxas 13.5 ICE (C7907)
    sc: T.let = T.cast((T.cuda.thread_idx("x") & 1) + 130, "uint32")
    sc8: T.let = T.cast(sc, "uint8")
    inv: T.let = T.reinterpret(T.shift_left(T.uint32(254) - sc, T.uint32(23)), ty="float32")
    x1c: T.let = T.cast(T.cuda.thread_idx("x") % 64, "float32") * T.float32(3.25) + T.float32(1.5)"""


def bodies(fmt):
    fb = """
        v[{j}] = v[{j}] ^ (T.cast(q[{j}], "uint32") & T.uint32(1))"""
    return {
        "A_mul2_cvt": f"""        T.ptx.mul.rn.f32x2(pu[{{j}}], T.cuda.make_float2(T.reinterpret(v[{{j}}], ty="float32"), x1c),
                           T.cuda.make_float2(inv, inv))
        T.ptx["cvt.rn.satfinite.{fmt}.f32"](q[{{j}}], p[2 * {{j}} + 1], p[2 * {{j}}])""" + fb,
        "A_mul_cvt": f"""        T.ptx["mul.rn.f32"](p[2 * {{j}}], T.reinterpret(v[{{j}}], ty="float32"), inv)
        T.ptx["mul.rn.f32"](p[2 * {{j}} + 1], x1c, inv)
        T.ptx["cvt.rn.satfinite.{fmt}.f32"](q[{{j}}], p[2 * {{j}} + 1], p[2 * {{j}}])""" + fb,
        "B_scaled_cvt": f"""        T.ptx["cvt.rn.satfinite.scaled::n1::ue8m0.{fmt}.f32"](q[{{j}}], x1c, T.reinterpret(v[{{j}}], ty="float32"), sc8)""" + fb,
    }


def realistic_src(variant, n, grid):
    nt = grid * BLOCK
    if variant == "A":
        conv = """        inv: T.let = T.reinterpret(T.shift_left(T.uint32(254) - bits[0], T.uint32(23)), ty="float32")
        for h in T.unroll(2):
            T.ptx.mul.rn.f32x2(pu[0], T.cuda.make_float2(x[2 * h], x[2 * h + 1]), T.cuda.make_float2(inv, inv))
            T.ptx["cvt.rn.satfinite.e4m3x2.f32"](q16[h], p[1], p[0])"""
    else:
        conv = """        for h in T.unroll(2):
            T.ptx["cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.f32"](q16[h], x[2 * h + 1], x[2 * h], scale8)"""
    bfly = "\n".join(
        f"        red[0] = T.max(red[0], T.cuda.__shfl_xor_sync(full, red[0], {o}, 32))" for o in (4, 2, 1))
    return f"""
@T.function
def mxq(a: T.Tensor(({n},), "float32"), y: T.Tensor(({n // 4},), "uint32"), ys: T.Tensor(({n // 32},), "uint8")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block={BLOCK}))
    gid = T.cuda.block_idx("x") * {BLOCK} + T.cuda.thread_idx("x")
    full = T.uint32(0xFFFFFFFF)
    x = T.alloc_local((4,), "float32")
    p = T.alloc_local((2,), "float32")
    pu = p.view("uint64")
    red = T.alloc_local((1,), "float32")
    bits = T.alloc_local((1,), "uint32")
    q16 = T.alloc_local((2,), "uint16")
    for s in T.serial({n // (4 * nt)}):
        i = s * {nt} + gid
        for j in T.unroll(4):
            x[j] = a[i * 4 + j]
        red[0] = T.max(T.max(T.fabs(x[0]), T.fabs(x[1])), T.max(T.fabs(x[2]), T.fabs(x[3])))
{bfly}
        bits[0] = ((T.reinterpret(red[0], ty="uint32") >> T.uint32(23)) & T.uint32(0xFF)) - T.uint32(8)
        scale8: T.let = T.cast(bits[0], "uint8")
{conv}
        y[i] = T.cast(q16[0], "uint32") | T.shift_left(T.cast(q16[1], "uint32"), T.uint32(16))
        if i % 8 == 0:
            ys[i // 8] = scale8
"""


def realistic_ref(a):
    import ml_dtypes

    blk = a.reshape(-1, 32)
    amax = np.abs(blk).max(axis=1)
    code = ((amax.view(np.uint32) >> 23) & 0xFF).astype(np.int64) - 8
    scaled = blk.astype(np.float64) * np.exp2(-(code - 127).astype(np.float64))[:, None]
    q = np.clip(scaled, -448, 448).astype(np.float32).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return q.reshape(-1).view(np.uint32), code.astype(np.uint8)


def main():
    import torch

    info = device_info()
    sms = info["sms"]
    clk = sm_clock_mhz()
    mhz = float(clk["sm_mhz_max"]) if "sm_mhz_max" in clk else None
    emit({"feature": FEATURE, "device": info, **clk})
    grid = sms * BLOCKS_PER_SM
    iters = 2048
    rng = np.random.default_rng(2)
    for fmt in FMTS:
        for k in (2, 8):
            x0 = (rng.uniform(1, 40 if fmt == "e2m1x2" else 2000, k * grid * BLOCK)).astype(np.float32)
            words = x0.view(np.uint32).copy()
            outs = {}
            for variant, body in bodies(fmt).items():
                exe, cuda = build(throughput_src("loop", grid, k, iters, decls(fmt, k), body))
                t, out = run_throughput(exe, words, grid, k, iters, 1, sms, mhz)
                outs[variant] = out
                emit({"feature": FEATURE, "bench": "loop", "fmt": fmt, "variant": variant, "K_chains": k,
                      "iters": iters, "grid": grid, "unit": "pair conversions", **t,
                      "sass": sass_hist(cuda) if k == 8 else None})
            ref = outs["B_scaled_cvt"]
            emit({"feature": FEATURE, "bench": "loop", "fmt": fmt, "K_chains": k,
                  "A_eq_B_bitexact": {v: bool((o == ref).all()) for v, o in outs.items()},
                  "state_changed": bool((ref != words).any())})

    for n in (grid * BLOCK * 4 * 4, grid * BLOCK * 4 * 64):
        a = (rng.standard_normal(n) * np.repeat(np.exp2(rng.integers(-6, 7, n // 32)), 32)).astype(np.float32)
        ref_q, ref_s = realistic_ref(a)
        da = torch.from_numpy(a).cuda()
        res = {}
        for variant in ("A", "B"):
            exe, cuda = build(realistic_src(variant, n, grid))
            dy = torch.zeros(n // 4, dtype=torch.uint32, device="cuda")
            ds = torch.zeros(n // 32, dtype=torch.uint8, device="cuda")
            exe(da, dy, ds)
            torch.cuda.synchronize()
            y, s = dy.cpu().numpy(), ds.cpu().numpy()
            res[variant] = y
            t = time_launches(exe, da, dy, ds, warmup=5, iters=20, repeats=5)
            emit({"feature": FEATURE, "bench": "mxfp8_quant", "variant": variant, "n": n, **t,
                  "GBps": round(n * (4 + 1 + 1 / 32) / (t["us_median"] * 1e3), 1),
                  "Gelem_per_s": round(n / (t["us_median"] * 1e3), 1),
                  "q_mismatch_vs_ref": int((y.view(np.uint8) != ref_q.view(np.uint8)).sum()),
                  "scale_mismatch_vs_ref": int((s != ref_s).sum()),
                  "sass": sass_hist(cuda) if n < 10**7 else None})
        emit({"feature": FEATURE, "bench": "mxfp8_quant", "n": n, "A_eq_B_bitexact": bool((res["A"] == res["B"]).all())})


if __name__ == "__main__":
    main()
