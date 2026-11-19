"""B3.1 Mixed-precision packed math (sm_107f, PTX 9.4) vs unpack + f32x2 + pack.

Operation per bf16x2 word w (two bf16 lanes), per-lane f32 constants g, b, r:

    w' = bf16_rz( fma(w, g, b) + r )

* variant A (SM100 style): unpack bf16x2 -> two f32 (shift / and), ``fma.rn.f32x2``,
  ``add.rz.f32x2``, ``cvt.rz.bf16x2.f32`` (pack).
* variant B (SM107): ``fma.rn.f32x2.bf16x2.f32x2.f32x2`` (up-convert inside the FMA)
  + ``add.rz.bf16x2.f32x2.f32x2`` (round to bf16x2 inside the add).

Both are bit-identical by construction (bf16->f32 is exact; rz-to-f32 then rz-to-bf16
equals a single rz-to-bf16).

1. Throughput loop: each chain feeds w' back as w (loop-carried, nothing hoistable).
   Swept over K (independent chains per thread = ILP).
2. Realistic epilogue: x bf16x2 [N] and residual-free bias/scale per column, r = f32x2
   residual from global, y bf16x2 out.  Streaming, grid-stride.
"""

import numpy as np

from b3_util import BLOCK, BLOCKS_PER_SM, build, run_throughput, sass_hist, sm_clock_mhz, throughput_src
from common import device_info, emit, time_launches

FEATURE = "mixed_precision_packed"

DECLS = """    t = T.alloc_local(({k2},), "float32")
    tu = t.view("uint64")
    g2 = T.cuda.make_float2(T.float32(0.5), T.float32(0.75))
    b2 = T.cuda.make_float2(T.float32(0.25), T.float32(-0.125))
    r2 = T.cuda.make_float2(T.float32(0.375), T.float32(0.5))
    for q in T.unroll({k2}):
        t[q] = T.float32(1)"""

BODY = {
    "A_unpack_f32x2_pack": """        T.ptx.fma.rn.f32x2(tu[{j}], T.cuda.make_float2(T.reinterpret(T.shift_left(v[{j}], T.uint32(16)), ty="float32"),
                           T.reinterpret(v[{j}] & T.uint32(0xFFFF0000), ty="float32")), g2, b2)
        T.ptx["add.rz.f32x2"](tu[{j}], tu[{j}], r2)
        T.ptx["cvt.rz.bf16x2.f32"](v[{j}], t[2 * {j} + 1], t[2 * {j}])""",
    "B_mixed_fma_add": """        T.ptx["fma.rn.f32x2.bf16x2.f32x2.f32x2"](tu[{j}], v[{j}], g2, b2)
        T.ptx["add.rz.bf16x2.f32x2.f32x2"](v[{j}], tu[{j}], r2)""",
    # reference only (not a variant of the feature): the bare FFMA2 rate of this SM
    "C_ref_ffma2_only": """        T.ptx.fma.rn.f32x2(tu[{j}], tu[{j}], g2, b2)""",
}
TAIL = {"C_ref_ffma2_only": """    v[{j}] = v[{j}] ^ T.reinterpret(t[2 * {j}], ty="uint32")"""}


def realistic_src(variant: str, n_pairs: int, cols: int, grid: int) -> str:
    if variant.startswith("A"):
        body = """        T.ptx.fma.rn.f32x2(tu[0], T.cuda.make_float2(T.reinterpret(T.shift_left(w, T.uint32(16)), ty="float32"),
                           T.reinterpret(w & T.uint32(0xFFFF0000), ty="float32")),
                           T.cuda.make_float2(g[2 * c], g[2 * c + 1]),
                           T.cuda.make_float2(b[2 * c], b[2 * c + 1]))
        T.ptx["add.rz.f32x2"](tu[0], tu[0], T.cuda.make_float2(r[2 * i], r[2 * i + 1]))
        T.ptx["cvt.rz.bf16x2.f32"](o[0], t[1], t[0])"""
    else:
        body = """        T.ptx["fma.rn.f32x2.bf16x2.f32x2.f32x2"](tu[0], w, T.cuda.make_float2(g[2 * c], g[2 * c + 1]),
                                                 T.cuda.make_float2(b[2 * c], b[2 * c + 1]))
        T.ptx["add.rz.bf16x2.f32x2.f32x2"](o[0], tu[0], T.cuda.make_float2(r[2 * i], r[2 * i + 1]))"""
    nt = grid * BLOCK
    return f"""
@T.function
def epi(x: T.Tensor(({n_pairs},), "uint32"), r: T.Tensor(({2 * n_pairs},), "float32"),
        g: T.Tensor(({2 * cols},), "float32"), b: T.Tensor(({2 * cols},), "float32"),
        y: T.Tensor(({n_pairs},), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block={BLOCK}))
    gid = T.cuda.block_idx("x") * {BLOCK} + T.cuda.thread_idx("x")
    t = T.alloc_local((2,), "float32")
    tu = t.view("uint64")
    o = T.alloc_local((1,), "uint32")
    for s in T.serial({n_pairs // nt}):
        i = s * {nt} + gid
        c = i % {cols}
        w: T.let = x[i]
{body}
        y[i] = o[0]
"""


def _bf16_rz_bits(v32: np.ndarray) -> np.ndarray:
    return (v32.view(np.uint32) >> 16).astype(np.uint32)


def realistic_ref(x, r, g, b, cols):
    lo = (x << 16).view(np.float32)
    hi = (x & 0xFFFF0000).view(np.float32)
    c = np.arange(x.size) % cols
    t0 = (lo.astype(np.float64) * g[2 * c] + b[2 * c])  # exact product+sum in f64, then rn to f32
    t1 = (hi.astype(np.float64) * g[2 * c + 1] + b[2 * c + 1])
    t0, t1 = t0.astype(np.float32), t1.astype(np.float32)  # f64 fma -> rn f32 (double rounding negligible here)
    # add.rz: exact sum (f64 exact for these magnitudes) truncated -> f32 -> bf16 (rz)
    s0 = t0.astype(np.float64) + r[0::2].astype(np.float64)
    s1 = t1.astype(np.float64) + r[1::2].astype(np.float64)

    def rz32(v):
        f = v.astype(np.float32)
        over = np.abs(f.astype(np.float64)) > np.abs(v)
        bits = f.view(np.uint32) - over.astype(np.uint32)
        return bits.view(np.float32)

    return _bf16_rz_bits(rz32(s0)) | (_bf16_rz_bits(rz32(s1)) << 16)


def main():
    import torch

    info = device_info()
    sms = info["sms"]
    clk = sm_clock_mhz()
    mhz = float(clk["sm_mhz_max"]) if "sm_mhz_max" in clk else None
    emit({"feature": FEATURE, "device": info, **clk})
    grid = sms * BLOCKS_PER_SM
    iters = 2048
    rng = np.random.default_rng(1)
    for k in (1, 2, 4, 8):
        outs = {}
        words = rng.integers(0, 2**32, k * grid * BLOCK, dtype=np.uint64).astype(np.uint32)
        words = (words & 0x3FFF3FFF) | 0x3F003F00  # finite bf16 values in [0.5, 2)
        for variant, body in BODY.items():
            src = throughput_src("loop", grid, k, iters, DECLS.format(k2=2 * k), body, tail=TAIL.get(variant, ""))
            exe, cuda = build(src)
            t, out = run_throughput(exe, words, grid, k, iters, 1, sms, mhz)
            outs[variant] = out
            rec = {"feature": FEATURE, "bench": "loop", "variant": variant, "K_chains": k, "iters": iters,
                   "grid": grid, "block": BLOCK, "unit": "bf16x2 word updates", **t}
            if k == 8:
                rec["sass"] = sass_hist(cuda)
            emit(rec)
        emit({"feature": FEATURE, "bench": "loop", "K_chains": k,
              "A_eq_B_bitexact": bool((outs["A_unpack_f32x2_pack"] == outs["B_mixed_fma_add"]).all())})

    # realistic epilogue
    cols = 2048
    for n_pairs in (grid * BLOCK * 4, grid * BLOCK * 64):
        x = rng.standard_normal(2 * n_pairs).astype(np.float32)
        xb = (x.view(np.uint32) >> 16).astype(np.uint32)
        xw = (xb[0::2] | (xb[1::2] << 16)).astype(np.uint32)
        r = rng.standard_normal(2 * n_pairs).astype(np.float32)
        g = (rng.standard_normal(2 * cols) * 0.5 + 1).astype(np.float32)
        b = (rng.standard_normal(2 * cols) * 0.1).astype(np.float32)
        ref = realistic_ref(xw, r, g, b, cols)
        dx, dr, dg, db = (torch.from_numpy(a).cuda() for a in (xw, r, g, b))
        results = {}
        for variant in ("A_unpack_f32x2_pack", "B_mixed_fma_add"):
            exe, cuda = build(realistic_src(variant, n_pairs, cols, grid))
            dy = torch.zeros(n_pairs, dtype=torch.uint32, device="cuda")
            exe(dx, dr, dg, db, dy)
            torch.cuda.synchronize()
            y = dy.cpu().numpy()
            results[variant] = y
            t = time_launches(exe, dx, dr, dg, db, dy, warmup=5, iters=20, repeats=5)
            nbytes = n_pairs * (4 + 8 + 4)
            emit({"feature": FEATURE, "bench": "epilogue", "variant": variant, "n_pairs": n_pairs, **t,
                  "GBps": round(nbytes / (t["us_median"] * 1e3), 1),
                  "Gpairs_per_s": round(n_pairs / (t["us_median"] * 1e3), 1),
                  "ref_mismatch": int((y != ref).sum()), "sass": sass_hist(cuda) if n_pairs < 10**7 else None})
        emit({"feature": FEATURE, "bench": "epilogue", "n_pairs": n_pairs,
              "A_eq_B_bitexact": bool((results["A_unpack_f32x2_pack"] == results["B_mixed_fma_add"]).all())})


if __name__ == "__main__":
    main()
