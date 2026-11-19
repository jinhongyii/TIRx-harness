"""B3.3 ``sin/cos.approx.2pi.ftz.f32`` (PTX 9.5; angle in turns) vs ``mul 2pi`` + ``sin/cos.approx.ftz.f32``.

1. Throughput loop (chain x' = sin(2 pi x), x in [-1, 1]):
   * A_mul2pi_sin : mul.rn.f32 (x * 2pi) + sin.approx.ftz.f32
   * B_sin2pi     : sin.approx.2pi.ftz.f32
   * A_mul2pi_sincos / B_sincos2pi : sin and cos of the same angle, x' = s + c (RoPE needs both)
2. Accuracy vs float64 for RoPE angles pos * inv_freq (head_dim 128, base 1e4, pos up to 128K):
   * A_rad_direct      : sin.approx(f32(pos * inv_freq_rad))            (naive radians, no reduction)
   * A_rad_cody_waite  : radians reduced with k = rint(theta/2pi), two-constant Cody-Waite fma, then sin.approx
   * A_turn_mul2pi     : t = pos * freq_turn (f32), f = t - rint(t) (exact), sin.approx(f * 2pi)
   * B_turn_2pi        : same f, sin.approx.2pi(f)
   * B_turn_2pi_noreduce : sin.approx.2pi(t) on the unreduced turn count (outside the [-50,50] bound)
   Errors are reported vs (a) the exact RoPE value sin(pos * inv_freq) in float64 and
   (b) the exact sine of the f32 argument the instruction actually got (isolates the instruction).
3. Realistic: RoPE on bf16x2 Q [T tokens, 64 pairs], position = token index, angle in turns reduced
   exactly, A = mul 2pi + sin/cos.approx, B = sin/cos.approx.2pi, rotation in f32, bf16 out.
"""

import numpy as np

from b3_util import BLOCK, BLOCKS_PER_SM, build, run_throughput, sass_hist, sm_clock_mhz, throughput_src
from common import device_info, emit, time_launches, from_source, compile_kernel

FEATURE = "sin_cos_2pi"
TWO_PI = float(np.float32(2 * np.pi))

DECLS = """    s = T.alloc_local(({k},), "float32")
    c = T.alloc_local(({k},), "float32")
    a = T.alloc_local(({k},), "float32")"""

BODY = {
    "A_mul2pi_sin": f"""        T.ptx["mul.rn.f32"](a[{{j}}], T.reinterpret(v[{{j}}], ty="float32"), T.float32({TWO_PI!r}))
        T.ptx["sin.approx.ftz.f32"](s[{{j}}], a[{{j}}])
        v[{{j}}] = T.reinterpret(s[{{j}}], ty="uint32")""",
    "B_sin2pi": """        T.ptx["sin.approx.2pi.ftz.f32"](s[{j}], T.reinterpret(v[{j}], ty="float32"))
        v[{j}] = T.reinterpret(s[{j}], ty="uint32")""",
    "A_mul2pi_sincos": f"""        T.ptx["mul.rn.f32"](a[{{j}}], T.reinterpret(v[{{j}}], ty="float32"), T.float32({TWO_PI!r}))
        T.ptx["sin.approx.ftz.f32"](s[{{j}}], a[{{j}}])
        T.ptx["cos.approx.ftz.f32"](c[{{j}}], a[{{j}}])
        T.ptx["add.rn.f32"](a[{{j}}], s[{{j}}], c[{{j}}])
        v[{{j}}] = T.reinterpret(a[{{j}}], ty="uint32")""",
    "B_sincos2pi": """        T.ptx["sin.approx.2pi.ftz.f32"](s[{j}], T.reinterpret(v[{j}], ty="float32"))
        T.ptx["cos.approx.2pi.ftz.f32"](c[{j}], T.reinterpret(v[{j}], ty="float32"))
        T.ptx["add.rn.f32"](a[{j}], s[{j}], c[{j}])
        v[{j}] = T.reinterpret(a[{j}], ty="uint32")""",
}

HEAD_DIM, BASE = 128, 10000.0
PAIRS = HEAD_DIM // 2
CW_HI = float(np.float32(2 * np.pi))
CW_LO = float(np.float32(2 * np.pi - np.float64(np.float32(2 * np.pi))))
INV_2PI = float(np.float32(1 / (2 * np.pi)))
VARIANTS = ("A_rad_direct", "A_rad_cody_waite", "A_turn_mul2pi", "B_turn_2pi", "B_turn_2pi_noreduce",
            "A_turn_split_mul2pi", "B_turn_split_2pi")


def accuracy_src(npos):
    n = npos * PAIRS
    return f"""
@T.function
def acc(pos: T.Tensor(({npos},), "int32"), fr: T.Tensor(({PAIRS},), "float32"), ft: T.Tensor(({PAIRS},), "float32"),
        ftl: T.Tensor(({PAIRS},), "float32"),
        out_s: T.Tensor(({len(VARIANTS)}, {n}), "float32"), out_c: T.Tensor(({len(VARIANTS)}, {n}), "float32"),
        arg: T.Tensor(({len(VARIANTS)}, {n}), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={n // BLOCK}, block={BLOCK}))
    g = T.cuda.block_idx("x") * {BLOCK} + T.cuda.thread_idx("x")
    p = T.cast(pos[g // {PAIRS}], "float32")
    i = g % {PAIRS}
    th = T.alloc_local((1,), "float32")
    k = T.alloc_local((1,), "float32")
    r = T.alloc_local((1,), "float32")
    t = T.alloc_local((1,), "float32")
    f = T.alloc_local((1,), "float32")
    a = T.alloc_local((1,), "float32")
    sv = T.alloc_local((1,), "float32")
    cv = T.alloc_local((1,), "float32")
    T.ptx["mul.rn.f32"](th[0], p, fr[i])
    # 0 radians direct
    T.ptx["sin.approx.ftz.f32"](sv[0], th[0])
    T.ptx["cos.approx.ftz.f32"](cv[0], th[0])
    out_s[0, g] = sv[0]
    out_c[0, g] = cv[0]
    arg[0, g] = th[0]
    # 1 radians, Cody-Waite reduction
    T.ptx["mul.rn.f32"](k[0], th[0], T.float32({INV_2PI!r}))
    T.ptx["cvt.rni.f32.f32"](k[0], k[0])
    T.ptx["fma.rn.f32"](r[0], T.float32(0) - k[0], T.float32({CW_HI!r}), th[0])
    T.ptx["fma.rn.f32"](r[0], T.float32(0) - k[0], T.float32({CW_LO!r}), r[0])
    T.ptx["sin.approx.ftz.f32"](sv[0], r[0])
    T.ptx["cos.approx.ftz.f32"](cv[0], r[0])
    out_s[1, g] = sv[0]
    out_c[1, g] = cv[0]
    arg[1, g] = r[0]
    # turns, exact reduction
    T.ptx["mul.rn.f32"](t[0], p, ft[i])
    T.ptx["cvt.rni.f32.f32"](k[0], t[0])
    T.ptx["sub.rn.f32"](f[0], t[0], k[0])
    # 2 turns * 2pi -> sin.approx
    T.ptx["mul.rn.f32"](a[0], f[0], T.float32({TWO_PI!r}))
    T.ptx["sin.approx.ftz.f32"](sv[0], a[0])
    T.ptx["cos.approx.ftz.f32"](cv[0], a[0])
    out_s[2, g] = sv[0]
    out_c[2, g] = cv[0]
    arg[2, g] = a[0]
    # 3 turns -> sin.approx.2pi
    T.ptx["sin.approx.2pi.ftz.f32"](sv[0], f[0])
    T.ptx["cos.approx.2pi.ftz.f32"](cv[0], f[0])
    out_s[3, g] = sv[0]
    out_c[3, g] = cv[0]
    arg[3, g] = f[0]
    # 4 unreduced turns -> sin.approx.2pi
    T.ptx["sin.approx.2pi.ftz.f32"](sv[0], t[0])
    T.ptx["cos.approx.2pi.ftz.f32"](cv[0], t[0])
    out_s[4, g] = sv[0]
    out_c[4, g] = cv[0]
    arg[4, g] = t[0]
    # 5/6: higher-precision angle in turns: freq as hi+lo f32 pair, exact product error via fma
    T.ptx["fma.rn.f32"](r[0], p, ft[i], T.float32(0) - t[0])
    T.ptx["fma.rn.f32"](r[0], p, ftl[i], r[0])
    T.ptx["add.rn.f32"](f[0], f[0], r[0])
    T.ptx["mul.rn.f32"](a[0], f[0], T.float32({TWO_PI!r}))
    T.ptx["sin.approx.ftz.f32"](sv[0], a[0])
    T.ptx["cos.approx.ftz.f32"](cv[0], a[0])
    out_s[5, g] = sv[0]
    out_c[5, g] = cv[0]
    arg[5, g] = a[0]
    T.ptx["sin.approx.2pi.ftz.f32"](sv[0], f[0])
    T.ptx["cos.approx.2pi.ftz.f32"](cv[0], f[0])
    out_s[6, g] = sv[0]
    out_c[6, g] = cv[0]
    arg[6, g] = f[0]
"""


def rope_src(variant, tokens, grid):
    nt = grid * BLOCK
    n = tokens * PAIRS
    if variant == "A":
        trig = f"""        T.ptx["mul.rn.f32"](a[0], fr[0], T.float32({TWO_PI!r}))
        T.ptx["sin.approx.ftz.f32"](sn[0], a[0])
        T.ptx["cos.approx.ftz.f32"](cs[0], a[0])"""
    else:
        trig = """        T.ptx["sin.approx.2pi.ftz.f32"](sn[0], fr[0])
        T.ptx["cos.approx.2pi.ftz.f32"](cs[0], fr[0])"""
    return f"""
@T.function
def rope(x: T.Tensor(({n},), "uint32"), ft: T.Tensor(({PAIRS},), "float32"), y: T.Tensor(({n},), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block={BLOCK}))
    gid = T.cuda.block_idx("x") * {BLOCK} + T.cuda.thread_idx("x")
    t = T.alloc_local((1,), "float32")
    kk = T.alloc_local((1,), "float32")
    fr = T.alloc_local((1,), "float32")
    a = T.alloc_local((1,), "float32")
    sn = T.alloc_local((1,), "float32")
    cs = T.alloc_local((1,), "float32")
    o = T.alloc_local((1,), "uint32")
    for s in T.serial({n // nt}):
        e = s * {nt} + gid
        i = e % {PAIRS}
        w: T.let = x[e]
        T.ptx["mul.rn.f32"](t[0], T.cast(e // {PAIRS}, "float32"), ft[i])
        T.ptx["cvt.rni.f32.f32"](kk[0], t[0])
        T.ptx["sub.rn.f32"](fr[0], t[0], kk[0])
{trig}
        x0: T.let = T.reinterpret(T.shift_left(w, T.uint32(16)), ty="float32")
        x1: T.let = T.reinterpret(w & T.uint32(0xFFFF0000), ty="float32")
        T.ptx.cvt.rn.bf16x2.f32(o[0], x1 * cs[0] + x0 * sn[0], x0 * cs[0] - x1 * sn[0])
        y[e] = o[0]
"""


def freqs():
    i = np.arange(PAIRS, dtype=np.float64)
    inv = BASE ** (-2.0 * i / HEAD_DIM)
    turns = inv / (2 * np.pi)
    hi = turns.astype(np.float32)
    return inv, inv.astype(np.float32), hi, (turns - hi.astype(np.float64)).astype(np.float32)


def main():
    import torch

    info = device_info()
    sms = info["sms"]
    clk = sm_clock_mhz()
    mhz = float(clk["sm_mhz_max"]) if "sm_mhz_max" in clk else None
    emit({"feature": FEATURE, "device": info, **clk})
    grid = sms * BLOCKS_PER_SM
    iters = 1024
    rng = np.random.default_rng(3)
    for k in (2, 8):
        words = rng.uniform(-0.5, 0.5, k * grid * BLOCK).astype(np.float32).view(np.uint32).copy()
        for variant, body in BODY.items():
            exe, cuda = build(throughput_src("loop", grid, k, iters, DECLS.format(k=k), body))
            t, out = run_throughput(exe, words, grid, k, iters, 1, sms, mhz)
            emit({"feature": FEATURE, "bench": "loop", "variant": variant, "K_chains": k, "iters": iters,
                  "unit": "angle evaluations (sin, or sin+cos)", **t, "sass": sass_hist(cuda) if k == 8 else None})

    # accuracy
    inv64, fr32, ft32, ftl32 = freqs()
    npos = 4096
    pos = np.unique(np.concatenate([np.linspace(0, 131071, npos - 64).astype(np.int64),
                                    131071 - np.arange(64)])).astype(np.int32)
    pos = np.resize(pos, npos).astype(np.int32)
    exe = compile_kernel(from_source(accuracy_src(npos)))
    n = npos * PAIRS
    d = {nm: torch.zeros((len(VARIANTS), n), dtype=torch.float32, device="cuda") for nm in ("s", "c", "arg")}
    exe(torch.from_numpy(pos).cuda(), torch.from_numpy(fr32).cuda(), torch.from_numpy(ft32).cuda(),
        torch.from_numpy(ftl32).cuda(), d["s"], d["c"], d["arg"])
    torch.cuda.synchronize()
    S, C, A = (d[x].cpu().numpy().astype(np.float64) for x in ("s", "c", "arg"))
    P = np.repeat(pos.astype(np.float64), PAIRS)
    true_ang = P * np.tile(inv64, npos)  # exact RoPE angle (radians)
    ref_s, ref_c = np.sin(true_ang), np.cos(true_ang)
    for vi, v in enumerate(VARIANTS):
        argrad = A[vi] * (2 * np.pi if v.startswith("B") else 1.0)
        inst_s, inst_c = np.sin(argrad), np.cos(argrad)
        for lo, hi in ((0, 4096), (4096, 32768), (32768, 131072)):
            m = (P >= lo) & (P < hi)
            emit({"feature": FEATURE, "bench": "accuracy", "variant": v, "pos_range": [lo, hi], "points": int(m.sum()),
                  "maxerr_vs_exact_rope": float(max(np.abs(S[vi] - ref_s)[m].max(), np.abs(C[vi] - ref_c)[m].max())),
                  "meanerr_vs_exact_rope": float((np.abs(S[vi] - ref_s)[m].mean() + np.abs(C[vi] - ref_c)[m].mean()) / 2),
                  "maxerr_vs_exact_sin_of_given_arg": float(max(np.abs(S[vi] - inst_s)[m].max(),
                                                               np.abs(C[vi] - inst_c)[m].max()))})

    # realistic RoPE
    for tokens in (4096, 131072):
        nn = tokens * PAIRS
        xw = rng.integers(0, 2**32, nn, dtype=np.uint64).astype(np.uint32)
        xw = (xw & 0x807F807F) | 0x3F803F80  # bf16 lanes in +-[1, 2)
        dx = torch.from_numpy(xw).cuda()
        dft = torch.from_numpy(ft32).cuda()
        outs = {}
        tt = np.arange(nn) // PAIRS
        ang = (tt.astype(np.float32) * np.tile(ft32, tokens)).astype(np.float32)
        frac = (ang - np.rint(ang)).astype(np.float64)
        x0 = (xw << 16).view(np.float32).astype(np.float64)
        x1 = (xw & 0xFFFF0000).view(np.float32).astype(np.float64)
        sn, cs = np.sin(2 * np.pi * frac), np.cos(2 * np.pi * frac)
        r0, r1 = x0 * cs - x1 * sn, x1 * cs + x0 * sn
        for variant in ("A", "B"):
            exe, cuda = build(rope_src(variant, tokens, nn // (BLOCK * 8)))
            dy = torch.zeros(nn, dtype=torch.uint32, device="cuda")
            exe(dx, dft, dy)
            torch.cuda.synchronize()
            y = dy.cpu().numpy()
            outs[variant] = y
            y0 = (y << 16).view(np.float32).astype(np.float64)
            y1 = (y & 0xFFFF0000).view(np.float32).astype(np.float64)
            t = time_launches(exe, dx, dft, dy, warmup=5, iters=20, repeats=5)
            emit({"feature": FEATURE, "bench": "rope_bf16", "variant": variant, "tokens": tokens, **t,
                  "Gpairs_per_s": round(nn / (t["us_median"] * 1e3), 1),
                  "GBps": round(nn * 8 / (t["us_median"] * 1e3), 1),
                  "maxerr_vs_f64": float(max(np.abs(y0 - r0).max(), np.abs(y1 - r1).max())),
                  "sass": sass_hist(cuda) if tokens == 4096 else None})
        emit({"feature": FEATURE, "bench": "rope_bf16", "tokens": tokens,
              "A_vs_B_words_differ": int((outs["A"] != outs["B"]).sum()), "words": nn})


if __name__ == "__main__":
    main()
