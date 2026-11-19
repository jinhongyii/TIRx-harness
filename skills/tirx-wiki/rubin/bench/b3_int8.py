"""B3.4 Packed int8x4 ops (sm_107f: add.sat.s8x4, max.relu.s8x4, min.s8x4, set.eq.s8x4) vs the SM100 ways.

Epilogue op per 32-bit word (4 int8 lanes): y = min(relu(sat_s8(x + r)), HI)    ("relu6" in int8 units)
chain4 additionally computes the clamp-hit mask m = (y == HI) per lane and folds it back
(y ^= m & 0x01010101) so the compare is live.

Variants:
* B_packed    : add.sat.s8x4 + max.relu.s8x4 + min.s8x4 (+ set.eq.s8x4)
* A_intrinsic : CUDA SIMD-in-word intrinsics __vaddss4 / __vmaxs4 / __vmins4 (+ __vcmpeq4)
                (what an SM100 kernel calls; emulated with several integer ops on SM10x)
* A_scalar    : byte extract (shift / sign-extend), scalar add / max / min, repack

1. Throughput loop, loop-carried per word (r is a per-chain word with mixed-sign lanes).
2. Realistic: x, res int8 [N] (u32 words) from global -> y int8, streaming.
"""

import numpy as np

from b3_util import BLOCK, BLOCKS_PER_SM, build, run_throughput, sass_hist, sm_clock_mhz, throughput_src
from common import device_info, emit, time_launches

FEATURE = "packed_int8x4"
HI = 48
HI4 = HI * 0x01010101

DECLS = """    hi4 = T.uint32({hi4})
    z4 = T.uint32(0)
    rr = T.alloc_local(({k},), "uint32")
    m = T.alloc_local(({k},), "uint32")
    for q in T.unroll({k}):
        rr[q] = T.uint32(0x80255AC9) ^ T.shift_left(T.cast(T.cuda.thread_idx("x") + q, "uint32"), T.uint32(9))"""


def scalar_expr(xw: str, rw: str) -> str:
    lanes = []
    for b in range(4):
        # T.reinterpret, not T.cast: the TIR simplifier assumes int32(uint32) >= 0 and drops max(., 0)
        xs = f"T.shift_right(T.reinterpret(T.shift_left({xw}, T.uint32({24 - 8 * b})), ty=\"int32\"), 24)"
        rs = f"T.shift_right(T.reinterpret(T.shift_left({rw}, T.uint32({24 - 8 * b})), ty=\"int32\"), 24)"
        val = f"T.min(T.max(T.min(T.max({xs} + {rs}, -128), 127), 0), {HI})"
        lanes.append(f"T.shift_left(T.cast({val}, \"uint32\"), T.uint32({8 * b}))")
    return " | ".join(lanes)


def bodies(chain4: bool):
    tail_b = """
        T.ptx["set.eq.s8x4"](m[{j}], v[{j}], hi4)
        v[{j}] = v[{j}] ^ (m[{j}] & T.uint32(0x01010101))""" if chain4 else ""
    tail_a = """
        v[{j}] = v[{j}] ^ (T.call_pure_extern("__vcmpeq4", v[{j}], hi4, ty="uint32") & T.uint32(0x01010101))""" if chain4 else ""
    out = {
        "B_packed": """        T.ptx["add.sat.s8x4"](v[{j}], v[{j}], rr[{j}])
        T.ptx["max.relu.s8x4"](v[{j}], v[{j}], z4)
        T.ptx["min.s8x4"](v[{j}], v[{j}], hi4)""" + tail_b,
        "A_intrinsic": """        v[{j}] = T.call_pure_extern("__vmins4", T.call_pure_extern("__vmaxs4", T.call_pure_extern("__vaddss4", v[{j}], rr[{j}], ty="uint32"), z4, ty="uint32"), hi4, ty="uint32")""" + tail_a,
    }
    if not chain4:
        out["A_scalar"] = "        v[{j}] = " + scalar_expr("v[{j}]", "rr[{j}]")
    return out


def realistic_src(variant, nwords, grid):
    nt = grid * BLOCK
    if variant == "B_packed":
        op = """        T.ptx["add.sat.s8x4"](o[0], x[e], res[e])
        T.ptx["max.relu.s8x4"](o[0], o[0], z4)
        T.ptx["min.s8x4"](o[0], o[0], hi4)"""
    elif variant == "A_intrinsic":
        op = """        o[0] = T.call_pure_extern("__vmins4", T.call_pure_extern("__vmaxs4", T.call_pure_extern("__vaddss4", x[e], res[e], ty="uint32"), z4, ty="uint32"), hi4, ty="uint32")"""
    else:
        op = """        xw: T.let = x[e]
        rw: T.let = res[e]
        o[0] = """ + scalar_expr("xw", "rw")
    return f"""
@T.function
def epi(x: T.Tensor(({nwords},), "uint32"), res: T.Tensor(({nwords},), "uint32"), y: T.Tensor(({nwords},), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block={BLOCK}))
    gid = T.cuda.block_idx("x") * {BLOCK} + T.cuda.thread_idx("x")
    hi4 = T.uint32({HI4})
    z4 = T.uint32(0)
    o = T.alloc_local((1,), "uint32")
    for s in T.serial({nwords // nt}):
        e = s * {nt} + gid
{op}
        y[e] = o[0]
"""


def ref(x, r):
    a = x.view(np.int8).astype(np.int64)
    b = r.view(np.int8).astype(np.int64)
    return np.minimum(np.maximum(np.clip(a + b, -128, 127), 0), HI).astype(np.int8).view(np.uint32)


def main():
    import torch

    info = device_info()
    sms = info["sms"]
    clk = sm_clock_mhz()
    mhz = float(clk["sm_mhz_max"]) if "sm_mhz_max" in clk else None
    emit({"feature": FEATURE, "device": info, **clk})
    grid = sms * BLOCKS_PER_SM
    iters = 2048
    rng = np.random.default_rng(4)
    for chain4 in (False, True):
        for k in (2, 8):
            words = rng.integers(0, 2**32, k * grid * BLOCK, dtype=np.uint64).astype(np.uint32)
            outs = {}
            for variant, body in bodies(chain4).items():
                exe, cuda = build(throughput_src("loop", grid, k, iters, DECLS.format(k=k, hi4=HI4), body))
                t, out = run_throughput(exe, words, grid, k, iters, 1, sms, mhz)
                outs[variant] = out
                emit({"feature": FEATURE, "bench": "loop_chain4" if chain4 else "loop_chain3", "variant": variant,
                      "K_chains": k, "iters": iters, "unit": "int8x4 word epilogues", **t,
                      "sass": sass_hist(cuda) if k == 8 else None})
            b = outs["B_packed"]
            emit({"feature": FEATURE, "bench": "loop_chain4" if chain4 else "loop_chain3", "K_chains": k,
                  "eq_B_bitexact": {v: bool((o == b).all()) for v, o in outs.items()}})

    for nwords in (grid * BLOCK * 4, grid * BLOCK * 64):
        x = rng.integers(0, 2**32, nwords, dtype=np.uint64).astype(np.uint32)
        r = rng.integers(0, 2**32, nwords, dtype=np.uint64).astype(np.uint32)
        expect = ref(x, r)
        dx, dr = torch.from_numpy(x).cuda(), torch.from_numpy(r).cuda()
        for variant in ("A_scalar", "A_intrinsic", "B_packed"):
            exe, cuda = build(realistic_src(variant, nwords, grid))
            dy = torch.zeros(nwords, dtype=torch.uint32, device="cuda")
            exe(dx, dr, dy)
            torch.cuda.synchronize()
            y = dy.cpu().numpy()
            t = time_launches(exe, dx, dr, dy, warmup=5, iters=20, repeats=5)
            emit({"feature": FEATURE, "bench": "epilogue", "variant": variant, "nwords": nwords, **t,
                  "GBps": round(nwords * 12 / (t["us_median"] * 1e3), 1),
                  "mismatch_vs_ref": int((y != expect).sum()),
                  "sass": sass_hist(cuda) if nwords < 10**7 else None})


if __name__ == "__main__":
    main()
