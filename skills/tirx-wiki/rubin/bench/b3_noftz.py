"""B3.5 ``.noftz`` f32 red/atom (PTX 9.4) vs default ``red/atom.global.add.f32``.

1. Correctness on subnormals: 32768 threads each add a subnormal increment into 64 f32
   accumulators that start at a subnormal / zero / normal value.  Compare to the exact
   (float64) sum.  Variants: red default, red .noftz, atom default, atom .noftz.
2. Throughput: every thread issues R reductions to address (gid*R + r) % M, sweeping M
   (contention: M=1 all on one word ... M=4M no reuse).  red default vs red .noftz.
"""

import sys

import numpy as np

from b3_util import BLOCK, build
from common import device_info, emit, time_launches

FEATURE = "noftz_f32_red_atom"
OPS = {
    "red_default": 'T.ptx["red.global.add.f32"](acc.ptr_to([{idx}]), {val})',
    "red_noftz": 'T.ptx["red.global.add.noftz.f32"](acc.ptr_to([{idx}]), {val})',
    "atom_default": 'T.ptx["atom.global.add.f32"](old[0], acc.ptr_to([{idx}]), {val})',
    "atom_noftz": 'T.ptx["atom.global.add.noftz.f32"](old[0], acc.ptr_to([{idx}]), {val})',
}


def correctness_src(op, nthreads, nacc):
    return f"""
@T.function
def k(inc: T.Tensor(({nthreads},), "float32"), acc: T.Tensor(({nacc},), "float32"),
      oldsum: T.Tensor(({nthreads},), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={nthreads // BLOCK}, block={BLOCK}))
    gid = T.cuda.block_idx("x") * {BLOCK} + T.cuda.thread_idx("x")
    old = T.alloc_local((1,), "float32")
    old[0] = T.float32(0)
    {OPS[op].format(idx=f"gid % {nacc}", val="inc[gid]")}
    oldsum[gid] = old[0]
"""


def throughput_src(op, grid, reps, m):
    return f"""
@T.function
def k(acc: T.Tensor(({m},), "float32"), sink: T.Tensor(({grid * BLOCK},), "float32"), val: T.Tensor((1,), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block={BLOCK}))
    gid = T.cuda.block_idx("x") * {BLOCK} + T.cuda.thread_idx("x")
    old = T.alloc_local((1,), "float32")
    old[0] = T.float32(0)
    for r in T.serial({reps}):
        {OPS[op].format(idx=f"(gid * {reps} + r) % {m}", val="val[0]")}
    sink[gid] = old[0]
"""


def main():
    import torch

    info = device_info()
    emit({"feature": FEATURE, "device": info})
    nthreads, nacc = 32768, 64
    sub = np.float32(2.0 ** -140)  # subnormal (min normal is 2^-126)
    rng = np.random.default_rng(5)
    inc = (sub * rng.integers(1, 64, nthreads)).astype(np.float32)
    for start_name, start in () if "--tp-only" in sys.argv else (("zero", 0.0), ("subnormal", float(np.float32(2.0 ** -130))), ("normal_1e-30", 1e-30)):
        acc0 = np.full(nacc, start, np.float32)
        exact = acc0.astype(np.float64) + np.bincount(np.arange(nthreads) % nacc, weights=inc.astype(np.float64),
                                                      minlength=nacc)
        for op in OPS:
            exe, cuda = build(correctness_src(op, nthreads, nacc))
            dacc = torch.from_numpy(acc0.copy()).cuda()
            exe(torch.from_numpy(inc).cuda(), dacc, torch.zeros(nthreads, dtype=torch.float32, device="cuda"))
            torch.cuda.synchronize()
            got = dacc.cpu().numpy().astype(np.float64)
            emit({"feature": FEATURE, "bench": "subnormal_sum", "variant": op, "start": start_name,
                  "exact_mean": float(exact.mean()), "got_mean": float(got.mean()),
                  "max_rel_err": float(np.max(np.abs(got - exact) / exact)) if exact.max() > 0 else None,
                  "all_zero": bool((got == 0).all())})

    grid = info["sms"] * 8
    reps = 64
    # value passed at run time (a subnormal f32 literal in the source fails NVRTC: "floating constant is out of range")
    for m, op, vname in [(m, op, vn) for m in (1, 64, 4096, 1 << 22) for vn in ("1.0", "subnormal_1e-40")
                         for op in ("red_default", "red_noftz")]:
        if True:
            try:
                exe, cuda = build(throughput_src(op, grid, reps, m))
            except BaseException as e:  # noqa: BLE001
                emit({"feature": FEATURE, "bench": "red_throughput", "variant": op, "addresses": m,
                      "build_error": f"{type(e).__name__}: {str(e)[-1200:]}"})
                continue
            dacc = torch.zeros(m, dtype=torch.float32, device="cuda")
            sink = torch.zeros(grid * BLOCK, dtype=torch.float32, device="cuda")
            dval = torch.tensor([1.0 if vname == "1.0" else 1e-40], dtype=torch.float32, device="cuda")
            t = time_launches(exe, dacc, sink, dval, warmup=3, iters=10, repeats=5)
            n = grid * BLOCK * reps
            emit({"feature": FEATURE, "bench": "red_throughput", "variant": op, "addresses": m, "value": vname, "reds": n, **t,
                  "Greds_per_s": round(n / (t["us_median"] * 1e3), 2)})


if __name__ == "__main__":
    main()
