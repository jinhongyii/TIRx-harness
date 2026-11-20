"""ISA item 4: sin.approx.2pi.ftz.f32 / cos.approx.2pi.ftz.f32 (sm_107) vs SM100 mul.rn.f32 by 2*pi + sin/cos.approx.ftz.f32.

Chain: x <- sin(2 pi x) (resp. cos), x is the 32-bit chain word interpreted as f32 (|x| < 1 initially).
The SM100 form computes the same function as sin.approx(x * 2pi); on SASS sin.approx itself multiplies by 1/(2pi)
before MUFU.SIN (MUFU works in revolutions), which is why the 2pi form can skip both multiplies.
Not bit-identical (extra roundings), so the check is max abs error vs numpy sin(2 pi x) over 256 inputs.
"""
import math

import numpy as np

from isa_alu_util import emit, standard

FEATURE = "isa_trig_2pi"
TWO_PI = 0x40C90FDB  # f32 2*pi
PRM = [0x3F000000, 0x3F400000, 0x3E800000, 0xBE000000, 0, TWO_PI, 0, 0x3FC00000]

VARIANTS = {}
for fn in ("sin", "cos"):
    VARIANTS[f"R_{fn}2pi"] = dict(body=f'asm volatile("{fn}.approx.2pi.ftz.f32 %0, %0;" : "+r"(s[j]));')
    VARIANTS[f"S_mul_{fn}"] = dict(body=f'asm volatile("{{.reg .f32 a; mul.rn.f32 a, %0, %1; {fn}.approx.ftz.f32 %0, a;}}" : "+r"(s[j]) : "f"(fc5));')


def main():
    recs, summ, sass = standard(FEATURE, VARIANTS, pair_ops=("R_sin2pi",), prm=PRM, in_and=0xBE7FFFFF, in_or=0x3E000000,
                                sm100_names=("S_mul_sin", "S_mul_cos"))
    by = {r["label"]: r for r in recs if "label" in r}
    for n in VARIANTS:
        c = by[f"chk:{n}"]
        x = np.array(c["in"], dtype=np.uint32).view(np.float32).astype(np.float64)
        y = np.array(c["out"], dtype=np.uint32).view(np.float32).astype(np.float64)
        ref = np.sin(2 * math.pi * x) if "sin" in n else np.cos(2 * math.pi * x)
        emit({"feature": FEATURE, "check": n, "x_range": [float(x.min()), float(x.max())],
              "max_abs_err": float(np.max(np.abs(y - ref)))})


if __name__ == "__main__":
    main()
