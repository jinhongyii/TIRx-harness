"""ISA item 3: cvt.rn.satfinite.scaled::n1::ue8m0.{e4m3x2,e2m1x2}.f32 (PTX 9.4, sm_107) vs SM100
2x mul.rn.f32 by the inverse scale + cvt.rn.satfinite.{e4m3x2,e2m1x2}.f32.

Per op: x = f32 with bits (0x3F80 << 16) | (low 16 bits of the chain word), y = same with the high 16 bits
(x, y in [1, 2), both change every op so no multiply is loop-invariant);
  R: cvt.rn.satfinite.scaled::n1::ue8m0.<fmt>.f32 q, x, y, sf   (sf = UE8M0 130 = 2^3, register loaded from memory;
     the .b8 operand is made with cvt.u8.u32 inside the asm block)
  S: mul.rn.f32 x', x, 2^-3 ; mul.rn.f32 y', y, 2^-3 ; cvt.rn.satfinite.<fmt>.f32 q, x', y'
then the code q is zero-extended into the chain word (the "link", PRMT/LOP3). Both variants pay the same link,
so the delta R - S is the instruction difference.
Multiplying by a power of two is exact, so R and S must be bit-identical (checked by hash and on 256 words).
"""
import numpy as np

from isa_alu_util import emit, standard

FEATURE = "isa_cvt_scaled"
SF = 130  # 2^3
PRM = [0x3F000000, 0x3F400000, 0x3E800000, 0x3E000000, SF, 0x3FB00000, 0x3F80, 0x3FC00000]
# c3 = 2^-3 (f32 inverse scale), c4 = UE8M0 code, fc5 = 1.375, hs = 0x3F80

LINK_IN = ".reg .b16 lo, hi; .reg .b32 x, y; mov.b32 {lo, hi}, %1; mov.b32 x, {lo, %2}; mov.b32 y, {hi, %2};"


def body(kind, fmt):
    if fmt == "e4m3x2":
        q, ext = ".reg .b16 q;", "cvt.u32.u16 %0, q;"
    else:
        q, ext = ".reg .b8 q;", "cvt.u32.u8 %0, q;"
    if kind == "R":
        core = f".reg .b8 sf; cvt.u8.u32 sf, %3; cvt.rn.satfinite.scaled::n1::ue8m0.{fmt}.f32 q, x, y, sf;"
    else:
        core = (f".reg .f32 xs, ys; mul.rn.f32 xs, x, %5; mul.rn.f32 ys, y, %5; "
                f"cvt.rn.satfinite.{fmt}.f32 q, xs, ys;")
    return (f'asm volatile("{{{LINK_IN} {q} {core} {ext}}}" : "=r"(s[j]) : "r"(s[j]), "h"(hs), "r"(c4), "f"(fc5), "f"(fc3));')


VARIANTS = {}
for fmt in ("e4m3x2", "e2m1x2"):
    VARIANTS[f"R_{fmt}"] = dict(body=body("R", fmt))
    VARIANTS[f"S_{fmt}"] = dict(body=body("S", fmt))


def dec_e4m3(b):
    s = -1.0 if b & 0x80 else 1.0
    e, m = (b >> 3) & 0xF, b & 7
    return s * (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))


def main():
    recs, summ, sass = standard(FEATURE, VARIANTS, pair_ops=("R_e4m3x2",), prm=PRM,
                                sm100_names=("S_e4m3x2", "S_e2m1x2"))
    by = {r["label"]: r for r in recs if "label" in r}
    for fmt in ("e4m3x2", "e2m1x2"):
        a, b = by[f"chk:R_{fmt}"], by[f"chk:S_{fmt}"]
        ra, rb = np.array(a["out"], dtype=np.uint32), np.array(b["out"], dtype=np.uint32)
        rec = {"feature": FEATURE, "check": fmt, "R_vs_S_mismatch": int((ra != rb).sum())}
        if fmt == "e4m3x2":  # decode: high byte = x/8, low byte = y/8 (x, y in [1,2)); e4m3 rel. step 1/16
            inp = np.array(a["in"], dtype=np.uint32)
            x = ((inp & 0xFFFF) | 0x3F800000).view(np.float32).astype(np.float64)
            y = ((inp >> 16) | 0x3F800000).view(np.float32).astype(np.float64)
            hi = np.array([dec_e4m3(int(v) >> 8 & 0xFF) for v in ra])
            lo = np.array([dec_e4m3(int(v) & 0xFF) for v in ra])
            rec["max_rel_err_x"] = float(np.max(np.abs(hi - x / 8) / (x / 8)))
            rec["max_rel_err_y"] = float(np.max(np.abs(lo - y / 8) / (y / 8)))
        emit(rec)
        eq = [by[l]["out_hash"] == by[l.replace(f"R_{fmt}", f"S_{fmt}")]["out_hash"] for l in by if l.startswith(f"tp:R_{fmt}:")]
        emit({"feature": FEATURE, "hash_eq": fmt, "all_equal": all(eq), "n_configs": len(eq)})


if __name__ == "__main__":
    main()
