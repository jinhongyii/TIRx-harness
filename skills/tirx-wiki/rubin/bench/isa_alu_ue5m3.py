"""ISA item 5: ue5m3x2 conversions (PTX 9.4, sm_107f) vs the closest SM100 integer/F2FP emulation.

ue5m3 = unsigned, 5-bit exponent, 3-bit mantissa, no inf, NaN = 0xff. With exponent bias 15 (checked below
against the hardware) it is the f16 bit pattern without the sign bit and with 7 mantissa bits dropped, so:
  down (f32 -> ue5m3x2, rz):  R  cvt.rz.satfinite.ue5m3x2.f32 q, x, y            (also .rn, .rp: R only)
                              S  cvt.rz.f16x2.f32 h, x, y ; codes = (h >> 7) & 0xff | (h >> 15) & 0xff00
                                 (equal for positive x, y below 65504; ue5m3 also has exponent 31 = up to 122880)
  up   (ue5m3x2 -> f16x2):    R  cvt.rn.f16x2.ue5m3x2 d, a
                              S  d = (a & 0xff) << 7 | (a & 0xff00) << 15          (exact except exponent 31)
  up   (ue5m3x2 -> bf16x2):   R  cvt.rn.bf16x2.ue5m3x2 d, a
                              S  d = ((a & 0xff) << 4 | (a & 0xff00) << 12) + 0x38003800   (normal codes only)
Chains: down: x, y = f32 with exponent 2^-15..2^0 built from the two halves of the chain word (8 shared int
        instr), result zero-extended into the chain word; up: a = low 16 bits of (chain word ^ c0), d becomes the
        chain word (the xor with a register is needed: without it ptxas folded the integer S chain to a constant).
`.pzo` is not defined for ue5m3x2 in PTX 9.5 (only .rn/.rz/.rp), so it is not measured.
"""
import numpy as np

from isa_alu_util import emit, standard

FEATURE = "isa_ue5m3"
PRM = [0x3F000000, 0x3F400000, 0x3E800000, 0xBE000000, 0, 0, 0x3F80, 0x3FC00000]  # c0 = xor key of the up chains
# x = f32 {hi16: 0x3800 | (hi & 0x7ff), lo16: lo}, y = same with the halves swapped: exponents 2^-15 .. 2^0,
# so the down-conversion sees normals, subnormals and zero codes of ue5m3
LINK = (".reg .b32 x, y, t; and.b32 t, %1, 0x07ff0000; or.b32 t, t, 0x38000000; and.b32 x, %1, 0xffff; or.b32 x, x, t; "
        "prmt.b32 y, %1, 0, 0x1032; and.b32 t, y, 0x07ff0000; or.b32 t, t, 0x38000000; and.b32 y, y, 0xffff; or.b32 y, y, t;")


def down(core):
    return f'asm volatile("{{{LINK} .reg .b16 q; {core} cvt.u32.u16 %0, q;}}" : "=r"(s[j]) : "r"(s[j]));'


VARIANTS = {
    "R_down_rz": dict(body=down("cvt.rz.satfinite.ue5m3x2.f32 q, x, y;")),
    "R_down_rn": dict(body=down("cvt.rn.satfinite.ue5m3x2.f32 q, x, y;")),
    "R_down_rp": dict(body=down("cvt.rp.satfinite.ue5m3x2.f32 q, x, y;")),
    "S_down_rz": dict(body='asm volatile("{' + LINK + ' .reg .b32 h, t1, t2; cvt.rz.f16x2.f32 h, x, y; shr.b32 t1, h, 7; '
                           'and.b32 t1, t1, 0xff; shr.b32 t2, h, 15; and.b32 t2, t2, 0xff00; or.b32 %0, t1, t2;}" '
                           ': "=r"(s[j]) : "r"(s[j]), "h"(hs));'),
    "R_up_f16": dict(body='asm volatile("{.reg .b16 lo, hi; .reg .b32 a; xor.b32 a, %1, %2; mov.b32 {lo, hi}, a; cvt.rn.f16x2.ue5m3x2 %0, lo;}" : "=r"(s[j]) : "r"(s[j]), "r"(c0));'),
    "S_up_f16": dict(body='asm volatile("{.reg .b32 a, t1, t2; xor.b32 a, %1, %2; and.b32 t1, a, 0xff; shl.b32 t1, t1, 7; and.b32 t2, a, 0xff00; '
                          'shl.b32 t2, t2, 15; or.b32 %0, t1, t2;}" : "=r"(s[j]) : "r"(s[j]), "r"(c0));'),
    "R_up_bf16": dict(body='asm volatile("{.reg .b16 lo, hi; .reg .b32 a; xor.b32 a, %1, %2; mov.b32 {lo, hi}, a; cvt.rn.bf16x2.ue5m3x2 %0, lo;}" : "=r"(s[j]) : "r"(s[j]), "r"(c0));'),
    "S_up_bf16": dict(body='asm volatile("{.reg .b32 a, t1, t2; xor.b32 a, %1, %2; and.b32 t1, a, 0xff; shl.b32 t1, t1, 4; and.b32 t2, a, 0xff00; '
                           'shl.b32 t2, t2, 12; or.b32 t1, t1, t2; add.u32 %0, t1, 0x38003800;}" : "=r"(s[j]) : "r"(s[j]), "r"(c0));'),
}


def main():
    recs, summ, sass = standard(FEATURE, VARIANTS, pair_ops=("R_down_rz", "R_up_f16"), prm=PRM,
                                sm100_names=tuple(n for n in VARIANTS if n.startswith("S_")))
    by = {r["label"]: r for r in recs if "label" in r}
    for r_, s_, mask in (("R_down_rz", "S_down_rz", None), ("R_up_f16", "S_up_f16", "e31"), ("R_up_bf16", "S_up_bf16", "normal")):
        a, b = by[f"chk:{r_}"], by[f"chk:{s_}"]
        inp = np.array(a["in"], dtype=np.uint32)
        if r_.startswith("R_up"):
            inp = inp ^ np.uint32(PRM[0])
        ra, rb = np.array(a["out"], dtype=np.uint32), np.array(b["out"], dtype=np.uint32)
        sel = np.ones(len(inp), bool)
        b0, b1 = inp & 0xFF, (inp >> 8) & 0xFF
        if mask == "e31":
            sel = (b0 < 0xF8) & (b1 < 0xF8)
        elif mask == "normal":
            sel = (b0 >= 8) & (b0 < 0xF8) & (b1 >= 8) & (b1 < 0xF8)
        emit({"feature": FEATURE, "check": f"{r_} vs {s_}", "valid_inputs": int(sel.sum()),
              "mismatch_on_valid": int((ra[sel] != rb[sel]).sum()),
              "mismatch_outside": int((ra[~sel] != rb[~sel]).sum()),
              "examples": [[hex(int(i)), hex(int(x)), hex(int(y))] for i, x, y in zip(inp[:3], ra[:3], rb[:3])]})
    # bias check: code 0x78 (e=15, m=0) -> 1.0 if bias 15. Find it via the up_f16 dump if present
    eq = [by[l]["out_hash"] == by[l.replace("R_down_rz", "S_down_rz")]["out_hash"] for l in by if l.startswith("tp:R_down_rz:")]
    emit({"feature": FEATURE, "hash_eq": "R_down_rz vs S_down_rz", "all_equal": all(eq), "n_configs": len(eq)})


if __name__ == "__main__":
    main()
