"""ISA item 1: mixed-precision packed FMA / down-convert add (PTX 9.4, sm_107) vs SM100 sequence.

Job per bf16x2 word w (2 lanes), per-lane f32 constants g, b, r:  w' = bf16_rz(fma(w, g, b) + r)
  R_mixed      : fma.rn.f32x2.bf16x2.f32x2.f32x2 (bf16x2 operand up-converted inside the FMA)
                 + add.rz.bf16x2.f32x2.f32x2 (result rounded to bf16x2 inside the add)
  S_unpack_f2  : SM100: shl/and unpack -> fma.rn.f32x2 -> add.rz.f32x2 -> cvt.rz.bf16x2.f32
  S_unpack_f1  : SM100 with scalar FFMA/FADD (no 64-bit register pairs)
R and S are bit-identical by construction; every run checks R == S hashes and a numpy reference.
Chain: w' feeds back as w, so the latency rows are latency per word-update (2 dependent instructions for R).
"""
import struct

import numpy as np

from isa_alu_util import emit, standard

FEATURE = "isa_mixed_packed"
G = (0.5, 0.75); B = (0.25, -0.125); R = (0.375, 0.5)
f2u = lambda x: struct.unpack("<I", struct.pack("<f", x))[0]  # noqa: E731
PRM = [f2u(G[0]), f2u(G[1]), f2u(B[0]), f2u(B[1]), f2u(R[0]), f2u(R[1]), 0, f2u(1.5)]

VARIANTS = {
    "R_mixed": dict(body='asm volatile("{.reg .b64 y; fma.rn.f32x2.bf16x2.f32x2.f32x2 y, %1, %2, %3; '
                         'add.rz.bf16x2.f32x2.f32x2 %0, y, %4;}" : "=r"(s[j]) : "r"(s[j]), "l"(g2), "l"(b2), "l"(r2));'),
    "S_unpack_f2": dict(body='asm volatile("{.reg .b32 lo, hi; .reg .b64 x; shl.b32 lo, %1, 16; and.b32 hi, %1, 0xffff0000; '
                             'mov.b64 x, {lo, hi}; fma.rn.f32x2 x, x, %2, %3; add.rz.f32x2 x, x, %4; mov.b64 {lo, hi}, x; '
                             'cvt.rz.bf16x2.f32 %0, hi, lo;}" : "=r"(s[j]) : "r"(s[j]), "l"(g2), "l"(b2), "l"(r2));'),
    "S_unpack_f1": dict(body='asm volatile("{.reg .b32 lo, hi; shl.b32 lo, %1, 16; and.b32 hi, %1, 0xffff0000; '
                             'fma.rn.f32 lo, lo, %2, %4; fma.rn.f32 hi, hi, %3, %5; add.rz.f32 lo, lo, %6; add.rz.f32 hi, hi, %7; '
                             'cvt.rz.bf16x2.f32 %0, hi, lo;}" : "=r"(s[j]) : "r"(s[j]), "f"(fc0), "f"(fc1), "f"(fc2), "f"(fc3), "f"(fc4), "f"(fc5));'),
}


def ref(w):
    w = np.asarray(w, dtype=np.uint32)
    out = np.zeros_like(w)
    for lane, sh in ((0, 0), (1, 16)):
        x = ((w >> sh) & 0xFFFF).astype(np.uint32) << 16
        xf = x.view(np.float32).astype(np.float64)
        t = (xf * G[lane] + B[lane]).astype(np.float32).astype(np.float64)  # exact in f64, single rn to f32
        sm = t + R[lane]
        f = sm.astype(np.float32)
        over = np.abs(f.astype(np.float64)) > np.abs(sm)
        bits = f.view(np.uint32) - over.astype(np.uint32)  # rz to f32
        out |= ((bits >> 16) & 0xFFFF) << sh
    return out


def main():
    recs, summ, sass = standard(FEATURE, VARIANTS, pair_ops=("R_mixed",), prm=PRM, in_and=0x3FFF3FFF, in_or=0x3F003F00,
                                sm100_names=("S_unpack_f2", "S_unpack_f1"))
    by = {r["label"]: r for r in recs if "label" in r}
    for n in VARIANTS:
        c = by[f"chk:{n}"]
        emit({"feature": FEATURE, "check": n, "ref_mismatch": int((np.array(c["out"], dtype=np.uint32) != ref(c["in"])).sum())})
    # R == S over the full loop (same input, same iterations)
    eq = [by[l]["out_hash"] == by[l.replace("R_mixed", "S_unpack_f2")]["out_hash"] for l in by if l.startswith("tp:R_mixed")]
    emit({"feature": FEATURE, "R_eq_S_hash_all_configs": all(eq), "n_configs": len(eq)})


if __name__ == "__main__":
    main()
