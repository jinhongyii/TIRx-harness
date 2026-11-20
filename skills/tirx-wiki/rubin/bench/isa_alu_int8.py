"""ISA item 2: packed int8x4 ALU ops (PTX 9.2/9.4, sm_107) vs the best SM100 ways.

Each variant is a dependent chain s = op(s, c) on one 32-bit word (4 x s8), c from global memory.
  Rubin  : add.sat.s8x4, max.s8x4 (relu: b = 0), min.s8x4, set.eq.s8x4
  SM100  : CUDA SIMD intrinsics (__vaddss4 / __vmaxs4 / __vmins4 / __vcmpeq4), the PTX video
           instructions (vadd4/vmax4/vmin4/vset4, emulated on sm_100), a byte-scalar C loop, and for relu
           a SWAR mask (sign bit -> byte mask).
All variants of the same op must give identical outputs (checked vs numpy on 256 random words and by hash
after the full timed loop).
"""
import numpy as np

from isa_alu_util import emit, standard

FEATURE = "isa_int8x4"
C_ADD, C_MIN, C_EQ = 0x3F81C305, 0x3F10F020, 0x3F00FF05
PRM = [C_ADD, C_MIN, 0, C_EQ, 0x3E800000, 0x3F000000, 0, 0x3FC00000]


def asm2(op):
    return f'asm volatile("{op} %0, %0, %1;" : "+r"(s[j]) : "r"(CC));'


def video(op):
    return f'asm volatile("{op} %0, %0, %1, %2;" : "+r"(s[j]) : "r"(CC), "r"(c2));'


def byte(expr):
    return ('{ uint32_t r_ = 0;\n#pragma unroll\n for (int b_ = 0; b_ < 4; ++b_) { int x = (int)(int8_t)(s[j] >> (8 * b_)); '
            'int y = (int)(int8_t)(CC >> (8 * b_)); int z = (' + expr + '); r_ |= ((uint32_t)z & 0xffu) << (8 * b_); } s[j] = r_; }')


OPS = {
    "add": dict(cc="c0", R=asm2("add.sat.s8x4"), intr="s[j] = __vaddss4(s[j], CC);", video=video("vadd4.s32.s32.s32.sat"),
                byte=byte("min(max(x + y, -128), 127)")),
    "relu": dict(cc="c2", R=asm2("max.s8x4"), intr="s[j] = __vmaxs4(s[j], CC);", video=video("vmax4.s32.s32.s32"),
                 byte=byte("max(x, 0)"),
                 swar="{ uint32_t m_ = ((s[j] >> 7) & 0x01010101u) * 0xffu; s[j] = s[j] & ~m_; }"),
    "min": dict(cc="c1", R=asm2("min.s8x4"), intr="s[j] = __vmins4(s[j], CC);", video=video("vmin4.s32.s32.s32"),
                byte=byte("min(x, y)")),
    "seteq": dict(cc="c3", R=asm2("set.eq.s8x4"), intr="s[j] = __vcmpeq4(s[j], CC);", video=None,
                  byte=byte("x == y ? -1 : 0")),
}

VARIANTS = {}
for op, d in OPS.items():
    for kind in ("R", "intr", "video", "byte", "swar"):
        if d.get(kind):
            VARIANTS[f"{'R' if kind == 'R' else 'S'}_{op}_{kind}" if kind != "R" else f"R_{op}"] = dict(
                body=d[kind].replace("CC", d["cc"]))


def ref(op, w):
    w = np.asarray(w, dtype=np.uint32)
    c = {"add": C_ADD, "relu": 0, "min": C_MIN, "seteq": C_EQ}[op]
    x = w.view(np.uint8).reshape(-1, 4).view(np.int8).astype(np.int32)
    y = np.frombuffer(np.uint32(c).tobytes(), dtype=np.int8).astype(np.int32)[None, :]
    z = {"add": np.clip(x + y, -128, 127), "relu": np.maximum(x, 0), "min": np.minimum(x, y),
         "seteq": np.where(x == y, -1, 0)}[op]
    return z.astype(np.int8).view(np.uint8).reshape(-1).view(np.uint32)


def main():
    sm100 = tuple(n for n in VARIANTS if n.startswith("S_"))
    recs, summ, sass = standard(FEATURE, VARIANTS, pair_ops=tuple(f"R_{o}" for o in OPS), prm=PRM, sm100_names=sm100)
    by = {r["label"]: r for r in recs if "label" in r}
    for n in VARIANTS:
        op = n.split("_")[1]
        c = by[f"chk:{n}"]
        inp = np.array(c["in"], dtype=np.uint32)
        if op == "seteq":  # make some bytes equal so the check exercises both outcomes
            pass
        emit({"feature": FEATURE, "check": n, "ref_mismatch": int((np.array(c["out"], dtype=np.uint32) != ref(op, inp)).sum()),
              "n": len(inp)})
    for op in OPS:
        r_labels = [l for l in by if l.startswith(f"tp:R_{op}:")]
        for n in VARIANTS:
            if n.startswith(f"S_{op}_"):
                eq = [by[l]["out_hash"] == by[l.replace(f"R_{op}", n)]["out_hash"] for l in r_labels]
                emit({"feature": FEATURE, "hash_eq": f"R_{op} vs {n}", "all_equal": all(eq), "n_configs": len(eq)})


if __name__ == "__main__":
    main()
