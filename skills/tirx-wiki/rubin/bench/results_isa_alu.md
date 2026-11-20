# Rubin (SM107) ALU instructions, measured one instruction at a time (agent "alu", VR200 GPU 0)

## Summary (clock64, raw-CUDA harness; latency in SM cycles, throughput in thread-ops per clock per SM)

| job | Rubin instruction | SM100 best | latency Rubin / SM100 (cyc) | throughput Rubin / SM100 (/clk/SM) | SASS per op Rubin / SM100 |
|---|---|---|---|---|---|
| bf16x2 fma + rz add to bf16x2 | `fma.rn.f32x2.bf16x2...` + `add.rz.bf16x2.f32x2...` | unpack + FFMA2 + FADD2.RZ + F2FP pack | 8.4 / 19.3 | 31.6 / 19.7 words | 2 / 5 |
| s8x4 saturating add | `add.sat.s8x4` (VIADD.S8x4) | `__vaddss4` / byte loop | 5.3 / 21.6-26.8 | 122 / 8.0 | 1 / 9-14 |
| s8x4 relu | `max.s8x4` (VIMNMX.S8x4) | SWAR sign mask | 5.3 / 18.3 | 122 / 21.3 | 1 / 4 |
| s8x4 min | `min.s8x4` | `__vmins4` | 5.3 / 22.4 | 122 / 15.6 | 1 / 5 |
| s8x4 compare-eq mask | `set.eq.s8x4` (VISET) | `__vcmpeq4` | 5.3 / 22.4 | 122 / 16.0 | 1 / 5 |
| scaled f32x2 -> e4m3x2 / e2m1x2 | `cvt...scaled::n1::ue8m0` | 2 FMUL + cvt | 14.4 / 20.8 (incl. 3-instr link) | 16 / 16 (link-bound) | F2FP / 2 FMUL + F2FP |
| sin / cos of revolutions | `sin/cos.approx.2pi.ftz.f32` | FMUL 2pi + sin.approx (FMUL.RZ + MUFU) | 18.1 / 26.1 | 16 / 16 (MUFU-bound) | 1 / 3 |
| f32x2 -> ue5m3x2 (rz) | `cvt.rz.satfinite.ue5m3x2.f32` | cvt.rz.f16x2 + shift/merge | 20.8 / 28.8 (incl. 8-instr link) | 9.1 / 6.4 | F2FP / F2FP + 2 SHF + LOP3 |
| ue5m3x2 -> f16x2 / bf16x2 | `cvt.rn.{f16x2,bf16x2}.ue5m3x2` | integer expand | 8.4 / 20.3 (incl. 1 LOP3) | 32 / 21.3 (f16), 16 (bf16) | 1 / 4-5 |

Pipes: FHFMA2/FHADD2 = FMA pipe; VIADD/VIMNMX/VISET .S8x4 = a full-rate integer pipe separate from LOP3 and
FMA; scaled cvt and ue5m3 cvt = F2FP pipe; sin/cos.2pi = MUFU (half the EX2 rate). Not measured: `.pzo` for
ue5m3 (not in PTX 9.5); throughput of the scaled cvt without a dependent link; pairing of the SM100 sequences.
IKET (ns) and clock64 (cycles) give the same per-op cost on every cross-checked row: their ratio is the SM
clock, 1.712-1.717 cycles/ns, for all latency rows (section "IKET cross-check").

## Method (shared by every table below)
Harness: `isa_alu_util.py`. Each benchmark script (`isa_alu_<item>.py`) generates one CUDA file in which every
timed op is an `asm volatile` PTX block, builds it with the container's nvcc 13.5
(`-gencode=arch=compute_107a,code=sm_107a -O3`), runs it, and reads the SASS of the **same executable** with
`cuobjdump -sass`. (Raw CUDA instead of TVMScript so that the ILP K and unroll U are template parameters and
nothing passes through the TIR simplifier, cf. S14/S19; the PTX strings are the ones `T.ptx[...]` emits. The
IKET cross-check in `isa_alu_iket.py` is TIRx.) Constants come from a `prm[]` array in global memory, so
nothing is constant-folded (and S18 cannot trigger). `asm volatile` only binds the front end: ptxas still
hoists loop-invariant work out of an asm block (seen for the scaled-cvt baseline), so every chain feeds all
inputs from the previous result and the SASS column is the proof of what was timed.

* **clock64 (primary)**: `clock64` is read once before and once after a long loop (never inside it).
  Latency: grid 1 x block 1, one dependent chain, 32 ops per loop trip (`#pragma unroll 1` on the trip loop),
  **N = 4096 ops**; value = (cycles - empty calibration) / N. Throughput: grid = #SMs (one CTA per SM, checked
  with `%smid`), W warps per CTA, K independent chains per thread, 64 ops per chain per trip, **2048 trips**,
  CTA-local `clock64` between two `__syncthreads`; rate = ops / (cycles - empty calibration) in **thread-ops
  per SM clock** (one warp instruction = 32). Sweep K in {1,2,4,8,16} x W in {1,4,8,16,32}; "ILP x warps to
  saturate" = smallest K*W reaching 95% of the best rate.
* **empty calibration**: the same kernel with an empty `asm volatile` body. ptxas deletes the empty loop, so
  this calibrates only the clock reads + barrier: 14 cycles (latency kernel), 2-115 cycles (throughput
  kernel, depends on W). Two back-to-back `clock64()` reads differ by **1 cycle**; SASS is `CS2UR`/`CS2R
  SR_CLOCKLO` (64-bit, uniform or vector register), `%clock` gives `CS2UR.32` (also 1 cycle); `%globaltimer`
  is `CS2UR/CS2R SR_GLOBALTIMERLO` and does not advance between two reads (`isa_alu_clockcheck.py`).
  The per-trip loop overhead (IADD + ISETP + BRA) is therefore *not* removed by the calibration; it is
  measured instead: an extra latency run with 8 ops per trip at the same N is 0.0-0.8 cycles/op slower than
  the 32-ops-per-trip run, so at 32 ops/trip the leak is about 0.1-0.3 cycles/op (reported as "raw" vs the
  pipeline value where it matters). The JSON also has a 3-length least-squares slope (N = 256/1024/4096,
  R^2 = 1.0000 everywhere) for reference; it agrees with the single-point value within 0.2 cycles.
* **Why long runs**: with only 64 trips the CTA-local window was wrong for one case (VIADD.S8x4 at K8 x W16
  read 226 ops/clk/SM, above the 128/clk issue limit; at 640 and 20000 trips it is 122, and the clock64 rate
  then matches CUDA-event time at 1703-1709 MHz, `isa_alu_clockcheck.py`). All numbers below use 2048 trips.
* **pairing**: the op and a partner op (each on its own chain) in the same loop body 1:1, K in {4,8} x
  W in {16,32}; rate = pairs/clk/SM. If the two use different pipes the pair rate stays near
  min(rate_op, rate_partner); if they share a pipe it drops to 1/(1/rate_op + 1/rate_partner).
  Caveat: half-rate instructions (64/clk/SM: LOP3, FFMA2, FHFMA2, PRMT, the ue5m3 unpack) seem to hold the
  dispatch port for 2 cycles, so a pair of two half-rate ops tops out near 32 pairs/clk/SM whatever their
  pipes are; the test only separates pipes cleanly when one side is full-rate or quarter-rate.
* **SASS**: opcodes per op in the latency kernel (count / 32; only opcodes that occur about once per op or
  more). `@sm_100a`: the SM100 variant compiled alone for sm_100a, to show the SM100 sequence is the same there.
* **correctness**: every variant is run on 256 random inputs for one op and compared with a reference
  (numpy, or the other variant where they are bit-identical by construction); where Rubin and SM100 variants
  are bit-identical, the output hashes after the full timed loop are also compared at every (K, W).
* **repeats**: 3 timed launches per configuration (spread = min-max over them), and every script was run
  twice; values below are run 1, with run 2 in the notes when it differs by more than 0.05.
* **IKET column**: see the IKET section at the end.
* **data**: all summary/check/IKET JSON lines of both runs are in `isa_alu_results.jsonl` (`file` = run).

Partner baselines measured in the same binary (both runs identical within 0.01):

| partner op | SASS | latency (cyc, N=4096) | saturated throughput (/clk/SM) | ILP x warps |
|---|---|---|---|---|
| `fma.rn.f32x2` | FFMA2 | 4.37 (pipeline 4) | 58.9 packed instr (= 118 FMA lanes) | K2 x W8 |
| `ex2.approx.ftz.f32` | MUFU.EX2 | 14.0 | 32.0 | K4 x W4 |
| `cvt.rn.satfinite.e4m3x2.f32` + zero-extend | F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C + LOP3 | 8.31 (incl. the LOP3) | 32.0 | K2 x W4 |
| `lop3.b32` | LOP3.LUT | 4.31 (pipeline 4) | 64.0 | K1 x W8 |

The ".31/.37" on 4-cycle ops is the leaked loop overhead (8 ops/trip instead of 32 adds 0.66-0.84 cycles/op).

## 1. Mixed-precision packed FMA + down-converting add (`isa_alu_mixed.py`)
**What / how.** Job per bf16x2 word w with per-lane f32 constants g, b, r: `w' = bf16_rz(fma(w, g, b) + r)`;
w' is fed back as w (chain). Rubin: `fma.rn.f32x2.bf16x2.f32x2.f32x2` (bf16x2 operand widened inside the FMA)
then `add.rz.bf16x2.f32x2.f32x2` (sum rounded to bf16x2 inside the add). SM100 best: unpack with `shl`/`and`,
`fma.rn.f32x2`, `add.rz.f32x2`, `cvt.rz.bf16x2.f32`; also a scalar-FFMA variant. All three are bit-identical
(0 mismatches vs numpy on 256 words; equal hashes after the full loop at all 75 (K, W, trips) points).

| instruction (Rubin) vs best SM100 sequence | SASS per word | latency (cyc per word) | saturated throughput (words/clk/SM) | ILP x warps to saturate | pipe | notes |
|---|---|---|---|---|---|---|
| Rubin `fma.rn.f32x2.bf16x2...` + `add.rz.bf16x2.f32x2...` | FHFMA2.F32 + FHADD2.BF16 (2) | **8.36** (2 dependent instr, ~4 each) | **31.55** | K4 x W4 | FMA (2 FMA-pipe instr per word) | 31.55 words/clk = 63 FMA-pipe instr/clk, the FFMA2 ceiling |
| SM100 unpack + `fma.rn.f32x2` + `add.rz.f32x2` + `cvt.rz.bf16x2.f32` | LOP3 + IMAD.U32/SHF + FFMA2 + FADD2.RZ + F2FP.BF16.PACK_AB.RZ (5) | 19.29 | 19.73 | K4 x W8 | FMA + ALU + F2FP | same SASS for sm_100a |
| SM100 unpack + 2x `fma.rn.f32` + 2x `add.rz.f32` + cvt | 2 FFMA + 2 FADD.RZ + LOP3 + SHF + F2FP (7) | 20.69 | 15.76 | K2 x W8 | FMA + ALU + F2FP | worse than the f32x2 form |
| **delta (Rubin - best SM100)** | -3 SASS | **-10.9 cyc** | **+11.8 words/clk (1.60x)** | | | |

Pairing (pairs/clk/SM; R alone 31.55):

| partner | partner alone | pair rate | if shared pipe | if separate pipes | reading |
|---|---|---|---|---|---|
| FFMA2 | 58.9 | 21.3 | 20.6 | 31.6 | shared: FHFMA2/FHADD2 issue to the FMA pipe |
| MUFU.EX2 | 32.0 | 29.0 | 15.9 | 31.6 | separate (8% loss) |
| F2FP e4m3 (+LOP3) | 32.0 | 23.3 | 15.9 | 31.6 | mostly separate; 26% loss (4 instr per pair, issue/dispatch) |
| LOP3 | 64.0 | 25.1 | 21.1 | 31.6 | mostly separate; 21% loss (3 instr per pair) |

**What this means for a kernel.** Per bf16x2 word the Rubin pair saves 3 SASS instructions (the unpack ALU
ops and the F2FP pack) and 11 cycles of dependent latency, and it stops using the ALU and F2FP pipes. It still
costs 2 FMA-pipe slots per word, the same as SM100, so an epilogue that is already FMA-pipe bound gains
nothing; one that is issue- or latency-bound (short chains, few warps) gains up to 1.6x on this part.

## 2. Packed int8x4: add.sat / max (relu) / min / set.eq (`isa_alu_int8.py`)
**What / how.** Each variant is a dependent chain `s = op(s, c)` on one 32-bit word (4 x s8), c loaded from
memory (relu: c = 0). Rubin: `add.sat.s8x4`, `max.s8x4`, `min.s8x4`, `set.eq.s8x4`. SM100 candidates: the CUDA
SIMD intrinsics (`__vaddss4`, `__vmaxs4`, `__vmins4`, `__vcmpeq4`; these are the best SM100 form), the PTX video
instructions (`vadd4`/`vmax4`/`vmin4`, emulated byte by byte on sm_100 and sm_107), a byte-scalar C loop, and for
relu a SWAR sign mask (`m = ((x >> 7) & 0x01010101) * 0xff; x &= ~m`). All variants agree with numpy on 256
random words and give the same hash after the full loop at all 75 points. SASS of the SM100 forms is the same
for sm_100a and sm_107a (the compiler does not turn the intrinsics into the new instructions).

| instruction (Rubin) vs best SM100 sequence | SASS per word | latency (cyc) | saturated throughput (words/clk/SM) | ILP x warps to saturate | pipe | notes |
|---|---|---|---|---|---|---|
| Rubin `add.sat.s8x4` | VIADD.S8x4.ISAT (1) | **5.32** | **122.2** | K4 x W8 | full-rate integer SIMD (not the LOP3 pipe) | 122 = 95% of the 128/clk issue limit |
| SM100 `__vaddss4` | 6 LOP3 + 2 PRMT + IADD (9) | 26.79 | 7.98 | K4 x W4 | ALU | |
| SM100 byte-scalar loop | 8 VIMNMX.S16 + 4 IADD + ~2 PRMT (14) | 21.61 | 7.70 | K1 x W8 | ALU | shorter chain, same rate |
| SM100 `vadd4.sat` (video PTX) | 27 PRMT + 9 MOV + 4 IADD + 4 I2I.SAT (44) | 76.8 | 1.96 | | ALU | emulated; never use |
| **delta add (Rubin - best SM100)** | **-8 SASS** | **-16.3 cyc** (vs byte loop) | **15.3x** | | | |
| Rubin `max.s8x4` (relu, b = 0) | VIMNMX.S8x4 (1) | **5.32** | **122.2** | K4 x W8 | int SIMD | |
| SM100 SWAR sign mask | 2 LOP3 + IMAD + SHF (4) | 18.28 | 21.33 | K2 x W8 | ALU | best SM100 relu |
| SM100 `__vmaxs4(x, 0)` | 4 LOP3 + IADD + PRMT (6) | 22.76 | 12.72 | K2 x W8 | ALU | |
| SM100 `vmax4` (video PTX) | 23 PRMT + 7 MOV + 4 VIMNMX (34) | 61.7 | 2.63 | | ALU | |
| **delta relu** | **-3 SASS** | **-13.0 cyc** | **5.7x** | | | |
| Rubin `min.s8x4` | VIMNMX.S8x4 (1) | **5.32** | **122.2** | K4 x W8 | int SIMD | |
| SM100 `__vmins4` | 3 LOP3 + IADD + PRMT (5) | 22.36 | 15.56 | K1 x W16 | ALU | |
| SM100 `vmin4` (video PTX) | 23 PRMT + 5 MOV + 4 VIMNMX (32) | 60.8 | 2.64 | | ALU | |
| **delta min** | **-4 SASS** | **-17.0 cyc** | **7.9x** | | | |
| Rubin `set.eq.s8x4` | VISET.BM.EQ.S8 (1) | **5.32** | **122.2** | K4 x W8 | int SIMD | 0xff/0x00 per byte |
| SM100 `__vcmpeq4` | 3 LOP3 + IADD + PRMT (5) | 22.35 | 15.99 | K1 x W16 | ALU | |
| SM100 byte-scalar loop | 4 LOP3 + 4 SEL + ISETP + 2 IADD (11) | 28.7 | 8.93 | | ALU | |
| **delta set.eq** | **-4 SASS** | **-17.0 cyc** | **7.6x** | | | |

Not valid (reported only so nobody reuses them): the byte-scalar C loops for relu and min (not `asm`) were
folded by the compiler because `max(max(x,0),0)` and `min(min(x,c),c)` are idempotent in a chain (no SASS
left in the loop, "380 words/clk").

The ".32" on the 5-cycle ops is leaked loop overhead (8 ops/trip: +0.56 cycles/op), so the pipeline latency is 5.

Pairing (pairs/clk/SM; each Rubin op alone 122.2):

| op + partner | partner alone | pair rate | if shared | if separate | reading |
|---|---|---|---|---|---|
| add / min + FFMA2 | 58.9 | 74.9 | 39.8 | 58.9 | separate pipes; FFMA2 runs *faster* than alone (see note) |
| relu / set.eq + FFMA2 | 58.9 | 55.8 | 39.8 | 58.9 | separate (5% loss) |
| any + MUFU.EX2 | 32.0 | 30.6 | 25.4 | 32.0 | separate |
| add / set.eq + F2FP | 32.0 | 32.0 | 25.4 | 32.0 | separate |
| relu / min + F2FP | 32.0 | 25.6 | 25.4 | 32.0 | looks shared, but the other two ops of the same SASS class are not; register-operand effect (below) |
| add + LOP3 | 64.0 | 75.7 | 42.0 | 64.0 | separate |
| set.eq + LOP3 | 64.0 | 57.1 | 42.0 | 64.0 | mostly separate |
| relu / min + LOP3 | 64.0 | 44.6 | 42.0 | 64.0 | looks shared |

Note on the pairing spread: VIADD.S8x4 and VIMNMX.S8x4 run at the full 128/clk issue rate alone, on a pipe that
is neither the FMA pipe nor the LOP3 (half-rate ALU) pipe: with add the pair runs at 75/clk, above what LOP3 or
FFMA2 reach alone (64 / 59), which is only possible if the two use different pipes. The pairs that drop to the
"shared" number differ only in which constant register the op reads (relu reads c2, min c1, set.eq c3; FFMA2
reads the c3:c2 pair, LOP3 reads c0, c1), so the drop is most likely a register-bank / operand-read conflict
of this harness, not pipe sharing. The FFMA2-alone rate of 58.9 (not 64) is probably the same limit
(3 x 64-bit operand reads).

**What this means for a kernel.** One SASS instruction per word instead of 4-9, at the full issue rate, on a
pipe that LOP3/IMAD/FFMA2 do not use: an int8 epilogue (requant, relu, clamp, compare-mask) that was ALU-bound
on SM100 at 8-21 words/clk/SM gets 122 words/clk/SM, and its dependent latency drops from 18-27 to 5 cycles.

## 3. Scaled down-conversion `cvt.rn.satfinite.scaled::n1::ue8m0.{e4m3x2,e2m1x2}.f32` (`isa_alu_scaled.py`)
**What / how.** Per op: two f32 inputs x, y built from the two 16-bit halves of the chain word
(`0x3F80 << 16 | half`, so both change every op and nothing is loop-invariant), converted with a UE8M0 scale
of 2^3 (code 130, from a register loaded from memory, so S18 does not apply); the code is zero-extended back
into the chain word. Rubin: `cvt.rn.satfinite.scaled::n1::ue8m0.<fmt>.f32 q, x, y, sf` (the `.b8` scale is made
with `cvt.u8.u32` inside the asm block; ptxas hoists it out of the loop). SM100: `mul.rn.f32` x2 by 2^-3 +
`cvt.rn.satfinite.<fmt>.f32`. Both variants pay the same link (2 PRMT + 1 LOP3), so the R - S delta is the
instruction difference. An earlier version fed only x from the chain; ptxas then hoisted the y multiply out
of the "asm volatile" block (1 FMUL instead of 2), which is why both inputs now come from the chain.
R and S are bit-identical (0 mismatches on 256 words, equal hashes at all 75 points for both formats).

| instruction (Rubin) vs best SM100 sequence | SASS per pair (incl. 3-instr link) | latency (cyc, chain incl. link) | saturated throughput (pairs/clk/SM) | ILP x warps to saturate | pipe | notes |
|---|---|---|---|---|---|---|
| Rubin scaled cvt e4m3x2 | F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C.SCALE_BY_C + 2 PRMT + LOP3 | **14.39** | 16.0 | K1 x W8 | F2FP | |
| SM100 2x FMUL + cvt e4m3x2 | 2 FMUL + F2FP...E4M3 + 2 PRMT + LOP3 | 20.76 | 16.0 | K4 x W4 | FMA (FMUL) + F2FP | same SASS for sm_100a |
| **delta e4m3x2** | **-2 FMUL** | **-6.4 cyc** | 0 (both limited by the link) | | | |
| Rubin scaled cvt e2m1x2 | F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C.SCALE_BY_C + link | **14.39** | 16.0 | K1 x W8 | F2FP | |
| SM100 2x FMUL + cvt e2m1x2 | 2 FMUL + F2FP...E2M1 + link | 20.76 | 16.0 | K4 x W4 | FMA + F2FP | |
| **delta e2m1x2** | **-2 FMUL** | **-6.4 cyc** | 0 | | | |

The F2FP with SCALE_BY_C has the same latency as the plain F2FP: the 6.4-cycle saving is the 2 FMULs, which
are independent of each other and so cost one FMUL latency (~4) plus scheduling. Throughput in this chain is
capped at 16/clk by the 3-instruction link for both variants (the plain F2FP alone runs at 32/clk, partner
table), so the throughput benefit cannot be seen here; per pair the Rubin form issues 2 fewer FMA-pipe
instructions. Pairing (R alone 16.0): + FFMA2 13.6 (separate-ish; shared would be 12.6), + MUFU 15.9 (separate),
+ F2FP 10.7 (shared: the scaled cvt is an F2FP-pipe instruction), + LOP3 12.8 (shared, through the link).

**What this means for a kernel.** A quantizer saves 2 FMA-pipe slots and ~6 cycles of latency per output pair;
the F2FP pipe (32 conversions/clk/SM) stays the throughput limit either way, as in the previous round.

## 4. `sin.approx.2pi.ftz.f32` / `cos.approx.2pi.ftz.f32` (`isa_alu_trig.py`)
**What / how.** Chain `x <- sin(2 pi x)` (resp. cos) on one f32. Rubin: `sin.approx.2pi.ftz.f32` (input in
revolutions). SM100 best for the same function: `mul.rn.f32 a, x, 2pi` + `sin.approx.ftz.f32` (there is no way
to give MUFU.SIN revolutions directly on SM100: `sin.approx` itself lowers to an FMUL.RZ by 1/(2 pi) before
MUFU.SIN). Accuracy on 256 inputs with |x| < 0.25 vs numpy sin/cos(2 pi x): Rubin max abs error 1.7e-7 (sin),
3.1e-7 (cos); SM100 2.2e-7, 2.7e-7. Both runs identical.

| instruction (Rubin) vs best SM100 sequence | SASS | latency (cyc) | saturated throughput (/clk/SM) | ILP x warps to saturate | pipe | notes |
|---|---|---|---|---|---|---|
| Rubin `sin.approx.2pi.ftz.f32` | MUFU.SIN (1) | **18.07** | 16.0 | K4 x W4 | MUFU | the MUFU itself; no FMUL |
| SM100 `mul.rn.f32` 2pi + `sin.approx.ftz.f32` | FMUL + FMUL.RZ + MUFU.SIN (3) | 26.13 | 16.0 | K2 x W8 | FMA (2 FMUL) + MUFU | same SASS for sm_100a |
| **delta sin** | **-2 FMUL** | **-8.1 cyc** | 0 | | | |
| Rubin `cos.approx.2pi.ftz.f32` | MUFU.COS (1) | **18.07** | 16.0 | K4 x W4 | MUFU | |
| SM100 `mul.rn.f32` 2pi + `cos.approx.ftz.f32` | FMUL + FMUL.RZ + MUFU.COS (3) | 26.14 | 16.0 | K2 x W8 | FMA + MUFU | |
| **delta cos** | **-2 FMUL** | **-8.1 cyc** | 0 | | | |

MUFU.SIN/COS run at 16/clk/SM, half the MUFU.EX2 rate (32). Pairing (sin alone 16.0): + MUFU.EX2 10.67 =
exactly the shared-pipe value (same MUFU unit, EX2 costs 1 slot, SIN 2); + FFMA2 15.7, + F2FP 16.0, + LOP3 16.0
(separate pipes).

**What this means for a kernel.** For rotary embeddings or any sin/cos of an angle kept in revolutions, the
2pi form removes 2 FMA-pipe instructions and 8 cycles of latency per sin or cos. The MUFU rate (16/clk/SM for
sin/cos, shared with ex2) is unchanged, so a MUFU-bound kernel gains nothing in throughput.

## 5. ue5m3x2 conversions (`isa_alu_ue5m3.py`)
**What / how.** ue5m3 (unsigned, 5-bit exponent, 3-bit mantissa, no inf, NaN = 0xff) has exponent bias 15:
the hardware up-conversion to f16 equals `code << 7` on every input whose exponent is not 31 (247/247 such
inputs, the 9 others differ), i.e. ue5m3 is the f16 bit pattern without sign and 7 mantissa bits. That gives
the closest SM100 paths:
* down f32 -> ue5m3x2 (rz): Rubin `cvt.{rz,rn,rp}.satfinite.ue5m3x2.f32 q, x, y`; SM100 `cvt.rz.f16x2.f32` +
  2 shifts + mask/merge (equal for positive inputs below 65504; ue5m3 additionally has exponent 31, up to
  122880). Chain: x, y with exponents 2^-15..2^0 (normals, subnormals, zero) built from the chain word by 8
  shared integer instructions (4 LOP3 + 2 PRMT in SASS), so the chain latency includes ~2 x 4 cycles of link.
  R_rz and S_rz are bit-identical on 256 words and in all 75 loop hashes.
* up ue5m3x2 -> f16x2 / bf16x2: Rubin `cvt.rn.f16x2.ue5m3x2` / `cvt.rn.bf16x2.ue5m3x2`; SM100 integer
  expansion (f16: exact except exponent 31; bf16: `+0x38003800` rebias, valid for normal codes only, 224/224
  equal there). Chain: a = low half of (chain word xor c0); the xor (1 LOP3, shared) stops ptxas from folding
  the integer SM100 chain into a constant, which it did in the first version.
* `.pzo` is not defined for ue5m3x2 in PTX 9.5 (only .rn/.rz/.rp), so it is not measured.

| instruction (Rubin) vs best SM100 sequence | SASS (incl. link) | latency (cyc, chain incl. link) | saturated throughput (/clk/SM) | ILP x warps to saturate | pipe | notes |
|---|---|---|---|---|---|---|
| Rubin `cvt.rz.satfinite.ue5m3x2.f32` | F2FP.SATFINITE.UE5M3.F32.PACK_AB_MERGE_C.RZ + 4 LOP3 + 2 PRMT | **20.75** | 9.11 | K2 x W4 | F2FP | .rn and .rp: identical numbers (SASS without .RZ / with .RP) |
| SM100 `cvt.rz.f16x2.f32` + shifts/merge | F2FP.F16.F32.PACK_AB.RZ + 2 SHF + 5 LOP3 + 2 PRMT | 28.78 | 6.38 | K2 x W4 | F2FP + ALU | same SASS sm_100a |
| **delta down** | **-3 int instr** | **-8.0 cyc** | +2.7/clk (1.43x; link-limited) | | | |
| Rubin `cvt.rn.f16x2.ue5m3x2` | F2FP.F16.UE5M3.UNPACK_B + LOP3 (xor link) | **8.35** (unpack ~4 + LOP3 4) | 32.0 | K2 x W4 | F2FP (half rate, 64/clk alone is the bound with the link) | |
| SM100 int expand (f16) | 3 LOP3 + IMAD + IMAD.SHL (5, incl. xor) | 20.32 | 21.3 | K2 x W8 | ALU | |
| **delta up f16** | **-3 instr** | **-12.0 cyc** | **1.5x** | | | |
| Rubin `cvt.rn.bf16x2.ue5m3x2` | F2FP.BF16.UE5M3.UNPACK_B + LOP3 | **8.35** | 32.0 | K2 x W4 | F2FP | |
| SM100 int expand (bf16, normals only) | 3 LOP3 + IMAD + LEA (5) | 20.35 | 16.0 | K4 x W4 | ALU | an exact SM100 bf16 path needs subnormal handling: longer |
| **delta up bf16** | **-3 instr** | **-12.0 cyc** | **2.0x** | | | |

Pairing: down-rz (alone 9.1) + F2FP e4m3 6.9 (= shared value 7.1: same F2FP pipe), + MUFU 8.8, + FFMA2 8.4 (separate);
up-f16 (alone 32.05) + F2FP e4m3 16.0 (= shared 16.0: F2FP pipe), + MUFU 31.8 (separate), + FFMA2 28.6 (separate),
+ LOP3 21.5 (= shared value, but see the half-rate dispatch caveat in the method).

**What this means for a kernel.** ue5m3 is new storage (unsigned, 5-bit exponent: normal range 2^-14 to
2^16 x 1.875, against 2^-6 to 448 for e4m3); on SM100 it is emulated through f16 at +3 integer instructions and +8 to +12 cycles
per pair, and the bf16 up-conversion is only cheap for normal codes. On Rubin each direction is one F2FP-pipe
instruction, so the conversion competes with the other F2FP work (e4m3/e2m1 quantization) rather than with
ALU work.

## IKET cross-check (`isa_alu_iket.py`, TIRx)
**How.** The IKET tracer cannot wrap the raw-CUDA kernels above (it needs a TIRx module compiled with
`IketProfiler.compile`), so `isa_alu_iket.py` rebuilds a subset of the rows as TIRx kernels: each op is a
forceinline device function with the same `asm volatile` PTX, called through `T.cuda.func_call` 64 times per
loop trip, and the timed region is bracketed by **both** `clock64` and an IKET range:
`cta_sync; t0 = clock64; tok = iket.range_start(name); loop; iket.range_end(tok); cta_sync; t1 = clock64`.
lat = grid 1 x 1 warp, one chain, 256 trips x 64 = 16384 dependent ops; tp = one CTA per SM, 16 warps, K = 8
chains, 512 trips x 64 ops per chain (only this one (K, W) point). Run under `run-iket` (cutlass-dsl 4.8.1,
`bench_run_iket.sh`), `postprocess="json"`; the trace has `launches[].ranges[]` with `startTs`/`endTs` and
`rangeNameIdx` into `stringTable`. Timestamps are **ns** (globaltimer epoch) in steps of **32 ns** (~55 SM
cycles). Each kernel is launched 4 times; the first (warm-up, ~50% longer: first-touch of code) is dropped.
History: with cutlass-dsl 4.7.0 the tracker failed with `RuntimeError: LoadExtraInCtx FAILED =>
getPreloadingModuleData failed for sm107 (err=2)`; with 4.8.1 it works. One attempt with all 22 kernels
(9 of them on all 200 SMs x 16 warps) in one process aborted with status -6 and no message; splitting into
batches of 2-9 kernels (at most 3 grid-wide ones) works.

**Calibration.** Empty region (the empty-body loop is deleted by ptxas, so this is the bare bracket):
clock64 95 cycles (27 cycles in the same kernel compiled without IKET: the range_start/range_end code adds
~70 cycles inside the clock64 window), IKET 32 ns = one timestamp step (grid-wide span over 200 CTAs: 480 ns,
from CTA start skew). Both overheads are < 0.1% of every timed region below, so neither is subtracted.

**Result.** clock64 and IKET agree: cycles / ns = 1.712-1.717 GHz for every latency row, the SM clock
(nvidia-smi 1716 MHz). For throughput rows the ratio is 1.72-1.75 because the two use different statistics
(clock64: median CTA window including the closing barrier; IKET: median per-warp range), so they agree within
2%. Throughput columns are ops/clk/SM (clock64) and ops/ns/SM (IKET).

| mode | variant | clock64 cyc (median, capture pass) | clock64 cyc/op | IKET ns (median) | IKET ns/op | cyc/ns |
|---|---|---|---|---|---|---|
| lat | R_add_s8x4 | 95891 | 5.853 | 55872 | 3.4102 | 1.7163 |
| lat | R_max_s8x4 | 95805 | 5.847 | 55936 | 3.4141 | 1.7128 |
| lat | R_mixed | 192117 | 11.726 | 112000 | 6.8359 | 1.7153 |
| lat | R_sin2pi | 295191 | 18.017 | 172416 | 10.5234 | 1.7121 |
| lat | S_mul_sin | 426358 | 26.023 | 249056 | 15.2012 | 1.7119 |
| lat | S_unpack_f2 | 493377 | 30.113 | 287968 | 17.5762 | 1.7133 |
| lat | S_vaddss4 | 399712 | 24.396 | 233376 | 14.2441 | 1.7127 |
| lat | S_vmaxs4 | 365660 | 22.318 | 213312 | 13.0195 | 1.7142 |
| lat | ffma2 | 91927 | 5.611 | 53600 | 3.2715 | 1.7151 |
| lat | lop3 | 91948 | 5.612 | 53568 | 3.2695 | 1.7165 |
| tp | R_add_s8x4 | 206207 | 81.361 | 120192 | 139.5868 | 1.7156 |
| tp | R_max_s8x4 | 206427 | 81.274 | 120256 | 139.5125 | 1.7166 |
| tp | R_mixed | 621663 | 26.988 | 354560 | 47.3184 | 1.7533 |
| tp | R_sin2pi | 1048977 | 15.994 | 608480 | 27.5723 | 1.7239 |
| tp | S_mul_sin | 1207387 | 13.895 | 698656 | 24.0136 | 1.7282 |
| tp | S_unpack_f2 | 1085884 | 15.450 | 631440 | 26.5698 | 1.7197 |
| tp | S_vaddss4 | 2120418 | 7.912 | 1228160 | 13.6604 | 1.7265 |
| tp | S_vmaxs4 | 1356366 | 12.369 | 783200 | 21.4214 | 1.7318 |
| tp | ffma2 | 317290 | 52.877 | 182320 | 92.0207 | 1.7403 |
| tp | lop3 | 308454 | 54.391 | 177696 | 94.4153 | 1.7359 |

**The TIRx kernels are slower than the raw-CUDA harness for some ops, and that is a property of the kernel,
not of the timer:** LOP3/FFMA2 chains 5.61 vs 4.31 cycles, R_mixed 11.7 vs 8.4, S_unpack_f2 30.1 vs 19.3,
VIADD.S8x4 5.85 vs 5.32 latency and 81 vs 122 /clk/SM throughput, while MUFU (sin 18.0 vs 18.1) and the
SM100 intrinsics (vaddss4 24.4 vs 26.8) match or are faster. Both timers see the same numbers inside each
kernel, so the difference comes from the code TIRx/NVRTC generates around the `func_call` (not inspected in
the time available; the raw harness's SASS is shown per row above and has exactly the intended instructions).
The deltas Rubin vs SM100 keep their sign and rough size in the TIRx kernels too (R_mixed -18 cyc,
add.s8x4 -18.5 cyc, relu -16.5 cyc, sin2pi -8.0 cyc).
