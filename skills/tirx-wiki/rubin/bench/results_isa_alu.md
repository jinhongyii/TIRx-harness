# Rubin (SM107) ALU instructions, measured one instruction at a time (agent "alu", VR200 GPU 0)

## Method (shared by every table below)
Harness: `isa_alu_util.py`. Each benchmark script (`isa_alu_<item>.py`) generates one CUDA file in which every
timed op is an `asm volatile` PTX block, builds it with the container's nvcc 13.5
(`-gencode=arch=compute_107a,code=sm_107a -O3`), runs it, and reads the SASS of the **same executable** with
`cuobjdump -sass`. (Raw CUDA instead of TVMScript so that the ILP K and unroll U are template parameters and
nothing passes through the TIR simplifier, cf. S14/S19; the PTX strings are the same ones `T.ptx[...]` emits.)
Constants come from a `prm[]` array in global memory, so nothing is constant-folded (and S18 cannot trigger).

* **latency**: grid 1 x block 1, one dependent chain (the result of op i is the input of op i+1). Two builds
  with U = 8 and U = 32 ops per loop trip (`#pragma unroll 1` on the trip loop); latency = slope of
  `clock64` cycles vs number of ops, so the loop overhead cancels. The intercept (loop overhead per trip) is
  reported in the JSON (`loop_overhead_cyc_per_trip`, 2-16 cycles).
* **throughput**: grid = #SMs (one CTA per SM, checked with `%smid`), W warps per CTA, K independent chains
  per thread, 64 ops per chain per trip. CTA-local `clock64` between two `__syncthreads`, so the rate is in
  SM cycles. **Unit: thread-ops per clock per SM** (one warp instruction = 32). Sweep K in {1,2,4,8,16} x
  W in {1,4,8,16,32}; "ILP x warps to saturate" = the smallest K*W reaching 95% of the best rate.
* **pairing**: the op and a partner op (each on its own chain) in the same loop body 1:1, K in {4,8} x
  W in {16,32}; rate = pairs/clk/SM. If the two use different pipes the pair rate stays near
  min(rate_op, rate_partner); if they share a pipe it drops to 1/(1/rate_op + 1/rate_partner).
* **SASS**: opcodes per op in the U=32 latency kernel (count / 32; only opcodes that occur once per op).
  `@sm_100a`: the SM100 variant compiled alone for sm_100a, to show that the SM100 sequence is the same there.
* **correctness**: every variant is run on 256 random inputs for one op and compared with a numpy reference;
  where Rubin and SM100 variants are bit-identical by construction, the output hashes after the full timed
  loop are compared at every (K, W).
* Every number: 3 timed launches per configuration (spread shown as min-max when not 0), and every script was
  run twice (run 2 in brackets when it differs).

Partner baselines measured in the same binary (run 1 / run 2 identical within 0.02):

| partner op | SASS | latency (cyc) | saturated throughput (/clk/SM) | ILP x warps |
|---|---|---|---|---|
| `fma.rn.f32x2` | FFMA2 | 4.0 | 58.7 (packed instr; = 117 FMA lanes) | K2 x W8 |
| `ex2.approx.ftz.f32` | MUFU.EX2 | 14.0 | 32.1 | K4 x W4 |
| `cvt.rn.satfinite.e4m3x2.f32` (+ zero-extend) | F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C + LOP3 | 8.0 (incl. the 4-cyc LOP3) | 32.0 | K1 x W8 |
| `lop3.b32` | LOP3.LUT | 4.0 | 63.8 | K2 x W8 |

## 1. Mixed-precision packed FMA + down-converting add (`isa_alu_mixed.py`)
**What / how.** Job per bf16x2 word w with per-lane f32 constants g, b, r: `w' = bf16_rz(fma(w, g, b) + r)`;
w' is fed back as w (chain). Rubin: `fma.rn.f32x2.bf16x2.f32x2.f32x2` (bf16x2 operand widened inside the FMA)
then `add.rz.bf16x2.f32x2.f32x2` (sum rounded to bf16x2 inside the add). SM100 best: unpack with `shl`/`and`,
`fma.rn.f32x2`, `add.rz.f32x2`, `cvt.rz.bf16x2.f32`; also a scalar-FFMA variant. All three are bit-identical
(0 mismatches vs numpy on 256 words; equal hashes after the full loop at all 25 (K, W) points).

| instruction (Rubin) vs best SM100 sequence | SASS per word | latency (cyc per word, chain) | saturated throughput (words/clk/SM) | ILP x warps to saturate | pipe | notes |
|---|---|---|---|---|---|---|
| Rubin `fma.rn.f32x2.bf16x2...` + `add.rz.bf16x2.f32x2...` | FHFMA2.F32 + FHADD2.BF16 (2) | **8.0** (2 x 4) | **31.3** | K2 x W8 | FMA (2 FMA-pipe instr per word) | 31.3 words/clk = 62.6 FMA-pipe instr/clk, the FFMA2 ceiling |
| SM100 unpack + `fma.rn.f32x2` + `add.rz.f32x2` + `cvt.rz.bf16x2.f32` | LOP3 + IMAD.U32/SHF + FFMA2 + FADD2.RZ + F2FP.BF16.PACK_AB.RZ (5) | 19.0 | 19.7 | K4 x W16 | FMA + ALU + F2FP | same SASS for sm_100a |
| SM100 unpack + 2x `fma.rn.f32` + 2x `add.rz.f32` + cvt | 2 FFMA + 2 FADD.RZ + LOP3 + SHF + F2FP (7) | 20.5 | 15.7 | K2 x W8 | FMA + ALU + F2FP | worse than f32x2 |
| **delta (Rubin - best SM100)** | -3 SASS | **-11.0 cyc** | **+11.6 words/clk (1.59x)** | | | |

Pairing (pairs/clk/SM; R alone 31.3):

| partner | partner alone | pair rate | if shared pipe | if separate pipes | reading |
|---|---|---|---|---|---|
| FFMA2 | 58.7 | 21.3 | 20.4 | 31.3 | shared: FHFMA2/FHADD2 are FMA-pipe instructions |
| MUFU.EX2 | 32.1 | 28.9 | 15.8 | 31.3 | separate (8% loss) |
| F2FP e4m3 (+LOP3) | 32.0 | 23.3 | 15.8 | 31.3 | mostly separate; 26% loss, likely issue/dispatch (4 instr per pair) |
| LOP3 | 63.8 | 25.0 | 21.0 | 31.3 | mostly separate; 20% loss (3 instr per pair) |

**What this means for a kernel.** Per bf16x2 word the Rubin pair saves 3 SASS instructions (the unpack ALU
ops and the F2FP pack) and 11 cycles of dependent latency, and it stops using the ALU and F2FP pipes
entirely. It still costs 2 FMA-pipe slots per word, the same as SM100, so an epilogue that is already
FMA-pipe bound gains nothing; one that is issue- or latency-bound (short chains, few warps) gains up to 1.6x
on this part.
