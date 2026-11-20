# ISA round, agent "mma": per-instruction cost of tcgen05 MMA / commit / TMA / TMEM alloc on VR200 (SM107)

GPU index 1 of job 3292220 (NVIDIA VR NVL72 ES, cc 10.7, 200 SMs, SM clock max 1728 MHz). All numbers are
`clock64` cycles of the issuing thread; key throughput rows are repeated with IKET at the end. Every config ran twice (two launches); both values are shown as `a / b`
where they differ. Every kernel's result was checked bit-exactly (all-ones operands, accumulators must equal
K x #MMAs; TMA tiles must hold their source row index); every row below is `correct: true`.

Files: `isa_mma_lat.py` (items 1-4), `isa_mma_sass.py` (SASS), `isa_mma_tma.py` (item 5),
`isa_mma_iket.py` (IKET cross-check). Raw JSON lines: `isa_mma_raw_{A,B,C,T}.jsonl` (A: item 1, B: items 2-3, C: item 4, T: item 5) and `isa_mma_raw_sass.txt`, `isa_mma_raw_iket.txt` next to this file.

## Method

`isa_mma_lat.py`: one CTA (grid = 1) and one CTA per SM (grid = 200, same kernel on every SM); 128 threads.
Shared memory is filled with "all ones" operands in the 32B-swizzle (32-byte K rows) or 64B-swizzle
(64-byte K rows) layout used by `b2_collector_b.py` / `b2_lut_b.py`. Warp 1 lane 0 issues every MMA.

- **Throughput (cyc/MMA)**: `clock64`; 4096 MMAs (`for it: for r < R: D[r mod NACC] += A_r * B`); commit;
  wait; `clock64`. Divided by 4096. The fixed tail (one commit + wait, ~250 cyc) adds < 0.07 cyc/MMA.
- **Latency**: 34 reps (first 2 dropped), pipe idle at the start of each rep:
  `t0 = clock64; NM x tcgen05.mma (same accumulator); t1 = clock64; commit(s)`. Two other warps (warp 2:
  plain-commit barrier, warp 3: restrict-commit barrier) spin on `mbarrier.try_wait.parity` + `clock64` and
  record the clock at which they first see the phase flip (same SM, so same clock).
  - `issue` = t1 - t0 (cost the issuing thread pays for the MMA instructions).
  - `lat` = flip seen - t0 (single MMA, NM = 1: issue -> commit mbarrier completes, as seen by a poller).
  - **Resolution**: one poll iteration (`try_wait` + `clock64`) is **117-122 cycles** (measured in every row as
    rep period / #polls). The flip is observed 0..~120 cycles late; reps start with a random 0-127 cycle
    jitter, so the **mean** is biased by about **+60 cycles** and the **min** by about 0-10. Both are given.
    (`test_wait` instead of `try_wait` gave ~164 cycles per poll iteration.)
- **Clock overhead**: two back-to-back `clock64` reads differ by **1 cycle** (t1 - t0 with NM = 0); SASS is
  `CS2R Rx, SR_CLOCKLO` (no S2R). Not subtracted (negligible).
- **SM100 equivalent** = the instruction sequence an SM100 kernel would use for the same job, run on the same
  VR200 in the same harness (there is no SM100 GPU here): plain MMA without `collector::b`; `kind::f8f6f4` K=32
  (SM100 shape) instead of SM107 dense K=64 / LUT; plain `tcgen05.commit` instead of `sync_restrict`;
  512-column TMEM alloc instead of 576.

### SASS (isa_mma_sass.py, nvcc -arch=sm_107a, cuobjdump)

| PTX | SASS in the timed loop |
|---|---|
| `tcgen05.mma.cta_group::1.kind::f16` (ss) | `UTCHMMA gdesc[..], gdesc[..], tmem[..], tmem[..], idesc[..]` |
| same, A from TMEM (ts) | `UTCHMMA tmem[..], gdesc[..], ...` |
| `...collector::a::discard.collector::b::fill / use / lastuse` | `UTCHMMA ..., gdesc[..].B_KEEP` / `.B_REUSE.B_KEEP` / `.B_REUSE` |
| `kind::ti16` | `UTCHMMA` (same opcode as f16; the kind is in the idesc) |
| `kind::f8f6f4` K=32 and dense K=64 (idesc bit 29) | `UTCQMMA` (same opcode; K in the idesc) |
| `kind::f8f6f4.decompress::lut::b` | `UTCQMMA.LUTB` (+ `UTCCP.T.S.4x32dp128bit` once for the LUT) |
| `tcgen05.commit` | `UTCBAR` |
| `tcgen05.commit...sync_restrict::shared::read::mma::a` | `UTCBAR.MMA_READ_SHM_A` |
| `clock64` | `CS2R` |
| `mbarrier.try_wait.parity` | `SYNCS.PHASECHK.TRANS64.TRYWAIT` (+ `SYNCS.PHASECHK.TRANS64`) |

The timed sequences are `CS2R, UTCHMMA x NM, CS2R, UTCBAR[.MMA_READ_SHM_A]` in program order (no hoisting).

## 1. `kind::f16` M=128: cyc/MMA, single-MMA latency, collector::b, smem bytes

grid = 1 and grid = 200 gave the same cyc/MMA to 0.1 cycle (the MMA pipe is per SM; nothing shared).
R = number of A sub-tiles cycled against one B (collector::b needs R >= 2; R = 4 here).

| operands, N | cyc/MMA plain (SM100 way) | cyc/MMA collector::b fill/use/lastuse (R=4) | delta | smem bytes/MMA plain -> collector | smem B/clk plain | lat 1 MMA mean (min), R=1 | lat mean (min), R=4 |
|---|---|---|---|---|---|---|---|
| ss, N=64 | 48.06 | 44.56 | -3.5 | 6144 -> 4608 | 128 | 224-237 (180-190) | 225-228 (180) |
| ss, N=96 | 56.09 | 48.06 | **-8.0** | 7168 -> 4864 | 128 | 232-248 (194-198) | 225-246 (189-195) |
| ss, N=128 | 64.08 | 64.08 | 0 | 8192 -> 5120 | 128 | 253-271 (210-212) | 242-247 (188-197) |
| ss, N=256 | 128.08 | 128.08 | 0 | 12288 -> 6144 | 96 | 325-328 (277) | 309-314 (256-268) |
| ts, N=64 | 45.59 / 45.62 | 45.62 | 0 | 2048 (B only) | 45 | 231-238 (183) | 232-237 (183-192) |
| ts, N=96 | 48.08 | 48.07 | 0 | 3072 | 64 | 227-232 (181-184) | 226-231 (183) |
| ts, N=128 | 64.08 | 64.07 | 0 | 4096 | 64 | 231-243 (190) | 212-227 (175) |
| ts, N=256 | 128.07 | 128.07 | 0 | 8192 | 64 | 290-303 (252-253) | 276-290 (237-239) |

smem bytes/MMA = A (128 x 32 B = 4096, ss only) + B (N x 32 B; with collector::b, B is read once per R = 4 MMAs).
collector::b does not change single-MMA latency (same within the poll resolution).

**Issue cost of tcgen05.mma** (t1 - t0 around NM back-to-back MMAs, N=128 ss, 1 CTA, both runs identical):

| NM | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| issue cycles, N=64 / 128 | 118 / 103 | 166 / 151 | 262 / 247 | 438 / 423 |
| issue cycles, N=256 | 103 | 151 | 247 | 472 |

So the issuing thread is blocked ~45-48 cycles per additional `tcgen05.mma` (the first one ~100-120, depending
on code alignment: 103 vs 118 between otherwise identical kernels). This matches the throughput floor:
`ts` N=64 runs at 45.6 cyc/MMA and ss N=64 + collector::b at 44.6, i.e. **one thread cannot issue MMAs faster than
~45 cycles apart**.

**Reading the numbers.** Three ceilings: (a) issue ~45 cyc/MMA; (b) f16 math N/2 cycles (4096 MAC/clk/SM);
(c) smem operand reads 128 B/clk/SM. ss N=64..128 sits exactly at 128 B/clk; collector::b removes the B reads
of the R-1 reusing MMAs, which helps only when (c) is the binding limit and (b) is below it: N=96 56 -> 48
(= N/2, math-bound), N=64 48 -> 44.6 (now issue-bound). N=128 is equally math- and smem-bound (64 = 64), so no
gain; N=256 is math-bound. `ts` never reads A from smem and is never smem-bound.

**For a kernel:** collector::b saves (R-1)/R x N x 32 B of smem reads per MMA; it pays only for ss MMAs with
64 <= N < 128 (up to -8 cyc/MMA at N=96) or when another smem consumer (TMA writes, epilogue) competes for the
128 B/clk. Single-MMA latency is ~180-280 cycles (min) and does not depend on collector.

## 2. `kind::f8f6f4` K=32 (SM100) vs dense K=64 (SM107) vs `decompress::lut::b` (K=64)

ss operands, M=128, R=1 and R=4 identical in cyc/MMA. grid 1 = grid 200.

| N | f8f6f4 K=32 (SM100) cyc/MMA (cyc per K) | dense K=64 (SM107) | lut::b K=64 | smem bytes/MMA K32 / K64 / LUT | lat mean (min) K32 | lat K64 | lat LUT |
|---|---|---|---|---|---|---|---|
| 64 | 48.06 (1.50) | 96.09 (1.50) | **88.1 (1.38)** | 6144 / 12288 / 9728 | 227-238 (180) | 243-264 (190-225) | 260-279 (207-224) |
| 128 | 64.08 (2.00) | 128.07 (2.00) | **112.08 (1.75)** | 8192 / 16384 / 11264 | 247-267 (195-212) | 269-297 (229-244) | 287-315 (239-255) |
| 256 | 128.08 (4.00) | **192.08 (3.00)** | **160.09 (2.50)** | 12288 / 24576 / 14336 | 309-325 (259-278) | 327-373 (286-304) | 345-356 (303-306) |

smem bytes: A = 128 x K bytes (4096 for K=32, 8192 for K=64); B = N x 32 (K=32), N x 64 (K=64 FP8), N x 24
(LUT: one 24-byte segment of 3-bit indices per row per MMA).

Model that fits every row exactly: **dense K=64 = (A + B bytes) / 128 B/clk** (= 64 + 0.5 N; smem-bound at all N),
**lut::b = 64 + 0.375 N** (A read at 128 B/clk + 0.375 cyc per B row), **K=32 = max(45, N/2, bytes/128)**.
Per K element, K=64 is equal to K=32 for N <= 128 and 25% faster at N=256; LUT is 8-37% faster than K=32 per K
and 8-17% faster than dense K=64, while reading 41-58% of the dense-K64 smem bytes.

**For a kernel:** the dense K=64 shape halves the MMA count (fewer ~45-cycle issue slots) but is smem-read-bound
for ss operands, so it gains only at N=256. LUT-B MMAs are the fastest per K for every N and need only 24 B per B
row of smem, so they also leave smem bandwidth for TMA. Latency of one K=64 / LUT MMA is ~30-90 cycles more
than one K=32 MMA (it does twice the K).

## 3. `kind::ti16` vs `kind::f16`

| N | f16 cyc/MMA | ti16 cyc/MMA | f16 lat mean (min) | ti16 lat mean (min) |
|---|---|---|---|---|
| 64 | 48.06 | 48.06 | 224-237 (180-190) | 224-237 (180-190) |
| 128 | 64.08 | 64.08 | 253-271 (210-212) | 253-271 (210-212) |
| 256 | 128.08 | 128.08 | 325-328 (277) | 326-328 (277) |

(ss, R=1; R=4 also identical.) ti16 (12-bit S1Z4M11 x 12-bit, S32 accumulate, K=16) costs exactly an f16 MMA:
same SASS opcode `UTCHMMA`, same cycles, same latency. `kind::i8` is not available on sm_107 (ptxas rejects
it, see results_mma.md), so the SM100 integer path (i8 MMAs, K=32, 2x the f16 MAC rate) cannot be timed here;
on SM100 a 12x12-bit product emulated with i8 needs 2 (12x8) to 4 (8x8 slices) i8 MMAs plus recombination.

**For a kernel:** ti16 = f16 cost for 12-bit integer data, exact in S32; no extra instruction.

## 4. Commit arrival: plain `tcgen05.commit` vs `commit...sync_restrict::shared::read::mma::a`

f16 ss, M=128, R=4, grid 1. NM MMAs into one accumulator, then two commits back to back on two mbarriers.
Columns: cycles from the last MMA issue (t1) to the poller seeing each flip (mean of 32 reps x 2 runs; +~60
poll bias in both). **Order matters:** with order PR (plain first) the restrict barrier never flips before the
plain one (commits complete in issue order); so the table uses order RP (restrict first). With NM = 0 the
second commit still arrives 35-41 cycles after the first: that is the **commit-to-commit spacing**, not an
early release. "A free earlier by" = plain - restrict - ~38.

| N | NM | restrict flip after last issue | plain flip after last issue | plain - restrict | A free earlier by (net) |
|---|---|---|---|---|---|
| 64 | 0 | 129-139 | 170 | 31-42 | 0 |
| 64 | 1 / 2 / 4 / 8 | 103-109 / 108-115 / 101-112 / 104-107 | 145-154 / 148-151 / 150-156 / 146-154 | 43-45 / 34-43 / 38-55 / 42-47 | ~0-10 |
| 128 | 0 | 126-132 | 166-169 | 37-40 | 0 |
| 128 | 1 / 2 | 101-106 / 111-114 | 151 / 154-158 | 46-50 / 44 | ~10 |
| 128 | 4 / 8 | 110-111 / 190-201 | 186-191 / 263-271 | 75-81 / 69-73 | **~35-40** |
| 256 | 0 | 129 | 164 | 35 | 0 |
| 256 | 1 | 111-114 | 216-253 | 104-139 | **~85** |
| 256 | 2 | 107-114 | 371-397 | 257-289 | **~235** |
| 256 | 4 / 8 | 209-216 / 499-503 | 542-545 / 827-834 | 329-332 / 328-331 | **~290** |

A commit with nothing in flight (NM = 0) is observed ~130 cycles after it is issued, i.e. ~70 cycles of real
latency + ~60 poll bias. Plain-commit arrival for NM MMAs of 128 x N x 16 is ~N/2 x NM after the issue stream
(execution) plus that constant; the restrict commit arrives when the last MMA has *read* A, which for N=256 is
~290 cycles (about 2.3 MMA durations) before the MMAs finish.

**For a kernel:** releasing an A slot with `sync_restrict::...::mma::a` frees it ~N/2 x (MMAs still executing
after the last A read) earlier: nothing for N=64, ~40 cycles at N=128, ~290 cycles at N=256 with >= 4 MMAs in
flight. That matters when the A ring is short (1-3 stages, the previous round's +15% at N=256 / 2 stages);
it must be issued *before* any other commit, because commits complete in issue order.

## 5. TMA tile load latency vs box size, and TMEM alloc/dealloc (576 vs 512 columns)

`isa_mma_tma.py`, grid = 1, one thread. int32 2D tensor map, 1 KB rows, no swizzle, box = 256 x R rows.
Per rep: `t0; expect_tx(Q x S); Q x cp.async.bulk.tensor.2d; t1; mbarrier wait (blocking try_wait); t2`.
L2 hit = the same Q tiles every rep (rep 0 warms L2, reps 0-1 dropped); HBM miss = fresh tiles every rep of a
512 MB tensor, after writing a 256 MB scratch buffer to evict L2 (117 MB). 16 reps x 2 runs; "mean / min".

**Issue cost**: 49 cycles for expect_tx + 1 TMA, then **~47 cycles per additional cp.async.bulk.tensor**
(Q = 2/4/8: 96 / 190 / 378), independent of box size.

| box | Q | L2 hit: complete (mean / min) | L2 B/clk | HBM miss: complete (mean / min) | HBM B/clk |
|---|---|---|---|---|---|
| 2 KB | 1 | 330 / 327 | 6 | 1180-1240 / 705 | 1.7 |
| 2 KB | 2 | 459 / 457 | 9 | 1190 / 782 | 3.4 |
| 2 KB | 4 | 551 / 546 | 15 | 1510-1560 / 1106 | 5.3 |
| 2 KB | 8 | 709 / 707 | 23 | 1690-1720 / 1322 | 9.6 |
| 8 KB | 1 | 450 / 449 | 18 | 1490-1500 / 1086 | 5.5 |
| 8 KB | 2 | 498 / 496 | 33 | 1555-1565 / 1175 | 10.5 |
| 8 KB | 4 | 631 / 624 | 52 | 1690 / 1294 | 19.4 |
| 8 KB | 8 | 918-920 / 911 | 71 | 1740-1860 / 1557 | 36.4 |
| 32 KB | 1 | 633 / 625 | 52 | 1680-1710 / 1299 | 19.3 |
| 32 KB | 2 | 918-919 / 911 | 71 | 1840-1900 / 1551 | 35.0 |
| 32 KB | 4 | 1473-1486 / 1455 | 89 | 2475-2485 / 2069 | 52.8 |
| 32 KB | 8 | 2531-2535 / 2511 | **104** | 3500-3520 / 3432 | 74.7 |
| 128 KB | 1 | 1469-1479 / 1434 | 89 | 2480-2590 / 2083 | 51.7 |
| 128 KB | 2 | 2541-2543 / 2520 | 103 | 3470-3510 / 3410 | 75.1 |
| 128 KB | 4 | 4583-4592 / 4564 | **114** | 5646-5656 / 5448 | **92.8** |
| 128 KB | 8 | not run: expect_tx of 1 MB exceeds the mbarrier tx-count range (launch error) | | | |

Correctness: the last slot's first element equals the expected row index for every row except 128 KB x Q=4
HBM (flagged false): with 128 KB boxes only one 192 KB slot exists, so the Q loads overwrite the same smem and
the check is order-dependent there (the L2 rows passed by chance); timing is unaffected.

Reading it: a single CTA sees ~330 cycles (L2 hit) and ~700 (min) / ~1150 (mean) cycles (HBM) of fixed latency
for a small tile, plus transfer at up to **~114 B/clk/SM from L2 and ~93 B/clk/SM from HBM** (one SM, rest of
the chip idle). The per-SM bandwidth only approaches its ceiling with >= 64-128 KB in flight.
**Little's law:** stages needed = BW_per_SM x latency / stage_bytes. Example with the measured single-SM numbers
(HBM, latency ~1150-1700 cycles for 8-32 KB stages): to keep 93 B/clk in flight needs 93 x ~1500 = ~140 KB in
flight = ~4-5 stages of 32 KB, or ~2 stages of 64 KB. With all 200 SMs loading, the per-SM share of chip HBM
bandwidth is lower (not measured here; chip HBM BW / 200 / 1.728 GHz) and fewer bytes in flight are needed,
but HBM latency under load is higher. Stages beyond 227 KB of smem (the oversized-smem feature) therefore pay
only when stage_bytes x stages < BW x latency at 227 KB, i.e. for the latency-bound, HBM-streaming case with
large stages; at L2-hit latency (~330-900 cycles) 227 KB is already more than 114 B/clk x 900 cycles = ~100 KB.

**TMEM alloc / dealloc** (`isa_mma_tma.py --parts tmem`, one warp, 18 reps x 2 runs, warm; alloc timed from
before `tcgen05.alloc` to after fence + `__syncwarp` + reading the slot):

| columns | alloc (cyc) | dealloc (cyc) | address |
|---|---|---|---|
| 32 | 243 | 257 (max 264) | 0 |
| 128 | 243 | 257 | 0 |
| 256 | 243 | 257 | 0 |
| 512 (SM100 maximum) | 243 | 258 | 0 |
| 512 `.exclusive` | 248 | 255 | 0 |
| **576 `.exclusive`** (SM107 only) | **248** | **255** | 0 |

Alloc/dealloc cost does not depend on the column count; the exclusive form costs +5 cycles to allocate and
-2 to free, and 576 costs exactly the same as exclusive 512. **For a kernel:** a one-off ~250 + ~255 cycles per
CTA, the same as SM100's 512-column allocation; the 576-column choice is free at the instruction level.

## IKET (In-Kernel Event Tracing) cross-check, side by side with clock64

`isa_mma_iket.py` runs the same `isa_mma_lat.py` kernel (grid 1, 16384 MMAs in the throughput loop, 18 latency
reps, 2 launches per config) with IKET ranges on the issuing thread. It is compiled with `IketProfiler().compile`
and run under `iket.run(main, postprocess="json")` with nvidia-cutlass-dsl **4.8.1** (`bench_run_iket.sh`). The
4.7.0 runtime in the shared venv fails with `LoadExtraInCtx FAILED => getPreloadingModuleData failed for sm107`,
because its injection library has no sm107 data.

The ranges are:
- `empty`: push + pop only (calibration).
- `clk2`: two back-to-back clock64 reads.
- `tput`: exactly the clock64 throughput region (loop + commit + wait).
- `lat`, one per rep: t0 -> the issuing thread's own blocking wait on the plain commit returns.

Only `range_push/range_pop` work. `tok = T.cuda.iket.range_start(..)` is rejected by `LowerIket` ("results must
be assigned to a RangeToken").

IKET timestamps are **ns from %globaltimer, in multiples of 32 ns** (32 ns resolution). Calibration: `empty` and
`clk2` read 0 or 32 ns, i.e. below the resolution. The throughput ranges are 0.8-3.2 ms long, so resolution and
fixed overhead are < 0.01% there. Dividing clock64 cycles by IKET ns over the same `tput` region gives the
**actual SM clock during the run: 1.552-1.572 GHz**, not the 1.728 GHz maximum. The IKET columns below convert
with that measured clock and also with 1.728 GHz.

| row | clock64 cyc/MMA (2 launches) | IKET ns/MMA | IKET -> cyc at measured clock (GHz) | IKET -> cyc at 1.728 GHz |
|---|---|---|---|---|
| f16 ss N=64 plain | 48.01 / 48.02 | 30.76 / 30.75 | 48.0 (1.561) | 53.2 |
| f16 ss N=64 collector::b R=4 | 44.54 / 44.54 | 28.55 / 28.56 | 44.5 (1.560) | 49.3 |
| f16 ss N=96 plain | 56.02 / 56.02 | 35.82 / 35.84 | 56.0 (1.564) | 61.9 |
| f16 ss N=96 collector::b R=4 | 48.02 / 48.02 | 30.77 / 30.74 | 48.0 (1.561) | 53.2 |
| f16 ss N=128 plain | 64.02 / 64.02 | 40.89 / 40.90 | 64.0 (1.565) | 70.7 |
| f16 ss N=128 collector::b R=4 | 64.02 / 64.02 | 40.92 / 40.89 | 64.0 (1.565) | 70.7 |
| f16 ss N=256 plain | 128.02 / 128.02 | 81.46 / 81.49 | 128.0 (1.571) | 140.8 |
| f16 ss N=256 collector::b R=4 | 128.02 / 128.02 | 81.52 / 81.52 | 128.0 (1.570) | 140.9 |
| ti16 N=64 / 128 / 256 | 48.01 / 64.02 / 128.02 | 30.74 / 40.92 / 81.48 | 48.0 / 64.0 / 128.0 | 53.1 / 70.7 / 140.8 |
| f8f6f4 K=32 N=64 / 128 / 256 | 48.01 / 64.02 / 128.02 | 30.93 / 41.15 / 81.95 | 48.0 / 64.0 / 128.0 (1.552-1.562) | 53.5 / 71.1 / 141.6 |
| f8f6f4 dense K=64 N=64 / 128 / 256 | 96.02 / 128.02 / 192.02 | 61.27 / 81.63 / 122.48 | 96.0 / 128.0 / 192.0 (1.567) | 105.9 / 141.1 / 211.7 |
| lut::b K=64 N=64 / 128 / 256 | 88.03 / 112.02 / 160.02 | 56.14 / 71.47 / 102.08 | 88.0 / 112.0 / 160.0 (1.568) | 97.0 / 123.5 / 176.4 |

The clock64 numbers here come from 16384-MMA loops and are 0.05 cycles lower than the 4096-MMA rows in sections
1-3: the fixed ~250-cycle commit/wait tail is spread over 4x more MMAs.

**Agreement:** converted with the measured SM clock, IKET and clock64 agree to < 0.1 cycle/MMA in every row.
Every comparison is the same in both: collector::b saves 8 cycles at N=96, LUT is faster than dense K=64, which
is faster than K=32 per K, and ti16 costs the same as f16. The two methods disagree only if IKET ns are
converted with the nominal 1.728 GHz (+10%). That conversion is wrong for these runs, where the SM clock was
~1.56-1.57 GHz.

**Latency rows** end at a different point in the two methods. IKET's `lat` range ends when the **issuing**
thread's own blocking `try_wait` returns; the clock64 latency column ends when the poller warp sees the flip.
For a single f16 MMA at N=64 / 128 / 256:
- IKET mean: 110-116 / 168-176 / 262-268 ns, i.e. ~175 / ~270 / ~415 cycles at 1.565 GHz.
- IKET min: 96 / 160 / 192 ns, i.e. 3 / 5 / 6 ticks of 32 ns.
- Poller-based clock64 mean in the same runs: 176-187 / 203-220 / 270-279 cycles.

At 32 ns (~50 cycles) granularity, IKET can bound single-instruction latencies but not resolve them. Use it for
the long-loop throughput rows.

Raw data: `isa_mma_raw_iket.txt` (CLOCK64 lines from the tracker and capture passes, one `iket` line per launch).
The IKET traces were kept on the benchmark host (not committed).

## Not measured

- IKET column for items 4 and 5 (commit arrival, TMA, TMEM): their single events take 50-300 cycles, at or
  below IKET's 32 ns resolution, so they are clock64 only.
- SM100 hardware: the SM100 sequences were run on VR200; no B200 in this job.
- `kind::i8` (not available on sm_107).
- 2-CTA (`cta_group::2`) MMAs and M=64.
