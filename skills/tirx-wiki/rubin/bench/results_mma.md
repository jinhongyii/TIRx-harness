# Rubin microbenchmarks: agent "mma" (VR200, GPU 0)

Device: NVIDIA VR NVL72 ES, cc 10.7, 200 SMs, L2 112 MiB. CUDA 13.5 container, TIRx runtime overlay.
Timing: CUDA events, median of 5 repeats x 10 launches (common.time_launches); spread = min..max of the 5.

## Summary

| # | Feature | File | Verdict | Headline (A -> B) |
|---|---|---|---|---|
| B1 | oversized smem (deeper TMA ring) | `b1_oversized_smem_stages.py` | confirmed only when few SMs stream; no gain at full chip | 200 SMs: 9.7 TB/s with 4 stages = 10 stages. 50 SMs light consumer: 6929 -> 8737 GB/s (+26%) |
| B2 | `collector::b` | `b2_collector_b.py` | confirmed in a narrow window (smem-read-bound `ss` MMAs, 64 <= N < 128) | N=96: 56.05 -> 48.05 cyc/MMA (+15%), N=64 +6%, N>=128 or TMEM-A: 0% |
| B3 | `commit.sync_restrict::shared::read::mma::a` | `b2_commit_restrict_a.py` | confirmed at 1-3 A stages | N=256, 2 stages: 566 -> 493 ns per k-tile (+15%); >= 4 stages: 0% |
| B4 | `decompress::lut::b` | `b2_lut_b.py` | confirmed, smaller than the README's 8/3x | 1.35x at equal stages, 1.48x at equal smem (170.9 -> 115.6 us) |
| B5 | `kind::ti16` vs int8 slices | `b2_collector_b.py --kinds ti16 i8` | baseline not runnable on SM107 | ti16 = f16 rate (2.48 POPS); `kind::i8` fails to compile/load for sm_107a |

Cross-cutting observation: three different kernels (B1 HBM stream at 200 SMs, B3 L2-resident refills, B4
weights + L2 activations) all top out at ~9.1-9.8 TB/s aggregate TMA ingest. So ~9.7 TB/s may be a
fabric/ingest ceiling of this ES part rather than HBM peak; torch copy_ reaches 8.2 TB/s (read+write).
The benchmark kernels were not run through Synccheck/Racecheck/NumSim; correctness is the per-row GPU-vs-reference check.

## B1: oversized shared memory -> deeper TMA ring (`b1_oversized_smem_stages.py`)

**What.** One CTA per SM, 160 threads. One producer thread streams this CTA's tiles of a 1.07 GB int32
array (HBM, >> 112 MiB L2) through a ring of `STAGES x 32 KB` smem slots with TMA (full/empty mbarriers,
same structure as kernels/g1_oversized_smem.py). 4 consumer warps either reduce the whole stage
(`sum`, 64 coalesced LDS.32 per thread per stage) or read one word (`touch`). Only the stage count
changes; `> 7` stages (> 227 KB) needs `shared_memory_mode="allow_oversized"`. Control rows (`A_ctrl_mode`)
run the <=227 KB configs with the mode set. Correctness: wrapping int32 sum == torch, all rows `correct: true`.

### Run 1 (all 200 SMs, 32 KB stages) - GB/s

| stages | smem KB | sum A | sum A+mode | touch A | touch A+mode |
|---|---|---|---|---|---|
| 2 | 65 | 8248.0 | 8245.0 | 8722.7 | 8743.0 |
| 3 | 97 | 9599.8 | 9583.5 | 9672.1 | 9713.5 |
| 4 | 129 | 9743.6 | 9703.3 | 9770.4 | 9806.5 |
| 5 | 161 | 9697.1 | 9668.8 | 9733.4 | 9734.8 |
| 6 | 193 | 9655.1 | 9628.4 | 9791.3 | 9766.6 |
| 7 | 225 | 9622.2 | 9578.6 | 9790.1 | 9799.6 |
| 8 | 257 | - | **9634.7** (B) | - | **9738.2** (B) |
| 9 | 289 | - | **9610.1** (B) | - | **9804.8** (B) |
| 10 | 321 | - | **9622.8** (B) | - | **9828.5** (B) |

### Run 2: active-SM sweep (`sum` consumer), GB/s. Bold = needs >227 KB (allow_oversized).

Grid = CTAs, one per SM; fewer active SMs means each SM must sustain more bytes in flight.

| grid | stage KB | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 12 | 13 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 200 | 16 | 5596 | 7355 | 8626 | 9229 | 9597 | 9659 | 9749 | 9616 | 9514 | 9309 | 9262 | 9192 | **9379** | **9321** | **9294** |
| 200 | 32 | 8287 | 9594 | 9716 | 9677 | 9635 | 9606 | **9633** | **9606** | **9634** | - | - | - | - | - | - |
| 100 | 16 | 2899 | 4063 | 5237 | 5720 | 6533 | 6726 | 8296 | 7212 | 7218 | 7178 | 7212 | 7024 | **8544** | **7980** | **8231** |
| 100 | 32 | 4832 | 6453 | 8020 | 8850 | 9464 | 9842 | **9678** | **9619** | **9501** | - | - | - | - | - | - |
| 50 | 16 | 1481 | 2046 | 2726 | 2960 | 3349 | 3447 | 4217 | 3650 | 3635 | 3655 | 3603 | 3543 | **4377** | **4166** | **4198** |
| 50 | 32 | 2555 | 3473 | 4349 | 4898 | 5334 | 5179 | **6096** | **5908** | **5867** | - | - | - | - | - | - |
| 25 | 16 | 764 | 1055 | 1394 | 1512 | 1700 | 1737 | 2184 | 1860 | 1853 | 1833 | 1858 | 1798 | **2203** | **2046** | **2100** |
| 25 | 32 | 1297 | 1759 | 2241 | 2493 | 2736 | 2604 | **3050** | **2979** | **3004** | - | - | - | - | - | - |

All rows correct. References on the same GPU: torch copy_ of 1 GiB int32 = 8179 GB/s (read+write);
torch.sum(int64 accum) = 705 GB/s (not bandwidth-bound; ignore).

### Run 3: light consumer (`touch`) vs `sum` on 50 / 25 SMs, 32 KB stages, GB/s (sum = repeat of run 2)

| grid | consumer | 4 | 6 | 7 (best A) | **8** | **9** | **10** | best B / best A |
|---|---|---|---|---|---|---|---|---|
| 50 | touch | 5213 | 6539 | 6929 | **8078** | **8467** | **8737** | **1.26x** |
| 50 | sum | 4368 | 5335 | 5195 | **6084** | **5910** | **5879** | 1.14x (vs 6 st.) |
| 25 | touch | 2739 | 3670 | 3569 | **4123** | **4413** | **4542** | **1.24x** (vs 6 st.) |
| 25 | sum | 2243 | 2725 | 2604 | **3053** | **2982** | **2998** | 1.12x (vs 6 st.) |

All correct; spread across repeats < 1.6%; `sum` rows reproduce run 2 within 0.5%.
With the light consumer, per-SM throughput keeps rising up to the 10-stage (321 KB) ring:
25 SMs x 10 stages = 182 GB/s per SM, which gives 320 KB / 182 GB/s, about 1.8 us of effective load
latency. This is the textbook latency-bound case where the oversized ring pays off. With the `sum`
consumer, the per-SM ceiling (~120 GB/s) is the 4-warp consumer itself (64 LDS + adds per thread per
32 KB), so extra stages stop helping after 8.

**Conclusion (B1).** The README claim "more stages keep more requests in flight" holds only when one SM
must sustain a large share of HBM bandwidth:

- All 200 SMs streaming (the usual one-CTA-per-SM GEMV): the chip saturates at ~9.6-9.8 TB/s with
  3-4 x 32 KB stages (96-128 KB in flight per SM, ~49 GB/s per SM). 8-10 stages (257-321 KB, only
  possible with `allow_oversized`) give **no gain** (within +-1%, e.g. 9716 GB/s at 4 stages vs 9634 at
  10). With 16 KB stages, depth beyond ~128 KB in flight slightly *loses* (9749 at 8 stages vs ~9300 at
  12-20 stages).
- Fewer streaming SMs (e.g. a kernel where only 50 or 25 SMs stream weights while others compute):
  32 KB x 8 stages (257 KB) beats the best <=227 KB ring (6-7 stages): 50 SMs 6096 vs 5334 GB/s
  (**+14%**); 25 SMs 3050 vs 2736 GB/s (**+11%**); 100 SMs 9678 vs 9842 (no gain, chip already
  saturated). With the `sum` consumer, going past 8 stages adds nothing, because the consumer caps
  each SM at ~120 GB/s. With a light consumer (run 3), 10 stages beat the best <=227 KB ring by
  **+24-26%** (50 SMs: 6929 -> 8737 GB/s; 25 SMs: 3670 -> 4542), and the gain is still growing at 10.
- The mode by itself is free: with the same <=227 KB ring, `allow_oversized` changes GB/s by < 1%
  (Run 1, A vs A+mode columns), so no measurable L1-loss penalty in this streaming kernel.
- Odd effect: power-of-two stage counts (8, 16) are consistently faster than 9-14 at 16 KB stages on
  50-100 SMs (e.g. 100 SMs: 8296 at 8, ~7200 at 9-14, 8544 at 16). Not explained; possibly
  ring-address / L2-slice interaction. Treat sub-10% differences between neighboring stage counts with care.

Caveats: single producer thread per CTA; int32 sum consumer (light ALU). Spread across the 5 timing
repeats is < 1% in every row (us_min..us_max in the raw JSON). Run 1 and Run 2 at 200 SMs / 32 KB
agree within 1%.

## B3: early release of A, `tcgen05.commit.sync_restrict::shared::read::mma::a` (`b2_commit_restrict_a.py`)

**What.** grid = 200 (1 CTA/SM), 128 threads. B (N x 64 f16) stays in smem. A streams through a
ring of `STAGES` slots of 16 KB (128 x 64 f16, four K=16 sub-tiles, SW32), TMA-loaded from a 1 MB
L2-resident pool (64 tiles, cycled; KT = 2048 k-tiles per CTA). The producer waits the slot's `empty`
mbarrier before refilling. Per k-tile the MMA thread issues 4 x `tcgen05.mma.kind::f16` (M=128, N, K=16)
into one accumulator and signals `empty` with either a plain `tcgen05.commit` (A: arrives at MMA
completion) or the `sync_restrict::shared::read::mma::a` commit (B: arrives once A has been read).
A final plain commit gates the epilogue in both. Only the release commit differs.
TIRx accepts the spelling as a raw `T.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.sync_restrict::shared::read::mma::a.shared::cluster.b64"]`.
Correctness: CTA 0 accumulator bit-exact vs reference in every row.

| N | stages | A: ns / k-tile | B: ns / k-tile | B speedup | A TFLOP/s | B TFLOP/s |
|---|---|---|---|---|---|---|
| 64 | 1 | 942.8 | 919.3 | 1.026x | 222.4 | 228.1 |
| 64 | 2 | 468.6 | 457.2 | 1.025x | 447.6 | 458.7 |
| 64 | 3 | 342.9 | 340.4 | 1.007x | 611.6 | 616.1 |
| 64 | 4 | 331.3 | 331.1 | 1.001x | 632.9 | 633.3 |
| 64 | 6 | 331.2 | 331.2 | 1.000x | 633.1 | 633.2 |
| 128 | 1 | 1017.5 | 936.1 | 1.087x | 412.2 | 448.1 |
| 128 | 2 | 486.4 | 466.0 | 1.044x | 862.3 | 900.1 |
| 128 | 3 | 352.2 | 344.6 | 1.022x | 1190.8 | 1217.2 |
| 128 | 4 | 334.3 | 334.4 | 1.000x | 1254.8 | 1254.2 |
| 128 | 6 | 334.6 | 334.8 | 0.999x | 1253.5 | 1252.8 |
| 256 | 1 | 1190.2 | 1041.1 | 1.143x | 704.8 | 805.7 |
| 256 | 2 | 565.9 | 492.6 | 1.149x | 1482.4 | 1702.8 |
| 256 | 3 | 401.4 | 364.1 | 1.102x | 2089.6 | 2303.7 |
| 256 | 4 | 339.0 | 339.7 | 0.998x | 2474.3 | 2469.5 |
| 256 | 6 | 338.0 | 338.1 | 1.000x | 2481.5 | 2481.3 |

Spread (us_min..us_max over 5 repeats) is < 0.6% in every row, much smaller than the 10-15% effects.
Run 2 (`--ns 64 128 256 --stages 1 2 3 4`) reproduces every ns/k-tile within 0.5%. For example, at N=256 with 2 stages,
A = 565.5 and B = 492.7 ns (1.148x); at N=256 with 3 stages, 403.2 vs 363.2 (1.110x).

**Conclusion (B3).** The README claim holds, in exactly the regime it predicts: the early-release
commit shortens the A-slot cycle by the time between "A read" and "MMA done".
- Gain grows with MMA duration after the A read (N): at 2 stages, N=64 +2.5%, N=128 +4.4%,
  N=256 **+14.9%** (566 -> 493 ns per k-tile, i.e. ~73 ns of MMA tail per refill no longer holds the slot).
  At 1 stage: +2.6% / +8.7% / +14.3%; at 3 stages: +0.7% / +2.2% / +10.2%.
- With >= 4 stages (64 KB of A in flight) the ring has enough slack and both variants hit the same
  floor (~331-339 ns per 16 KB k-tile per SM, the TMA/L2 refill rate, ~9.7 TB/s aggregate): **no gain**.
- So the feature lets a kernel reach the same throughput with fewer A stages (e.g. N=256: B with 3
  stages = 364 ns vs A needs 4 stages for 339 ns), freeing ~16 KB of smem per removed stage.

Caveats: A refill comes from L2 (short latency); with HBM-latency refills the relative gain at a fixed
stage count would be smaller. B is resident, so the restricted commit is safe here; if B also lived
in the ring slot, B's reads are not covered and a full commit would still be needed.

## B2: `collector::b` B reuse (`b2_collector_b.py`)

**What.** grid = 200 (1 CTA/SM), 128 threads. Each CTA TMA-loads R A sub-tiles (128 x 32 B of K, i.e.
K=16 f16 or K=32 e4m3) and one B tile (N x 32 B), 32B-swizzled, once. Then one thread issues
8192 MMAs: `for it: for r in 0..R-1: D[r mod NACC] += A_r * B^T` (NACC = min(R, 256/N) distinct TMEM
accumulators). A is read from smem (`ss`) or copied once into TMEM with `tcgen05.cp.128x256b` (`ts`).
Variant A: no collector qualifier. Variant B: `.collector::a::discard.collector::b::{fill | use | lastuse}`
(fill on r=0, lastuse on r=R-1; TIRx requires the explicit `collector::a` qualifier next to `collector::b`).
No global traffic in the timed loop. cyc/MMA = clock64 of the issuing thread (issue start -> commit
observed) / 8192, median over CTAs (max over CTAs is within 0.02 cycles). Values in {-1,0,1}, exact.
Where two numbers appear (`x/y`), they are the two runs (run 1 and run 2); speedup = A us / B us of the last run.

| kind | A src | N | reuse | A cyc/MMA | B cyc/MMA | A us | B us | B speedup | A TFLOP/s | B TFLOP/s | correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| f16 | ss | 32 | 1 | 45.67 | - | 248.474 | - | - | 864.3 | - | True |
| f16 | ss | 32 | 2 | 44.8 | 44.8 | 247.027 | 246.71 | 1.001x | 869.3 | 870.4 | True |
| f16 | ss | 32 | 4 | 44.84 | 44.84 | 252.515 | 252.458 | 1.000x | 850.4 | 850.6 | True |
| f16 | ss | 32 | 8 | 44.81 | 44.81 | 263.146 | 263.645 | 0.998x | 816.1 | 814.5 | True |
| f16 | ss | 64 | 1 | 48.05/48.05 | - | 262.774/262.112 | - | - | 1634.5/1638.6 | - | True |
| f16 | ss | 64 | 2 | 48.05/48.05 | 44.8/44.8 | 268.918/268.419 | 252.531/252.134 | 1.065x | 1597.1/1600.1 | 1700.8/1703.4 | True |
| f16 | ss | 64 | 4 | 48.05/48.05 | 44.84/44.84 | 280.086/280.045 | 263.926/263.914 | 1.061x | 1533.4/1533.7 | 1627.3/1627.4 | True |
| f16 | ss | 64 | 8 | 48.05/48.05 | 44.84/44.84 | 281.504/281.315 | 265.642/265.52 | 1.059x | 1525.7/1526.7 | 1616.8/1617.6 | True |
| f16 | ss | 96 | 1 | 56.05 | - | 308.95 | - | - | 2085.3 | - | True |
| f16 | ss | 96 | 2 | 56.05 | 48.05 | 318.934 | 277.779 | 1.148x | 2020.0 | 2319.3 | True |
| f16 | ss | 96 | 4 | 56.05 | 48.05 | 320.778 | 280.89 | 1.142x | 2008.4 | 2293.6 | True |
| f16 | ss | 96 | 8 | 56.05 | 48.05 | 323.008 | 278.637 | 1.159x | 1994.5 | 2312.1 | True |
| f16 | ss | 128 | 1 | 64.06/64.06 | - | 350.109/351.091 | - | - | 2453.5/2446.6 | - | True |
| f16 | ss | 128 | 2 | 64.05/64.05 | 64.04/64.04 | 362.25/361.76 | 361.187/360.819 | 1.003x | 2371.3/2374.5 | 2378.3/2380.7 | True |
| f16 | ss | 128 | 4 | 64.05/64.05 | 64.06/64.06 | 361.187/361.683 | 361.632/361.6 | 1.000x | 2378.3/2375.0 | 2375.3/2375.5 | True |
| f16 | ss | 128 | 8 | 64.05/64.05 | 64.06/64.06 | 362.352/362.333 | 362.355/362.061 | 1.001x | 2370.6/2370.7 | 2370.6/2372.5 | True |
| f16 | ss | 160 | 1 | 80.05 | - | 439.11 | - | - | 2445.3 | - | True |
| f16 | ss | 160 | 2 | 80.05 | 80.05 | 437.238 | 439.891 | 0.994x | 2455.7 | 2440.9 | True |
| f16 | ss | 160 | 4 | 80.05 | 80.05 | 439.168 | 437.712 | 1.003x | 2444.9 | 2453.1 | True |
| f16 | ss | 160 | 8 | 80.05 | 80.05 | 440.912 | 439.283 | 1.004x | 2435.3 | 2444.3 | True |
| f16 | ss | 256 | 1 | 128.06 | - | 696.189 | - | - | 2467.7 | - | True |
| f16 | ss | 256 | 2 | 128.06 | 128.06 | 691.248 | 695.955 | 0.993x | 2485.3 | 2468.5 | True |
| f16 | ss | 256 | 4 | 128.06 | 128.06 | 692.093 | 691.59 | 1.001x | 2482.3 | 2484.1 | True |
| f16 | ss | 256 | 8 | 128.06 | 128.06 | 692.237 | 694.55 | 0.997x | 2481.8 | 2473.5 | True |
| f16 | ts | 64 | 1 | 45.64 | - | 250.509 | - | - | 1714.5 | - | True |
| f16 | ts | 64 | 2 | 45.67 | 45.67 | 257.149 | 256.694 | 1.002x | 1670.2 | 1673.2 | True |
| f16 | ts | 64 | 4 | 45.64 | 45.64 | 268.125 | 268.074 | 1.000x | 1601.9 | 1602.2 | True |
| f16 | ts | 64 | 8 | 44.83 | 44.83 | 265.619 | 265.488 | 1.000x | 1617.0 | 1617.8 | True |
| f16 | ts | 128 | 1 | 64.05 | - | 349.677 | - | - | 2456.5 | - | True |
| f16 | ts | 128 | 2 | 64.05 | 64.05 | 360.678 | 361.034 | 0.999x | 2381.6 | 2379.3 | True |
| f16 | ts | 128 | 4 | 64.05 | 64.05 | 361.651 | 361.805 | 1.000x | 2375.2 | 2374.2 | True |
| f16 | ts | 128 | 8 | 64.05 | 64.05 | 362.662 | 362.666 | 1.000x | 2368.6 | 2368.6 | True |
| f16 | ts | 256 | 1 | 128.05 | - | 690.371 | - | - | 2488.5 | - | True |
| f16 | ts | 256 | 2 | 128.05 | 128.05 | 690.733 | 691.046 | 1.000x | 2487.2 | 2486.1 | True |
| f16 | ts | 256 | 4 | 128.05 | 128.05 | 695.123 | 691.034 | 1.006x | 2471.5 | 2486.1 | True |
| f16 | ts | 256 | 8 | 128.06 | 128.06 | 693.392 | 693.046 | 1.000x | 2477.7 | 2478.9 | True |
| f8f6f4 | ss | 32 | 1 | 45.67 | - | 247.264 | - | - | 1737.0 | - | True |
| f8f6f4 | ss | 32 | 2 | 44.8 | 44.8 | 248.07 | 248.182 | 1.000x | 1731.4 | 1730.6 | True |
| f8f6f4 | ss | 32 | 4 | 44.84 | 44.84 | 254.006 | 254.173 | 0.999x | 1690.9 | 1689.8 | True |
| f8f6f4 | ss | 32 | 8 | 44.81 | 44.81 | 266.035 | 265.997 | 1.000x | 1614.4 | 1614.7 | True |
| f8f6f4 | ss | 64 | 1 | 48.05/48.05 | - | 264.646/264.141 | - | - | 3245.8/3252.0 | - | True |
| f8f6f4 | ss | 64 | 2 | 48.05/48.05 | 44.8/44.8 | 269.619/270.122 | 253.235/254.883 | 1.060x | 3186.0/3180.0 | 3392.1/3370.1 | True |
| f8f6f4 | ss | 64 | 4 | 48.05/48.05 | 44.84/44.84 | 282.397/282.768 | 266.877/266.058 | 1.063x | 3041.8/3037.8 | 3218.7/3228.6 | True |
| f8f6f4 | ss | 64 | 8 | 48.05/48.05 | 44.84/44.84 | 284.096/283.789 | 268.237/268.288 | 1.058x | 3023.6/3026.9 | 3202.4/3201.8 | True |
| f8f6f4 | ss | 96 | 1 | 56.05 | - | 311.299 | - | - | 4139.1 | - | True |
| f8f6f4 | ss | 96 | 2 | 56.05 | 48.05 | 322.064 | 281.462 | 1.144x | 4000.7 | 4577.8 | True |
| f8f6f4 | ss | 96 | 4 | 56.05 | 48.05 | 323.875 | 280.765 | 1.154x | 3978.4 | 4589.2 | True |
| f8f6f4 | ss | 96 | 8 | 56.05 | 48.05 | 322.778 | 281.315 | 1.147x | 3991.9 | 4580.2 | True |
| f8f6f4 | ss | 128 | 1 | 64.06/64.06 | - | 353.613/353.709 | - | - | 4858.4/4857.1 | - | True |
| f8f6f4 | ss | 128 | 2 | 64.05/64.05 | 64.04/64.04 | 364.79/364.736 | 364.531/364.477 | 1.001x | 4709.5/4710.2 | 4712.9/4713.6 | True |
| f8f6f4 | ss | 128 | 4 | 64.05/64.05 | 64.06/64.06 | 364.902/365.158 | 365.341/364.992 | 1.000x | 4708.1/4704.8 | 4702.4/4706.9 | True |
| f8f6f4 | ss | 128 | 8 | 64.05/64.05 | 64.06/64.06 | 366.442/365.862 | 366.621/366.099 | 0.999x | 4688.3/4695.7 | 4686.0/4692.7 | True |
| f8f6f4 | ss | 160 | 1 | 80.05 | - | 444.576 | - | - | 4830.4 | - | True |
| f8f6f4 | ss | 160 | 2 | 80.05 | 80.05 | 441.696 | 444.445 | 0.994x | 4861.9 | 4831.8 | True |
| f8f6f4 | ss | 160 | 4 | 80.05 | 80.05 | 443.293 | 442.4 | 1.002x | 4844.4 | 4854.2 | True |
| f8f6f4 | ss | 160 | 8 | 80.05 | 80.05 | 445.245 | 443.68 | 1.004x | 4823.2 | 4840.2 | True |
| f8f6f4 | ss | 256 | 1 | 128.06 | - | 698.317 | - | - | 4920.4 | - | True |
| f8f6f4 | ss | 256 | 2 | 128.06 | 128.06 | 698.483 | 700.915 | 0.997x | 4919.2 | 4902.1 | True |
| f8f6f4 | ss | 256 | 4 | 128.06 | 128.06 | 699.45 | 698.48 | 1.001x | 4912.4 | 4919.2 | True |
| f8f6f4 | ss | 256 | 8 | 128.06 | 128.06 | 699.763 | 699.411 | 1.001x | 4910.2 | 4912.7 | True |

**Reading the numbers.** The MMA pipe has three ceilings here: math (f16: N/2 cycles per M=128 K=16
MMA = 4096 MAC/clk/SM; e4m3 K=32 also N/2 cycles = 8192 MAC/clk), a fixed per-MMA floor of ~45 cycles
for small N, and smem operand reads at **128 B/clk/SM**: an `ss` MMA reads 4 KB of A + N*32 B of B.
- N=64: (4 KB + 2 KB) / 48.05 cyc = 128 B/clk -> smem-bound. Collector removes the B read: 44.8 cyc
  (the ~45-cycle floor; `ts` A also gives 44.8-45.6). **+6% (both f16 and e4m3), reuse 2..8 alike.**
- N=96: (4 KB + 3 KB) / 56.05 cyc = 128 B/clk -> smem-bound; with collector 48.05 cyc = the math
  bound (96/2). **+14-16%** (f16 2020 -> 2319 TFLOP/s, e4m3 4001 -> 4578 TFLOP/s).
- N=128: 8 KB / 64 cyc = 128 B/clk = also the math bound, so both ceilings coincide: **no gain**.
- N >= 160 (math-bound, smem demand < 128 B/clk), N=32 (per-MMA floor), and every `ts` row
  (A from TMEM, only B read from smem, never smem-bound): **no gain** (all within +-0.7%).

**Conclusion (B2).** The README claim is confirmed, with a narrow window: `collector::b` helps only
when the MMA is smem-read-bound, which for M=128 cta_group::1 means `ss` operands with
64 <= N < 128 (A+B bytes per MMA above 128 B x N/2 cycles). Gain = up to the math bound (+6% at N=64,
+15% at N=96). Reuse count beyond 2 adds nothing (the saving is per reusing MMA, and the per-MMA floor
does not move). The README's "if A also comes from TMEM the reusing MMAs make no smem reads at all" is
true but buys nothing in our `ts` runs, because a TMEM-A MMA is not smem-bound to begin with.
Low-precision kinds do not widen the window: e4m3 K=32 has the same bytes and the same cycles per
MMA as f16 K=16 (it is twice the FLOPs), so the same N range benefits.

Caveats: only M=128, cta_group::1, 32B swizzle, K-major. Larger swizzles or `cta_group::2` (B split
across 2 SMs) change bytes per MMA and would move the window. Run-to-run difference < 0.5%.

## B5 (partial): `kind::ti16` throughput; the int8-slice baseline cannot run on SM107

`b2_collector_b.py --kinds ti16 i8 f16 --asrc ss --ns 64 128 256 --reuse 1 2` (same kernel as B2;
ti16 operands are S1Z4M11 with K=16 per MMA, S32 accumulate; result compared bit-exactly as int32).

| kind | N | cyc/MMA (reuse 1) | dense TOP/s (200 SMs) | correct |
|---|---|---|---|---|
| ti16 | 64 | 48.05 | 1636 | yes |
| ti16 | 128 | 64.06 | 2454 | yes |
| ti16 | 256 | 128.06 | 2482 | yes |
| f16 (same run) | 64 | 48.05 | 1635 | yes |
| i8 | 64/128/256 | **compile/launch fails** | - | - |

- `kind::ti16` runs at exactly the f16 rate (same 32 bytes of K per row, K=16, 4096 MAC/clk/SM at
  N >= 128) and also accepts `collector::b` (+6.6% at N=64, same as f16).
- The SM100-style emulation baseline (12-bit x 12-bit as 4, or 12 x 8 bit as 2, `kind::i8` MMAs plus
  shift-add) **cannot be built for sm_107a**: TIRx emits it (and the local NVRTC accepts it), but in the
  CUDA 13.5 container every `kind::i8` variant fails at compile/load with an empty `RuntimeError`, consistent with PTX ISA
  9.5 listing `kind::i8` only for sm_100a / sm_101a / sm_110a (no family support). TIRx additionally
  rejects `collector::b` on `kind::i8`. So on Rubin ti16 is not an optimization over an int8 path; it is
  the only exact >8-bit integer tensor-core path. For reference, on an SM100 part with i8 at 2x the
  f16 MAC rate, a 4-slice 12x12 emulation would need 2x the ti16 MMA time (+ recombination), a 2-slice
  12x8 emulation about the same time as ti16; this is arithmetic, not measured here.

## B4: `decompress::lut::b` vs FP8 weights pre-expanded (`b2_lut_b.py`)

**What.** Decode-style weight-streaming GEMM, y[128, 51200] = act[128, 20480] @ W[51200, 20480]^T,
one CTA per SM (200), 256 output channels per CTA, a STAGES-deep TMA ring (64B swizzle); each k-tile
(K=128) brings the activation tile (16 KB, L2-resident, shared by all CTAs) plus the CTA's weight tile.
One thread issues MMAs, `tcgen05.commit` frees the slot. Weights come from HBM (1000 MB FP8 or 500 MB packed).
- A1 (SM100 way): W as E4M3 (codebook values pre-expanded), 32 KB per k-tile, 4 x `kind::f8f6f4` K=32 MMAs
  (descriptor start +32 B inside the 64 B swizzle row).
- A2: same FP8 data with the SM107 dense K=64 f8f6f4 shape (idesc bit 29), 2 MMAs per k-tile. Added
  because LUT-B MMAs are K=64, so A2 isolates the decompression from the K=64 instruction shape.
- B (SM107): W as packed 3-bit indices (48 B + 16 B pad per 128 K, the layout of
  kernels/g2_lut_b_spcompress.py), 16 KB per k-tile, 2 x `kind::f8f6f4.decompress::lut::b` (bit 53 picks
  the 24-byte segment), codebook (8 E4M3 per 8 output channels) in TMEM.
Same math; outputs compared bit-exactly against a float64 reference (all CTAs).

| run | stages | variant | smem KB | weight MB | us (min..max) | weight GB/s | FP8-equiv GB/s | TFLOP/s | correct |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 2 | A1_fp8_k32_sm100 | - | 1000 | 211.149 (211.056..216.752) | 4966.0 | 4966.0 | 1271.3 | True |
| 2 | 2 | A2_fp8_k64_sm107 | - | 1000 | 203.03 (202.243..205.392) | 5164.6 | 5164.6 | 1322.1 | True |
| 2 | 2 | B_lut3bit_k64 | - | 500 | 178.483 (177.891..180.986) | 2937.5 | 5874.9 | 1504.0 | True |
| 2 | 3 | A1_fp8_k32_sm100 | - | 1000 | 180.656 (180.397..182.24) | 5804.3 | 5804.3 | 1485.9 | True |
| 2 | 3 | A2_fp8_k64_sm107 | - | 1000 | 178.861 (178.029..181.936) | 5862.5 | 5862.5 | 1500.8 | True |
| 2 | 3 | B_lut3bit_k64 | - | 500 | 133.472 (132.726..135.04) | 3928.1 | 7856.1 | 2011.2 | True |
| 2 | 4 | A1_fp8_k32_sm100 | - | 1000 | 170.682 (169.446..172.611) | 6143.4 | 6143.4 | 1572.7 | True |
| 2 | 4 | A2_fp8_k64_sm107 | - | 1000 | 164.771 (164.39..166.87) | 6363.8 | 6363.8 | 1629.1 | True |
| 2 | 4 | B_lut3bit_k64 | - | 500 | 126.224 (125.888..129.437) | 4153.6 | 8307.3 | 2126.7 | True |
| 3 | 4 | A1_fp8_k32_sm100 | 196 | 1000 | 170.874 (170.294..171.373) | 6136.5 | 6136.5 | 1571.0 | True |
| 3 | 4 | A2_fp8_k64_sm107 | 196 | 1000 | 165.258 (164.394..167.648) | 6345.1 | 6345.1 | 1624.3 | True |
| 3 | 4 | B_lut3bit_k64 | 132 | 500 | 126.314 (126.096..128.406) | 4150.7 | 8301.3 | 2125.1 | True |
| 3 | 5 | A1_fp8_k32_sm100 | 244 | 1000 | 167.325 (166.835..170.17) | 6266.7 | 6266.7 | 1604.3 | True |
| 3 | 5 | A2_fp8_k64_sm107 | 244 | 1000 | 168.106 (167.389..197.597) | 6237.6 | 6237.6 | 1596.8 | True |
| 3 | 5 | B_lut3bit_k64 | 164 | 500 | 116.714 (116.07..118.688) | 4492.1 | 8984.1 | 2299.9 | True |
| 3 | 6 | A1_fp8_k32_sm100 | 292 | 1000 | 167.274 (167.094..170.602) | 6268.6 | 6268.6 | 1604.8 | False |
| 3 | 6 | A2_fp8_k64_sm107 | 292 | 1000 | 166.979 (165.936..171.334) | 6279.7 | 6279.7 | 1607.6 | False |
| 3 | 6 | B_lut3bit_k64 | 196 | 500 | 115.574 (114.877..117.587) | 4536.4 | 9072.8 | 2322.6 | True |
| 3 | 8 | A1_fp8_k32_sm100 | - | - | RuntimeError: } | | | | |
| 3 | 8 | A2_fp8_k64_sm107 | - | - | RuntimeError: } | | | | |
| 3 | 8 | B_lut3bit_k64 | 260 | 500 | 112.352 (111.731..113.683) | 4666.5 | 9333.0 | 2389.2 | False |

Rows with smem >= 256 KB (FP8 6 stages = 292 KB, LUT 8 stages = 260 KB) are **wrong**. That is expected: the
operands above 256 KB need the SM107 15-bit descriptor start field, and `encode_matrix_descriptor` writes
only 14 bits (STATUS S4/S5). Their times are shown only as a rough indication. FP8 with 8 stages (388 KB)
exceeds 327 KB and the launch is rejected. "weight GB/s" = HBM weight bytes / time; "FP8-equiv" = 1000 MB / time.

**Conclusion (B4).** The claim holds. LUT-B is the fastest variant at every stage count:
- Same ring depth (4 stages): 170.7 us (A1) / 164.8 us (A2) -> 126.2 us (B): **1.35x vs SM100 FP8, 1.31x vs
  FP8 K=64**. The K=64 shape alone (A2 vs A1) is worth only 1-4%; the rest comes from the bytes.
- Same smem budget (~196 KB: FP8 4 stages vs LUT 6 stages): 170.9 -> 115.6 us, **1.48x**. Deepening the
  FP8 ring further does not help: 5 stages = 167.3 us, already flat.
- The gain is ~1.5x, not 2x (500 vs 1000 MB) and not the README's "8/3x". The reasons:
  (1) The stored layout pads 48 B of indices to a 64 B row, so the bytes shrink 2x, not 8/3x.
  (2) Each k-tile also streams the 16 KB activation tile, from L2. Total TMA ingest per k-tile
  drops from 48 KB to 32 KB, which is 1.5x. Both variants sit at the same aggregate ingest ceiling of
  ~9.1-9.4 TB/s, which matches the ~9.7 TB/s seen in B1/B3. With ~1.5x fewer bytes, ~1.5x is what
  remains. A kernel that keeps the activations resident (small M, the whole activation fits in smem)
  would approach the full 2x.
- Also no dequantization pass: B issues the same number of MMAs as A2 and nothing else.

Caveats: weight pattern is a 256 x 8-k-tile block tiled over HBM (contents repeat, addresses are distinct,
so this does not change DRAM traffic). M=128 only (M=64 would halve activation bytes).
