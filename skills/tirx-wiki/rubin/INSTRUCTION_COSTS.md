# Rubin (SM107) instruction costs

These are measured costs of each Rubin instruction, each placed next to the best SM100 instruction sequence
that does the same job. All numbers are in **SM cycles** on VR200 (an engineering sample: 200 SMs,
112 MiB L2). Feature semantics and TIRx spellings are in [README.md](README.md). The raw sweeps, SASS listings
and scripts are in [bench/raw/](bench/raw/) and [bench/](bench/).

How the numbers were taken:
- **Latency** is one thread running a dependent chain. **Throughput** is independent chains at saturation,
  in ops per clock per SM.
- Every row was timed by both `clock64` and IKET in the same launch. They agree within 1%.
- The SM clock is about 1.71 GHz, and drops to about 1.56 GHz under sustained MMA load. Convert cycles to time
  with the clock your kernel actually runs at.

## Machine parameters

| Parameter | Value |
|---|---|
| `tcgen05.mma` issue, one thread | 1 MMA per ~45 cyc at best |
| f16/ti16 MMA math, M=128 | N/2 cyc per K=16 MMA |
| Shared-memory operand read by MMA | 128 B/clk/SM |
| Single MMA latency (issue → commit observed) | 180–280 cyc |
| TMA issue (thread blocked) | ~47 cyc per `cp.async.bulk.tensor` |
| TMA small-tile completion | ~330 cyc from L2; 700–1150 cyc from HBM |
| TMA bandwidth of one SM (rest of the chip idle) | ~114 B/clk from L2; ~93 B/clk from HBM (needs ≥64–128 KB in flight) |
| Dependent global load | L1 37–39, L2 ~290, HBM ~940 cyc |
| TMEM alloc / dealloc | ~245 / ~257 cyc, regardless of column count |
| `clock64` read | 1 cyc (`CS2R SR_CLOCKLO`) |

## Tensor core

| Rubin | SM100 equivalent | Rubin | SM100 | Conclusion |
|---|---|---|---|---|
| `collector::b` (f16, M=128, A and B in smem, B reused by 4 MMAs) | plain MMA | N=64: 44.5, N=96: 48.0, N=128: 64, N=256: 128 cyc/MMA | 48.0, 56.0, 64, 128 | Cuts smem B reads by (R−1)/R. Gains only when the smem read is the limit, i.e. 64 ≤ N < 128 with A in smem. No effect when A is in TMEM or on latency |
| `decompress::lut::b` K=64 | `f8f6f4` K=32; dense K=64 | per K element at N=64/128/256: **1.38 / 1.75 / 2.5** cyc | K=32: 1.5 / 2.0 / 4.0; dense K=64: 1.5 / 2.0 / 3.0 | Fastest FP8 form at every N. Reads 41–58% of dense-K64 smem bytes, and weights in HBM are 3-bit |
| dense `f8f6f4` K=64 | K=32 | 64 + 0.5·N cyc per MMA (smem-read bound) | max(45, N/2, bytes/128) | Faster per K only at N=256 |
| `kind::ti16` | — (`kind::i8` does not exist on sm_107) | identical to f16 in cyc/MMA and latency | — | 12-bit integer GEMM at f16 cost, exact in S32 |
| `commit.sync_restrict::shared::read::mma::a` | plain `tcgen05.commit` | A slot freed earlier by ~0 / ~40 / ~290 cyc at N=64/128/256 (≥4 MMAs in flight) | — | Issue it **before** the plain commit; commits complete in issue order. Useful at large N with a short A ring |
| TMEM 576 columns `.exclusive` | 512 columns | alloc 248 / dealloc 255 | 248 / 255 | Same cost; the extra columns are free |

## ALU

| Rubin | SM100 equivalent | Latency Rubin / SM100 | Throughput Rubin / SM100 | SASS ops | Pipe | Conclusion |
|---|---|---|---|---|---|---|
| bf16x2 `fma.f32x2` mixed + `add.rz.bf16x2.f32x2` | unpack + FFMA2 + FADD2 + F2FP pack | 8.4 / 19.3 | 31.6 / 19.7 words | 2 / 5 | FMA | 2.3× shorter chain, 1.6× rate |
| `add.sat` / `max` / `min` / `set.eq` `.s8x4` | `__vaddss4`, SWAR, `__vmins4`, `__vcmpeq4` | 5.3 / 18–27 | **122** / 8–21 | 1 / 4–14 | own integer pipe, separate from LOP3 and FMA | 6–15× rate |
| `cvt.scaled::n1::ue8m0` → e4m3x2/e2m1x2 | 2× FMUL + cvt | 14.4 / 20.8 | 16 / 16 (F2FP-bound) | F2FP / 2 FMUL + F2FP | F2FP | Lower latency and 2 fewer FMA-pipe ops; same rate |
| `sin/cos.approx.2pi` | FMUL + `sin.approx` | 18.1 / 26.1 | 16 / 16 (MUFU-bound) | 1 / 3 | MUFU (shared with ex2) | Lower latency only |
| `cvt.rz.satfinite.ue5m3x2.f32` | cvt f16x2 + shift/merge | 20.8 / 28.8 | 9.1 / 6.4 | F2FP / 4 | F2FP | ue5m3 exponent bias is 15 |
| `cvt.{f16x2,bf16x2}.ue5m3x2` | integer expand | 8.4 / 20.3 | 32 (f16), 16 (bf16) / 21.3 | 1 / 4–5 | F2FP | |

## Data movement

| Rubin | SM100 equivalent | Rubin | SM100 | Conclusion |
|---|---|---|---|---|
| TMA `.override::global_address` | device rewrite: `tensormap.replace` + `cp_fenceproxy` + `fence.proxy.tensormap` acquire | issue 50–60, complete ~366; back-to-back 53/load (+20 cyc latency with `override::global_dim_stride`) | issue ~860, complete ~1770; back-to-back ~900/load (acquire alone ~750) | Retargeting a TMA costs about the same as a plain TMA |
| (same) | per-group descriptor in global memory | — | warm: same as plain; cold first use: +580 cyc, back-to-back 135/load | Override wins only when descriptors would be cold |
| `.multicast::cluster::32b` | 16-bit mask multicast | issue 51; arrives ~10 cyc after a local load | identical | Needed only for clusters above 16 (device max 28 non-portable; TIRx can't set it, STATUS S17) |
| `mbarrier.arrive.release.cluster...multicast::cluster::32b` | fence + 8 `mapa` remote arrives | issue 253, round trip 776 | 292 / 817 | ~40 cyc saved per stage release. 8 separate `.release` arrives cost 2514 |
| `.relaxed` multicast arrive | 8 relaxed `mapa` arrives | issue 12, round trip 535 | 48 / 573 | |
| `ld.global.proxy::readonly`, warp-uniform address | `ld.global` / `ld.global.nc` | L1 18, L2 276, HBM 916 (`LDCU`) | 37–39 / 291 / 943 | Faster only with a warp-uniform address. A per-thread address compiles to the plain `LDG` |
| `prefetch.global.L1::32B.valid_addr` | `prefetch.global.L1` | fills L1 (`LDG.E.U8`); a load ≥400 cyc (L2 source) or ≥1200 cyc (HBM) later hits L1; issue 5 | `CCTL.E.PF1` never yields an L1 hit, only L2 | The new form actually prefetches into L1 |
| `.L2::cache_hint` evict_first/last; `applypriority` | — | +0 cyc on the load; applypriority 4 cyc/line; `createpolicy` 19 once | — | Negligible instruction cost |
| `tensormap.replace .alloc_*` / `tensormap.query.alloc_class` | — | 1–35 / 78 cyc | — | TMA through a large-class descriptor measured 770 vs 609 cyc: not explained, re-check |

## Synchronization

| Rubin | SM100 equivalent | Rubin | SM100 | Conclusion |
|---|---|---|---|---|
| `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` | `fence.proxy.async.shared::cta`; full `fence.proxy.async` | ~0 cyc, no SASS; **56** with bulk stores in flight | 7 (0 with stores in flight); full: 124 | Only beats the full fence. Not cheaper than the CTA fence, and costs more when bulk stores are pending |
| `...sync_restrict::shared::cta.cluster` | `fence.proxy.async.shared::cta` | same SASS, 7 cyc | 7 | Same thing |
| `fence.proxy.alias.acquire.sys` | `fence.proxy.alias` | **4** | 1782 | Big saving on the acquire side |
| `fence.proxy.alias.release.sys` | `fence.proxy.alias` | 1723 | 1782 | Almost no saving |
| alias read-release | `fence.proxy.alias` | ~1, no SASS | 1782 | |
| `cp.async.bulk.wait_group.sync_restrict::proxy::async` | `wait_group.read` | same SASS (`DEPBAR.LE SB0`), same time | plain `wait_group` +1 | No difference, also not for a following smem write or TMA |
| validity report on `cp.async.bulk` (hardware Lamport) | software Lamport poll (`ld.relaxed.v4` + compare) | copy +0 cyc; poll ~280; report read 46.5 (0 if folded into try_wait) | poll ~555 (≤1 KB, full warp), 1023 at 4 KB | Half the cost per poll |

## Placement

| Rubin | SM100 equivalent | Rubin | SM100 | Conclusion |
|---|---|---|---|---|
| memory localized to the CTA's own locality domain | default `cudaMalloc` | dependent HBM load 766 | default 947; other domain 1179; L2 hit 298 for all | ~180 cyc lower HBM latency, only if the CTA runs in that domain (2 domains × 94 SMs + 12 supplemental, interleaved by SM pair) |
| read `%locality_domain_id` | — | ~62 cyc (`S2R SR_VIRTID`) | — | Read it once per CTA |

## Caveats

- Code around the timer changes the result; the timer itself does not.
  - Reading the clock between the phases of a poll serialized it: about 470 cyc instead of 279.
  - The same alias fence costs 2085 in an nvcc build and 1782 in a TIRx/NVRTC build.
  - Compare rows only within one build.
- A plain `ld/st.shared` in a timed baseline can be removed by the compiler. Use `.volatile` or `asm volatile`.
- Some ops run slower in TIRx-generated code than in raw CUDA (LOP3 5.6 vs 4.3 cyc, L1 load 39 vs 37). Not investigated.
- IKET notes:
  - It needs `nvidia-cutlass-dsl` ≥ 4.8 on sm_107; 4.7 fails with `getPreloadingModuleData failed for sm107`.
  - Range names are limited to 32 bytes.
  - `range_start` tokens fail the `LowerIket` pass; `range_push`/`range_pop` work.
  - Many kernels in one process can abort; run them in batches.
- Not measured:
  - real SM100 hardware (all SM100 sequences ran on VR200);
  - `kind::i8`;
  - `cta_group::2`;
  - `.pzo`;
  - scaled-cvt throughput without the dependency link;
  - the per-iteration cost of `try_wait` (completion latencies carry ~60 cyc of poll bias, noted in the raw files).
