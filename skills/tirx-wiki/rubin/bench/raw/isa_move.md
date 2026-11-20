# Instruction-level costs: data movement on VR200 (SM107), agent "move"

All numbers are SM cycles from `%clock64` (SM clock max 1728 MHz); the key rows are repeated with IKET
(in-kernel event tracing, %globaltimer ns) next to clock64 in the last section, measured by one thread (lane 0 of
a warp) on GPU index 2 of job 3292220. Each benchmark is a standalone CUDA C++ program with
`asm volatile` PTX in the timed region (`bench/isa_move_util.py` compiles it with nvcc 13.5,
`-gencode arch=compute_107a,code=sm_107a`, prints JSON lines and the SASS of the timed kernels).
"median / min / p90" are over the trials of one run; every benchmark ran twice ("rep0 / rep1")
and the medians agree to within the stated spread. `clock64` back-to-back overhead is 1 cycle
(measured in every kernel), so it is not subtracted.

## 1. TMA retargeting: `.override::global_address` vs the SM100 ways (bench/isa_move_tma.py)

What / how: a 2 KB tile (box 32 x 16 fp32, L2-resident: every tile is loaded once before timing)
is TMA-loaded into shared memory by lane 0; one mbarrier with expect_tx. Per trial we read clock
before the op (t0), after the op is issued (t1) and after `mbarrier.try_wait.parity` returns (t2).
*issue* = t1 - t0 (for the SM100 retarget: the whole replace + cp_fenceproxy + acquire + TMA sequence),
*complete* = t2 - t0 (issue -> phase flip observed), *b2b* = 16 loads issued back to back into 16
buffers, interval = issue span / 16 and the time until all 32 KB landed. 64 trials (+8 b2b rounds)
after a warm pass. All variants verified: the 16 buffers hold the expected tile values (bad = 0).

Variants: `plain` = by-value `__grid_constant__` descriptor; `ovr_addr` = same descriptor plus
`.override::global_address` (new base each load); `ovr_dims` = `.override::global_address.override::global_dim_stride`
(base, dims {31,15} stored as size-1, stride 128 B in 16 B units); `gdesc_warm` = descriptor in global
memory, 8 descriptors reused; `gdesc_cold` = descriptor in global memory never touched by the SM before
(written by cudaMemcpy, so probably L2-resident but not in the SM's descriptor cache); `retarget` = SM100
device-side rewrite: lane 0 `tensormap.replace.tile.global_address` on a smem image, warp
`tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned` to a global slot,
lane 0 `fence.proxy.tensormap::generic.acquire.gpu [slot], 128`, TMA through the slot; `retarget2` also
replaces `global_dim` (the SM100 equivalent of `ovr_dims`).

| instruction (Rubin) vs best SM100 sequence | SASS | issue (cyc) med / min | complete: issue -> flip (cyc) rep0 / rep1 (min) | b2b interval (cyc/issue), 16 x 2 KB all landed (cyc) | notes |
|---|---|---|---|---|---|
| plain TMA, by-value descriptor (reference) | `UTMALDG.2D` | 50 / 50 | 356 / 354 (316) | 50.1; 1082 | |
| **`.override::global_address`** | `UTMALDG.2D.TENSOR_GADDR [..], [..], UR` | 60 / 51 | 367 / 366 (326) | 53.1; 1130 | +3 cyc/issue, +11 cyc latency vs plain |
| **`.override::global_address.override::global_dim_stride`** | `UTMALDG.2D.TENSOR_GADDR.TENSOR_STRIDE_SIZE_MAX256` | 101 / 54 (bimodal 54 / ~101-122) | 375 / 374 (329) | 52.1; 1111 | +2 cyc/issue b2b, +19 cyc latency; isolated issue sometimes ~50 cyc more (operand setup) |
| global descriptor `&descs[g]`, warm | `UTMALDG.2D` | 48 / 48 | 353 / 354 (314) | 50.5; 1081 | same as by-value once cached |
| global descriptor, cold (first use by this SM) | `UTMALDG.2D` | 50 / 48 | 935 / 938 (580) | 135; 2156 issue span, 3040 landed | issue does not stall; the descriptor fetch adds ~580 cyc to completion and limits b2b to ~135 cyc/load |
| SM100 retarget (replace addr + cp_fenceproxy + acquire + TMA) | replace = 2x `STS`; cp_fenceproxy = `LDS` + `ATOMG.E.EXCH.STRONG.GPU` per lane (32 x 4 B); acquire = `DEPBAR` + `CCTL.E.C.LDCU.IV.DEEP` + `UTMACCTL.IV` + `UTMACMDFLUSH`; then `UTMALDG.2D` | 866 / 857 (replace 39, cp_fenceproxy 29, **acquire 750**) | 1771 / 1770 (1725) | 899; 15260 | the acquire waits for the 32 atomics to reach L2 and invalidates the descriptor caches |
| SM100 retarget2 (replace addr + dim) | as above, 3x `STS` | 904 / 855 (replace 82, cp 29, acquire 749) | 1800 / 1803 (1725) | 903; 15339 | |

**Second build (same trial code; b2b section rewritten as a runtime loop over N = 1, 2, 4, 8, 16 issues,
not unrolled; two runs, identical to +-3 cyc).** Total cycles from the first issue to the end of the
N-th issue / to the flip (single clock64 pair around the whole burst; "poll" = cycles per
`mbarrier.try_wait` iteration while waiting for the N = 16 burst, i.e. the resolution of the
completion numbers):

| variant | issue span N=1/2/4/8/16 | flip N=1/2/4/8/16 | per extra issue (span / flip) | poll period | single-trial issue / complete (this build) |
|---|---|---|---|---|---|
| plain | 157 / 251 / 439 / 815 / 1567 | 432 / 528 / 715 / 1095 / 1848 | 94 / 94 | 273 | 59 / 370 |
| ovr_addr | 160 / 305 / 595 / 1175 / 2335 | 426 / 569 / 863 / 1440 / 2600 | 145 / 145 | 257 | 60 / 366 |
| ovr_dims | 160 / 305 / 595 / 1175 / 2335 | 425 / 569 / 859 / 1441 / 2603 | 145 / 145 | 257 | 100 / 379 |
| gdesc_warm | 154 / 245 / 427 / 791 / 1519 | 436 / 527 / 705 / 1072 / 1800 | 91 / 91 | 275 | 50 / 360 |
| gdesc_cold | 163 / 263 / 463 / 863 / 1663 | 1040 / 1058 / 1645 / 1750 / 3008 | 100 / 129 | 1016 | 50 / 935 |
| retarget | 673 / 1315 / 2594 / 5140 / 9953 | 1208 / 1860 / 3126 / 5683 / 10460 | 618 / 617 | 504 | 547 / 1126 (acquire **429**) |
| retarget2 | 672 / 1314 / 2592 / 5143 / 9955 | 1209 / 1861 / 3125 / 5685 / 10463 | 618 / 617 | 502 | 586 / 1161 (acquire 429) |

Disagreements between the two builds, not resolved (report both):
- Back-to-back interval: 50-53 cyc/issue for every TMA form when the 16 issues are unrolled with
  compile-time buffer addresses (first build), but 91-100 (plain / global descriptor) and 145 (both
  override forms) in the runtime loop. The extra cycles are the per-issue address arithmetic in uniform
  registers that the loop adds; the override forms carry a 64-bit address plus (ovr_dims) packed dims, so
  their per-issue setup is ~50 cycles larger. The TMA unit itself accepts a load every ~50 cycles from one thread in
  either form; whether override costs 3 or 50 cycles per issue depends on how the address is formed.
- `fence.proxy.tensormap::generic.acquire.gpu`: 750 cyc (first build) vs 429 (second build) with
  identical trial code. Its SASS starts with `DEPBAR {5,4,3,2,1,0}` (wait for all of the thread's
  outstanding memory operations) before the descriptor-cache invalidation, so its cost includes
  whatever is still in flight (here the 32 `ATOMG` of `cp_fenceproxy` and the previous trial's result
  stores), not a fixed number. Range: 430-750 cycles.

Timer: clock64 only (`CS2R R, SR_CLOCKLO`, 64-bit; two back-to-back reads = 1 cycle, measured in every
kernel above). IKET numbers for the key rows are in the IKET section at the end of this file.

What this means for a kernel: switching a TMA to a new base address (and shape) with `.override::*` costs
~3 issue cycles and ~10-20 cycles of latency over a plain TMA, i.e. it is free compared with the SM100
device-side rewrite, which costs ~550-870 issue cycles on the producer thread (almost all in
`fence.proxy.tensormap::generic.acquire`) and ~750-1400 extra cycles of latency per retarget. Pre-encoding one
descriptor per tensor in global memory is as cheap as override once the descriptor is cached, but each
first use costs ~580 cycles of extra latency and ~85 extra cycles of TMA-unit time per load; with
many groups touched once each (ragged MoE), override avoids that.

## 2. Cluster-8 multicast: TMA `.multicast::cluster::32b` and the multicast mbarrier arrive (bench/isa_move_mcast.py)

What / how: cluster of 8 CTAs (portable size), one warp each, 48 timed trials. Each trial every CTA
arms its barrier, does `barrier.cluster.arrive.release` / `wait.acquire`, reads ts = clock64; CTA 0 lane 0
issues the op (clock around it = *issue*); every CTA spins on its own barrier with
`mbarrier.try_wait.parity.acquire.cluster` and records *flip* = flip seen - ts (per-SM clocks are not
synchronized, so the reference is each CTA's own cluster-barrier exit; the skew is the same for all
variants). CTA 7 then arrives on CTA 0's ack barrier and CTA 0 records the *round trip* (return leg
identical across variants, so RTT deltas are exact; for `tma_local`, where CTA 0 is not the only issuer,
the RTT is not meaningful). TMA: 2 KB tile (32 x 16 fp32), L2-resident; all 8 receivers verified (bad = 0).
Runs rep0 / rep1 agree to within 10 cycles; the arrive numbers are identical in both runs.

TMA, cluster 8:

| instruction (Rubin) vs best SM100 sequence | SASS | issue at CTA 0 (cyc) | flip at receivers, median of 8 ranks (min..max of rank medians) rep0 / rep1 | notes |
|---|---|---|---|---|
| each CTA loads its own copy (no multicast, reference) | `UTMALDG.2D` | 50 | 369 / 370 (359..375) | 8 L2 reads of the tile |
| SM90/SM100 `.multicast::cluster` (16-bit mask 0xff) | `UTMALDG.2D.MULTICAST` | 51 | 379 / 379 (370..381) | 1 L2 read |
| **`.multicast::cluster::32b`** (32-bit mask 0xff) | `UTMALDG.2D.MULTICAST32` | 51 | 379 / 379 (370..381) | identical to the 16-bit form |

Release/arrive to all 8 CTAs (barrier count 1 per CTA):

| instruction (Rubin) vs best SM100 sequence | SASS | issue at CTA 0 (cyc) | flip at receivers: median of all (self / nearest / farthest remote) | RTT CTA0 -> CTA7 -> CTA0 | notes |
|---|---|---|---|---|---|
| **`mbarrier.arrive.release.cluster.shared::cluster.multicast::cluster::32b`** | `MEMBAR.ALL.CTA; MEMBAR.ALL.GPU; ERRBAR; CGAERRBAR; SYNCSU.ARRIVE.TRANS64.RED.A1T0.MULTICAST` | 253 | 384 (299 / 291 / 386) | 776 | the release is a GPU-scope MEMBAR (~240 cyc) before one multicast arrive |
| SM100 best: `fence.acq_rel.cluster` + 8 x (`mapa` + `mbarrier.arrive.relaxed.cluster.shared::cluster`) | fence + 8 x `USYNCS.ARRIVE.TRANS64.RED.ACT0` | 292 | 421 (382 / 320 / 434) | 817 | Rubin form: -39 cyc issue, -37 cyc to the last receiver |
| SM100 naive: 8 x (`mapa` + `mbarrier.arrive.release.cluster.shared::cluster`) | 8 x (MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR + `USYNCS.ARRIVE`) | 2514 | 1963 (2604 / 569 / 2650); receivers flip ~350 cyc apart | 3033 | every release arrive pays the fence again; do not write it this way |
| **`mbarrier.arrive.relaxed.cluster.shared::cluster.multicast::cluster::32b`** | `SYNCSU.ARRIVE.TRANS64.RED.A1T0.MULTICAST` | 12 | 143 (58 / 55 / 145) | 535 | |
| SM100: 8 x (`mapa` + relaxed remote arrive), no fence | 8 x `USYNCS.ARRIVE.TRANS64.RED.ACT0` | 48 | 177 (138 / 76 / 190) | 573 | Rubin form: -36 cyc issue, -45 cyc to the last receiver |
| local `mbarrier.arrive.release.cta.shared::cta` (reference) | `SYNCSU.ARRIVE.TRANS64.A1T0` | 2 | 39 | - | |

What this means for a kernel: at cluster 8 the 32-bit multicast TMA costs exactly what the 16-bit one
does (same issue slot, same latency, ~10 cycles more latency than a local load); its value is only that
the mask can name CTAs 16..31 in a non-portable cluster > 16. The multicast arrive replaces 8 remote
arrives by one instruction: ~36 issue cycles saved on the releasing thread per stage release, and the
last CTA sees the flip ~40 cycles earlier; with `.release` both forms are dominated by the ~240-cycle
GPU-scope membar the release implies, so the saving is ~15% of a release, ~25% of a relaxed release.

Timer notes for section 2 (per the coordinator's rule: never subtract clock64 values from different SMs):
*issue* and *RTT* are both read on CTA 0's SM (RTT ends when CTA 0's try_wait on the ack barrier
returns, so the second read depends on the result). *flip* subtracts two reads on the receiver's own SM
(ts = its own cluster-barrier exit, tf = its own try_wait return); it is not a cross-SM difference, but
its zero point is the receiver's cluster-barrier exit, not CTA 0's issue, so read it as a comparison
between variants, not as an absolute one-way latency. The cross-SM one-way latency estimate is the RTT
difference: e.g. relaxed multicast arrive forward leg = RTT 535 - return leg; the return leg (one
`mapa` + release remote arrive, CTA 7 -> CTA 0) is identical in all variants, so RTT deltas between
variants (mc32_rel vs fence+8 mapa: 776 vs 817 = -41; mc32_rlx vs 8 mapa rlx: 535 vs 573 = -38) are
exact one-way deltas. Halving the RTT of a symmetric pair (two relaxed arrives) was not separately run.

## 3. Loads: `ld.global.proxy::readonly` vs `ld.global` vs `ld.global.nc`; `prefetch.global.L1::32B.valid_addr` (bench/isa_move_ld.py)

What / how (pointer chase, one thread, clock64 on one SM around the dependent chain; result = cycles per
hop, loop overhead included and negligible: the chase loop is unrolled 8x and the clock overhead is 1 cyc;
the end pointer is checked against the host-computed one, end_ok = 1 for every row):
- **L1 hit**: 64 nodes (8 KB, one per 128 B line, random order), one warm lap, 512 timed hops.
- **L2 hit**: 131072 nodes (16 MB, random order), warmed into L2 by a `ld.global.cg` sweep from 264 CTAs
  (no L1 allocation), 2048 timed hops visiting each node once (L1 miss, L2 hit).
- **HBM**: 511 hops over lines at a 2304 B stride (1.2 MB, few TLB pages), after writing a 1 GB buffer
  to evict L2; first traversal timed (L2 miss; HBM + some DRAM-page locality, no TLB-miss walks).
5 launches per cell, two runs.

| instruction (Rubin) vs best SM100 sequence | SASS | L1 hit (cyc/hop) | L2 hit | HBM | notes |
|---|---|---|---|---|---|
| `ld.global.u64` | `LDG.E.64` | 37.5 | 286 | 925 (rep1 924) | |
| `ld.global.nc.u64` (SM100 best for read-only data) | `LDG.E.64.CONSTANT` | 37.5 | 286 | 927 | same latency as plain on this chain |
| **`ld.global.u64.proxy::readonly`**, warp-uniform address | **`LDCU.64 UR, [UR]`** (uniform-datapath load into a uniform register) | **18.8** | 274 | 903 | ~19 cyc faster on L1 hit, ~12-22 faster on misses |
| **`ld.global.u64.proxy::readonly`**, per-thread address | `LDG.E.64` (no `.CONSTANT`) | 37.5 | 286 | 926 | identical to plain `ld.global` |

Spread: two runs x 5 launches; L1 rows exact to 0.01 cyc, L2 rows within 0.2 cyc (plain ld.global had one
outlier launch at 367 cyc/hop in each run), HBM rows within ~3 cyc.

Re-run with three chain lengths (clock64 read once before and once after the chain; totals are the
median of 5 launches; per-hop = total / 4096; the fixed part (loop entry, clock reads, first-hop
effects) shows up as the difference between total/N at different N: L1 rows 9718 / 38133 / 151797 cyc
for 256 / 1024 / 4096 hops):

| chase, total cycles for 256 / 1024 / 4096 hops (rep0) | L1 hit | L2 hit | HBM |
|---|---|---|---|
| `ld.global` | 9718 / 38132 / 151796 (37.06/hop at 4096) | 73341 / 293541 / 1173880 (286.6) | 238368 / 945872 / 3808500 (929.8) |
| `ld.global.nc` | 9717 / 38133 / 151797 (37.06) | 73382 / 293350 / 1174220 (286.7) | 237257 / 945267 / 3807740 (929.6) |
| `ld.global.proxy::readonly` uniform | 5009 / 18833 / 74128 (**18.10**) | 69996 / 280320 / 1122810 (274.1) | 233532 / 931533 / 3752360 (916.1) |
| `ld.global.proxy::readonly` per-thread | 9716 / 38133 / 151796 (37.06) | 73326 / 293387 / 1173900 (286.6) | 236818 / 945498 / 3808460 (929.8) |

rep1 totals agree within 0.1% (L1, L2) and 0.2% (HBM). These supersede the single-length rows above
(which included the fixed overhead in the per-hop number: 37.5 vs 37.06).

`prefetch` (one thread; each trial a fresh 4 KB-strided line that is either L2-resident (warmed with
`ld.global.cg`) or in HBM (L2 flushed); `prefetch [a]`, spin until d cycles after the prefetch issued, then
t0, `ld.global.u64 v,[a]`, `ld.shared [s + (v & 7)]` (data is 0; makes the 2nd clock read wait for v), t1.
The latency column therefore includes one dependent shared load: an L1-hit load reads 47 here.
31 trials x 2 launches per cell, medians; both runs agree within 3 cycles except the noisy HBM rows):

| load latency after prefetch distance d (cyc) | SASS | issue (cyc) | b2b (cyc/prefetch) | d=0 | 100 | 200 | 400 | 600 | 800 | 1200 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no prefetch, line in L2 | - | - | - | 314 | 313 | 311 | 312 | 305 | 312 | 310 | 316 |
| `prefetch.global.L1`, line in L2 | `CCTL.E.PF1` | 5 | 4.5 | 307 | 290 | 309 | 284 | 309 | 303 | 304 | 304 |
| `prefetch.global.L2`, line in L2 | `CCTL.E.PF2` | 5 | 4.5 | 310 | 285 | 310 | 303 | 286 | 304 | 303 | 307 |
| **`prefetch.global.L1::32B.valid_addr`**, line in L2 | **`LDG.E.U8 RZ, [R.64]`** | 5 | 4.5 | 255 | 178 | 66 | **47** | 47 | 47 | 47 | 47 |
| no prefetch, line in HBM | - | - | - | 964 | 970 | 957 | 964 | 981 | 953 | 1004 | 1003 |
| `prefetch.global.L1`, line in HBM | `CCTL.E.PF1` | 5 | 4.5 | 919 | 787 | 761 | 630 | 622 | 624 | 343 | 620 |
| `prefetch.global.L2`, line in HBM | `CCTL.E.PF2` | 5 | 4.5 | 917 | 790 | 712 | 625 | 630 | 614 | 613 | 336 |
| **`prefetch.global.L1::32B.valid_addr`**, line in HBM | `LDG.E.U8 RZ` | 5 | 4.5 | 943 | 826 | 749 | 530 | 351 | 155 | **47** | 47 |

(b2b = 32 prefetches to 32 lines back to back: 161 cyc vs 18 cyc for the same loop without prefetch.)
SASS check of the timed region in every k_pf variant: the prefetch opcode, the `LDG.E` of the line and the
dependent `LDS.64` (asm volatile, not dropped) are all present; ptxas narrowed the u64 load to a 32-bit `LDG.E`
because only the low bits are used, which does not change the line fetch. Timer: clock64 only.

What this means for a kernel: `.proxy::readonly` only changes the code when the compiler can prove the
address warp-uniform; then it becomes a uniform-register load (`LDCU`) with half the L1-hit latency
(19 vs 37.5 cyc) and no vector-register use, which helps scalar metadata loads (indices, offsets, scales
read by the whole warp); with a per-thread address it compiles to the same `LDG` as plain `ld.global`.
`prefetch.global.L1` on SM107 does not make a later load an L1 hit (it behaves like an L2 prefetch: from
HBM it brings the line to L2, ~620 cyc instead of ~960), whereas `prefetch.global.L1::32B.valid_addr` is
a real fire-and-forget byte load (`LDG ... RZ`) that fills L1: a load issued >= 400 cycles later (line in
L2) or >= 1200 cycles later (line in HBM) costs an L1 hit. The price is the `.valid_addr` contract (the
byte must be mapped) and the same 5-cycle issue slot as the other prefetches.

## 4. L2 hints and tensormap allocation class (bench/isa_move_l2.py)

What / how: (a) the 16 MB L2-hit chase of section 3 (2048 hops, 5 launches, clock64 pair around the
chain) with each hint on every load; (b) clock64 around a single `createpolicy` / `applypriority`
(32 trials), plus 32 back-to-back `applypriority` to 32 lines; (c) lane 0 times each
`tensormap.replace` form on a smem descriptor image, `tensormap.query.alloc_class_large.global` on the
published slot, then a 2 KB TMA through a freshly published (cp_fenceproxy + acquire) small-class or
large-class descriptor, issue -> flip (16 trials each; the TMA data is checked, bad = 0). Two runs, identical.

| instruction (Rubin) vs best SM100 sequence | SASS | cost (cyc) | notes |
|---|---|---|---|
| `ld.global.u64` (reference), L2 hit | `LDG.E.64` | 286.7 / hop | |
| `ld.global.L2::cache_hint.u64` + policy `createpolicy.fractional.L2::evict_first 1.0` | `LDG.E.64` (policy in a register operand) | 286.7 / hop | no latency cost on the load |
| same with `evict_last` | `LDG.E.64` | 286.8 / hop | no latency cost |
| `ld.global.L1::no_allocate.u64` | `LDG.E.NA.64` | 286.8 / hop | |
| `ld.global.L2::evict_last.u64` (qualifier form) | - | not measured | ptxas 13.5: "requires '.v8.b32/.v4.b64' type with '.L2::evict_last'" |
| `createpolicy.fractional.L2::evict_last.b64` | (ALU ops building the policy word) | 19 issue (min 1) | once per kernel normally |
| `applypriority.global.L2::evict_normal [a], 128` | `CCTL.E.DML2` | 3 issue; 4.0 / op back to back (128 cyc / 32) | same issue rate as `prefetch.global.L2` (128 / 32) |
| `tensormap.replace.tile.global_address` (no class = small) | `STS` into the smem image | 32 | lane 0, includes the store issue |
| `... .global_address.alloc_small` | `STS` | 35 | |
| `... .global_address.alloc_same` | `STS` | 1 | |
| `... .global_address.alloc_large` | `STS` | 29 | |
| `tensormap.replace.tile.alloc_small` (no field) | `STS` | 4 | |
| `tensormap.replace.tile.alloc_large` (no field) | `STS` | 9 (min 4) | |
| `tensormap.query.alloc_class_large.global.b1024` | `LDG.E [desc+0x8]` + predicate | 78 (min 68) | the `.shared::cta` form is rejected by ptxas 13.5 ("Arguments mismatch") |
| TMA through a just-published **small-class** descriptor, issue -> flip | `UTMALDG.2D` | 609 | descriptor fetched from global after the acquire |
| TMA through a just-published **large-class** descriptor, issue -> flip | `UTMALDG.2D` | 770 (min 602) | +161 cyc median vs small, not explained |

The replace timings are lane 0 clock64 deltas around a shared store, so they measure store issue,
not completion; differences of a few tens of cycles between forms are about how many fields are
written, not about the class. The query result was checked: it reports "large" exactly for the
descriptors published after `.alloc_large` (16 of 32).

What this means for a kernel: L2 eviction hints are free on the load path (no added latency, policy
operand built once for ~19 cycles); `applypriority` costs one 4-cycle CCTL issue slot per 128 B line.
The allocation class adds no measurable cost to the replace itself; a TMA through a large-class
descriptor took ~160 cycles longer to complete in this setup (one size, one run pair), which is worth
re-checking before relying on it.

## IKET (in-kernel event tracing) next to clock64 (bench/isa_move_iket.py)

The earlier failure on SM107 (`LoadExtraInCtx FAILED => getPreloadingModuleData failed for sm107 (err=2)`)
came from the old cutlass-dsl 4.7.0 IKET runtime in the venv. It works with cutlass-dsl 4.8.1 (side install,
run through `bench_run_iket.sh`).

How: each case is a TIRx kernel whose timed region is one `T.cuda.func_call` to an inline-asm device
function running a long loop. clock64 is read inside the function around the loop (lane 0). The IKET
range (`T.cuda.iket.range_start/range_end`, whole warp) wraps the call, outside the function. Both
methods run in the same launch. N = 0 is the calibration of each method (empty region). Per-op =
(median(N) - median(0)) / N. There are 3 launches per point, and the IKET range used is CTA 0 / warp 0.
- IKET trace (`iket_pid_*.trace.json`): `launches[].ranges[]` with `startTs`/`endTs` in ns
  (%globaltimer epoch, multiples of 32 ns); the name is `stringTable[rangeNameIdx]` and the CTA is
  `locationTable[warpLocIdxs[0]]`. IKET event names must be <= 32 bytes (`LowerIket` check).
- The "implied GHz" column is clock64 cycles / IKET ns over the same region. It came out 1.722-1.724
  everywhere, which matches the 1728 MHz max clock. IKET cycles below are ns x 1.728.
- Calibration: the empty IKET range is 992-1216 ns (CTA 0 of an 8-CTA cluster launch, including the
  function call and cluster barriers in the function prologue). The empty clock64 region is 6 cycles.
- IKET trace files were kept on the benchmark host (not committed).

### Cluster-8 arrive round, per trial (256 trials)

One trial = cluster barrier; CTA 0 arrives on the barriers of all 8 CTAs; every CTA waits for its
flip; CTA 7 does a release arrive on CTA 0's ack barrier; CTA 0 waits. The table gives the time per
trial on CTA 0:

| variant | clock64 (cyc/trial) | IKET (ns/trial) | IKET (cyc @1.728) | implied GHz | delta vs SM100 equivalent (clock64 / IKET cyc) |
|---|---|---|---|---|---|
| local arrive only (reference: cluster barrier + ack) | 738.5 | 428.3 | 740.0 | 1.724 | - |
| **`mbarrier.arrive.release...multicast::cluster::32b`** | 1089.4 | 632.0 | 1092.1 | 1.724 | **-42.9 / -44.1** vs fence + 8 mapa |
| SM100: `fence.acq_rel.cluster` + 8 x (mapa + relaxed remote arrive) | 1132.4 | 657.5 | 1136.2 | 1.722 | |
| **`mbarrier.arrive.relaxed...multicast::cluster::32b`** | 845.3 | 490.4 | 847.4 | 1.724 | **-37.6 / -38.2** vs 8 mapa |
| SM100: 8 x (mapa + relaxed remote arrive) | 882.9 | 512.5 | 885.6 | 1.723 | |

The two methods agree to within 0.5% (well inside IKET's 32 ns = 55 cycle step over a ~110-170 us
region). They also agree with the round-trip deltas of section 2 (-41 and -38 cycles).

### Pointer chase per hop (4096 hops, single warp, all lanes on the same chain)

L1: 64-node chain, one warm lap inside the function. L2: 16 MB chain, brought into L2 by a torch `sum`
over the buffer before each launch. HBM: 4608 nodes at a 2304 B stride, 1 GB `fill_` before each launch.

| load | row | clock64 (cyc/hop) | IKET (ns/hop) | IKET (cyc @1.728) | implied GHz |
|---|---|---|---|---|---|
| `ld.global` | L1 | 39.07 | 22.64 | 39.1 | 1.726 |
| `ld.global.nc` | L1 | 39.07 | 22.64 | 39.1 | 1.726 |
| `ld.global.proxy::readonly`, per-thread addr | L1 | 39.07 | 22.65 | 39.1 | 1.725 |
| **`ld.global.proxy::readonly`, uniform addr** | L1 | **18.07** | **10.45** | **18.1** | 1.728 |
| `ld.global` | L2 | 291.3 | 169.1 | 292.2 | 1.723 |
| `ld.global.nc` | L2 | 290.8 | 168.9 | 291.8 | 1.722 |
| readonly per-thread | L2 | 291.1 | 168.9 | 291.9 | 1.723 |
| **readonly uniform** | L2 | **276.2** | **160.4** | **277.1** | 1.722 |
| `ld.global` | HBM | 943.0 | 547.3 | 945.8 | 1.723 |
| `ld.global.nc` | HBM | 943.0 | 547.4 | 945.9 | 1.723 |
| readonly per-thread | HBM | 942.4 | 547.0 | 945.3 | 1.723 |
| **readonly uniform** | HBM | **916.4** | **531.9** | **919.1** | 1.723 |

Calibration (empty region): clock64 1-3 cycles. IKET 288-1376 ns, except the L1 row, which is 10.4-17.8 us
because its range also covers the 64-hop warm lap. Both methods agree to within 1%. The L1 per-hop
here is 39.1 cycles vs 37.06 in the raw-CUDA build of section 3; this is a different compile (TIRx/NVRTC,
`__noinline__` function, all 32 lanes active), and both methods agree on it. The relative results are
the same in both builds: plain = nc = readonly with a per-thread address, and readonly with a uniform
address is 21 cycles faster on an L1 hit and 15 / 27 cycles faster on L2 / HBM.

### TMA, 64 rounds of {16 back-to-back 2 KB loads (L2) ; one wait}

The 16 issues are unrolled with compile-time smem destinations. The retarget variant does replace +
cp_fenceproxy + acquire before each of its 16 loads. Data verified (the last round's 16 tiles match).

| variant | clock64 (cyc/round) | IKET (ns/round) | IKET (cyc @1.728) | implied GHz | per load (clock64 / 16) |
|---|---|---|---|---|---|
| plain TMA, by-value descriptor | 1203.1 | 698.0 | 1206.1 | 1.724 | 75.2 |
| **`.override::global_address`** | 1196.7 | 694.5 | 1200.1 | 1.723 | 74.8 |
| **`.override::global_address.override::global_dim_stride`** | 1178.3 | 685.0 | 1183.7 | 1.720 | 73.6 |
| SM100 retarget (replace + cp_fenceproxy + acquire + TMA) | 8733.0 | 5067.0 | 8755.8 | 1.724 | 545.8 |

The empty IKET range here is 2880-2944 ns, because it includes the descriptor copy, barrier init and
the check copy in the function. In this loop the override forms cost the same as a plain TMA (the
round is bound by the 32 KB per round, about 75 cycles per 2 KB load from L2). The SM100 retarget costs
~470 extra cycles per load. Methodology note: the run-iket tracker pass (instrumented replay without
tracing) gave a much larger clock64 for retarget (949k vs 559k cycles for 64 rounds), so clock64 values
in this section are taken from the capture pass, the one that produced the trace. In the tracker pass
the plain/override rows were within 1%.

### Prefetch then load, 256 trials per launch (one thread)

One trial = {a = line i (+ v, the previous load's value, 0; this serializes the trials); prefetch a; spin
until d cycles after the prefetch; load a}. The table gives per-trial cycles and, in brackets, the exposed
part (per-trial - d), which is the load latency that was not hidden plus ~15-30 cycles of loop/spin overhead.
The first version of this kernel let the spin start before the previous load returned (the clock read
did not depend on v), which gave meaningless d > 0 rows. It was fixed by forming `a` with an asm volatile
add of v before the clock read. Only the fixed run is reported.

| per trial, clock64 cyc (exposed) / IKET cyc @1.728 | d = 0 | d = 400 | d = 1200 |
|---|---|---|---|
| L2-resident line, no prefetch | 327.6 (328) / 329.4 | 732.0 (332) / 735.7 | 1515.2 (315) / 1520.9 |
| L2, `prefetch.global.L1` | 330.8 (331) / 332.4 | 735.4 (335) / 738.7 | 1517.5 (317) / 1523.7 |
| L2, `prefetch.global.L2` | 330.5 (331) / 332.4 | 735.3 (335) / 738.3 | 1518.4 (318) / 1523.9 |
| **L2, `prefetch.global.L1::32B.valid_addr`** | 299.9 (300) / 301.8 | **486.0 (86)** / 487.3 | **1269.0 (69)** / 1271.8 |
| HBM line, no prefetch | 966.6 (967) / 973.1 | 1361.4 (961) / 1369.2 | 2151.1 (951) / 2160.9 |
| HBM, `prefetch.global.L1` | 955.8 (956) / 961.4 | 1021.6 (622) / 1029.0 | 1696.1 (496) / 1703.8 |
| HBM, `prefetch.global.L2` | 923.0 (923) / 927.5 | 1021.3 (621) / 1028.4 | 1695.6 (496) / 1702.3 |
| **HBM, `prefetch.global.L1::32B.valid_addr`** | 954.5 (955) / 962.1 | 953.2 (553) / 957.7 | **1312.9 (113)** / 1317.2 |

Implied GHz is 1.714-1.724 for every row, and the empty region is 39 cycles in clock64 and 96-160 ns in IKET.
This confirms section 3 with both timers. `prefetch.global.L1` behaves exactly like `prefetch.global.L2`:
it never makes the later load an L1 hit, and from HBM it only saves the DRAM part (exposed ~496 =
an L2 hit). `.L1::32B.valid_addr` hides the load fully (exposed 69-113 = L1 hit + overhead) once
d >= ~400 cycles (L2 source) or ~1200 cycles (HBM source).
