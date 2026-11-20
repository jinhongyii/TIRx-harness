# Instruction-level costs (agent "sync"): fences, bulk wait, validity report, locality domains

Device: VR200 (cc 10.7, 200 SMs), GPU index 3 of job 3292220, CUDA 13.5 container. Unit: SM cycles from
`%clock64` (max SM clock 1728 MHz). Harness: `isa_sync_common.py` compiles a CUDA C++ file whose timed loops are
`asm volatile` PTX with nvcc 13.5 for `sm_107a` (and `sm_100a` for the SM100 sequences, SASS only: there is no
SM100 GPU here, so "SM100 sequence" rows are the SM100 instruction sequence *run on VR200*), runs it and prints
JSON lines. Every row was run twice (two separate container launches); each run is the median of 3 launches.
Raw lines: `isa_sync_raw.jsonl` (field `run`). Values are run 1; "a/b" = run1/run2 when they differ by > 1.5 cyc.

**Timers.** Sections 1-4: every number is `%clock64` read by one thread on the SM that executes the measured
instructions (never subtracted across SMs). Two back-to-back `clock64` reads cost **1 cycle** (SASS
`CS2R R, SR_CLOCKLO`, or `CS2UR` when uniform; measured 3 times). Section 1 and 2 read the clock once before
and once after a long loop and subtract the same loop without the instruction (calibration row shown);
section 3 brackets each poll phase with clock pairs (1-cycle overhead, not subtracted); section 4 uses one
clock pair around 256 / 1024 / 4096 dependent loads (per-load = total/4096, and the slope of the 3 lengths
for reference).

**IKET (second timer): works with cutlass-dsl 4.8.1 run-iket** (`bench_run_iket.sh`; the earlier
`getPreloadingModuleData failed for sm107` error was the old 4.7.0 run-iket). `isa_sync_iket.py` re-runs the
key loops of sections 1-4 as TVMScript kernels with the timed loop in one `T.cuda.func_call` (asm volatile CUDA,
same instructions as the nvcc benches), bracketed by BOTH an IKET range (`IketProfiler.range_start/range_end`)
and a clock64 pair, 3 reps per launch; `isa_sync_iket_table.py` joins the JSON trace with the clock64 log.
IKET timestamps are `%globaltimer` ns with 32 ns granularity (trace `launches[].ranges[].startTs/endTs`);
calibration: empty IKET range = 32 ns (one tick; 96 ns on the first rep), empty clock64 pair = 1 cyc. Loops run
20-600 us so the tick is < 0.2% of each range. Results are in section 5; the two timers agree to < 1% on every
row (ratio clock64 cyc / IKET ns = 1.712 GHz, i.e. the SM ran at ~1.71 GHz during these loops).

## 1. Fences (`isa_sync_fence.py`)

**What / how.** One kernel per fence F. Timed loops (cycles per iteration, fence cost = loop(F) - loop(no fence);
the no-fence loop time is the `none` row in parentheses):
- `lat_s`: 1 thread, `v = ld.volatile.shared [a]; st.volatile.shared [a], v+1; F` - a dependent chain through
  shared memory, so a fence that has to drain the store is on the critical path.
- `lat_g`: same through global memory with `ld/st.relaxed.gpu` (each iteration is an L2 round trip, ~300 cyc).
- `tput_s` / `tput_g` with W = 1, 4, 32 warps (one CTA, one SM): every thread does `st.volatile.{shared,global}.v4
  [own 16 B]; F` back to back; reported per-thread cycles/iter (max over threads).
- `bulk`: 1 thread, `cp.async.bulk.global.shared::cta.bulk_group` 4 KB; `commit_group`; F; `wait_group.read 2`
  (2-3 bulk stores in flight when F executes).
- `stg8`: 1 thread, 8 x `st.volatile.global.v4` to 8 different cold lines of a 64 MB buffer, then F.
Correctness: chain results (= 2 x iters) and bulk destination contents checked: all `true`.
Note: with plain (non-volatile) `ld/st.shared` ptxas forwarded/removed the loads and stores *across* the asm
statements when no fence SASS sat between them; this made the no-fence baseline invalid in a first run
(the previous round's `b5_fences.py` also uses non-volatile `ld/st.shared`; its no-fence baseline may be affected the same way - not re-checked).

SASS of the fence alone (sm_107a; sm_100a identical for every fence that exists there):

| PTX | SASS |
|---|---|
| `fence.proxy.async` (SM100) | `MEMBAR.ALL.GPU; FENCE.VIEW.ASYNC.S` |
| `fence.proxy.async.shared::cta` (SM100) | `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` |
| `fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster` | `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` (same as above) |
| `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` | **no instruction** (ptxas only orders around it: waits on outstanding reads / no reordering) |
| `fence.proxy.alias` (SM100) | `MEMBAR.SC.GPU; MEMBAR.SC.SYS; CCTL.IVALL` (+ uniform-predicate setup) |
| `fence.proxy.alias.release.sys` | `MEMBAR.ALL.SYS` |
| `fence.proxy.alias.acquire.sys` | `CCTL.IVALL` |
| `fence.alias.sync_restrict::read.release.sys` | **no instruction** |
| `fence.acq_rel.cta` / `.gpu` / `.sys` (reference) | `MEMBAR.ALL.CTA` / `MEMBAR.ALL.GPU; ERRBAR; CGAERRBAR; CCTL.IVALL` / `MEMBAR.ALL.SYS; ERRBAR; CGAERRBAR; CCTL.IVALL` |

Fence cost in cycles (loop(F) - loop(none); `wN` = warps issuing together on one SM):

| fence | lat_s w1 | lat_g w1 | tput_s w1 | tput_s w4 | tput_s w32 | tput_g w1 | tput_g w4 | tput_g w32 | bulk w1 | stg8 w1 |
|---|---|---|---|---|---|---|---|---|---|---|
| none (loop cyc) | (38) | (304) | (12) | (17) | (131) | (13) | (64) | (470) | (129) | (117) |
| **SM100** `fence.proxy.async` | 126 | 595 | 129 | 133 | 168 | 670 | 679 | 692 | 548 | 473 |
| **SM100** `fence.proxy.async.shared::cta` | 7 | 1 | 12 | 33 | 209 | 11 | 0 | -72/-75 | 0 | 15 |
| Rubin `...release.sync_restrict::shared::cta.cluster` | 7 | 7 | 10 | 35 | 211 | 28 | 0 | 47/46 | 0 | 29 |
| Rubin `...release.sync_restrict::shared::cluster::read.cluster` | 1 | -2 | 14 | 16 | -2 | 15 | 0 | 42 | 56 | 18 |
| **SM100** `fence.proxy.alias` | 2085 | 2066 | 2083 | 2082 | 3823 | 2083 | 2079 | 3592 | 2027 | 2059 |
| Rubin `fence.proxy.alias.release.sys` | 2036 | 2023 | 2036 | 2039 | 3823 | 2057 | 2062 | 3539 | 1974 | 2038 |
| Rubin `fence.proxy.alias.acquire.sys` | 3 | 1 | 0 | 14 | 114 | 3 | 0 | 51/48 | 0 | 1 |
| Rubin `fence.alias.sync_restrict::read.release.sys` | 1 | -2 | 10 | 11 | -2 | 12 | 0 | 11 | 56 | 12 |
| ref `fence.acq_rel.cta` | 12 | -4 | 16 | 21 | 184 | 17 | -8 | 48 | 56 | 21 |
| ref `fence.acq_rel.gpu` | 254 | 700 | 255 | 265 | 247 | 780 | 798 | 781/754 | 664 | 590 |
| ref `fence.acq_rel.sys` | 2169 | 2149 | 2168 | 2178 | 3823 | 2191 | 2203 | 3554/3538 | 2102 | 2176 |

Run-to-run spread: < 1.5 cyc except where shown; within-run spread (3 launches) < 3 cyc except
`fence.proxy.alias`/`.sys` rows at 32 warps (up to 107 cyc). Small negative values (-2..-8, and -72 for the
CTA proxy fence with 32 warps of global stores) are scheduling effects: the fence spaces out the stores and
the store path congests less.

Reading the table (one row per SM100 vs Rubin pair):

| instruction (Rubin) vs best SM100 sequence | SASS | latency (cyc, lat_s / lat_g) | cost at saturation (cyc/iter/thread, 32 warps smem / gmem) | pipe | notes |
|---|---|---|---|---|---|
| read-only async release vs `fence.proxy.async.shared::cta` | none vs `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` | 1 vs 7 / -2 vs 1 | -2 vs 209 / 42 vs -72 | - vs memory-barrier unit | costs 56 cyc when bulk ops are in flight (the CTA fence costs 0 there): it waits for preceding reads, including the bulk store's source reads |
| CTA-restricted async release vs `fence.proxy.async.shared::cta` | identical SASS | 7 vs 7 | 211 vs 209 | same | no difference, as the SASS says |
| either vs full `fence.proxy.async` | | 1-7 vs 126 / 595 | vs 168 / 692 | | the full fence is a GPU-scope MEMBAR: 126 cyc with only smem traffic, 470-670 cyc once global stores are pending |
| `alias.acquire.sys` vs `fence.proxy.alias` | `CCTL.IVALL` vs 2 x `MEMBAR.SC` + `CCTL.IVALL` | 3 vs 2085 | 114 vs 3823 / 51 vs 3592 | | ~700x cheaper single-thread |
| `alias.release.sys` vs `fence.proxy.alias` | `MEMBAR.ALL.SYS` vs 2 x `MEMBAR.SC` | 2036 vs 2085 | 3823 vs 3823 | | 2-3% cheaper: the SYS-scope MEMBAR dominates |
| `alias sync_restrict::read.release.sys` vs `fence.proxy.alias` | none vs above | 1 vs 2085 | -2 vs 3823 | | same behaviour as the read-only async release (56 cyc with bulk ops in flight) |

What this means for a kernel: a consumer that only *read* a TMA-filled stage can release it with the read-only
async release for ~0-15 cycles per warp, versus 7-35 (1-4 warps) and ~210 cycles (32 warps hammering) for the
SM100 CTA proxy fence, and 126-700 cycles for the full `fence.proxy.async`; the saving is only visible if the
release sits on the consumer's critical path. Avoid it right after issuing bulk stores from the same thread
(56 cyc there vs 0). For the alias fences the only big win is the acquire side (2085 -> 3 cyc); a release.sys
alias fence costs the same ~2000 cycles as the bidirectional one.

## 2. Bulk wait: `wait_group.sync_restrict::proxy::async` vs `.read` vs plain (`isa_sync_bulkwait.py`)

**What / how.** One thread issues K bulk stores (`cp.async.bulk.global.shared::cta.bulk_group`, S bytes each,
one commit group each, from K disjoint smem buffers), then `WAIT 0`, then FOLLOW, which is what the thread does
next with buffer 0 (the source of the first copy): `none`; `generic` = `st.volatile.shared.v4` into it and read
back; `async` = a TMA load (`cp.async.bulk.shared::cta.global.mbarrier::complete_tx`) of S bytes into it and
mbarrier wait. Cycles per iteration from `%clock64` around each part, 200 iterations, 3 launches x 2 runs.
Correctness: the destination of copy 0 holds exactly the value written into buffer 0 in the previous iteration
(generic) or the TMA-loaded data (async), so no copy read the buffer after the follow-up write: all `true`.

SASS of the wait alone: plain `wait_group 0` = `DEPBAR.LE SB0, 0x0; CCTL.IVALL`; `.read 0` = `DEPBAR.LE SB0, 0x0`;
`.sync_restrict::proxy::async 0` = `DEPBAR.LE SB0, 0x0` (**identical to `.read`**). All three wait on the same
scoreboard; the plain form only adds an L1 invalidate. (PTX: the restricted form orders the bulk op only against
later *async-proxy* accesses; it is valid since sm_100, so SM100 has the same instruction.)

| instruction (Rubin) vs best SM100 sequence | SASS | wait cost (cyc) at S x K outstanding: 256Bx1 / 1Kx4 / 4Kx1 / 4Kx8 / 16Kx1 / 16Kx8 | + generic smem write after | + TMA load into buffer after | notes |
|---|---|---|---|---|---|
| `wait_group.sync_restrict::proxy::async 0` | `DEPBAR.LE SB0,0x0` | 38 / 97 / 158 / 790 / 542 / 3094 | 134 | 379 (256 B) .. 521 (16 KB) | |
| `wait_group.read 0` (SM100) | `DEPBAR.LE SB0,0x0` | 38 / 97 / 158 / 790 / 542 / 3094 | 134 | same | identical |
| `wait_group 0` (SM100) | `DEPBAR.LE SB0,0x0; CCTL.IVALL` | 39 / 98 / 159 / 791 / 543 / 3095 | 134 | same | +1 cyc (CCTL) |

Issue cost of one bulk store (cycles the issuing thread spends, K back-to-back): 100 (K=1), 40 (K=4), 28 (K=8)
for S <= 4 KB; 46 / 142 per op at K=8 for 4 KB / 16 KB (the issue queue fills). Run-to-run difference <= 3 cyc.
The wait time grows with outstanding bytes, ~0.19 cyc/B at 16 KB x 8 (= ~5.3 B/clk per SM for smem -> global
bulk stores from one thread), and is the same for all three forms.

What this means for a kernel: the restricted wait is not cheaper than `.read` on this chip; it compiles to the
same scoreboard wait and returns at the same cycle (the source-read completion), whether the next access is
generic or async. Use `.read` (or the restricted form, same cost) instead of the plain wait to save 1 cycle;
the real cost is the ~38 + 0.19 x outstanding-bytes cycle wait itself.

## 3. Validity report (hardware Lamport) vs the same bulk copy, and the software Lamport poll (`isa_sync_validity.py`)

**What / how.** One CTA (32 threads) on one SM, source = 16 B .. 4 KB of an L2-resident global buffer
(either valid, or with the last 16-byte chunk = -0.0 = 0x80000000). Each poll, lane 0 does
`t0; mbarrier.arrive.expect_tx; cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes[.mbarrier::report::validity::per_16bytes::80000000]; t1;`
spin `mbarrier.try_wait.parity` until the phase completes `; t2;` then reads the result `; t3`
(200 polls, 2 reps, second timed, median of 3 launches; clock64 pairs on the same thread/SM; a back-to-back
clock64 pair costs 1 cycle (`CS2R R, SR_CLOCKLO`) and is not subtracted). Variants:
- SM100 copy: default mbarrier, no report; t2..t3 = `mbarrier.test_wait.parity` (re-check).
- Rubin report: `mbarrier.init.layout::v1`, copy with the report; t2..t3 = `mbarrier.test_wait.parity.phase_type::primary` (`p|q`).
- Rubin report via try_wait: the spin itself is `mbarrier.try_wait.parity.phase_type::primary p|q` (report arrives with the wait).
- SM100 copy + smem check: SM100 copy, then all 32 lanes `ld.shared.v4` their chunks, compare to the sentinel, `vote.all`.
- software Lamport (warp): all lanes `ld.relaxed.gpu.global.v4` their chunks + compare + `vote.all` (one poll).
- software Lamport (lane 0): one lane loads all S/16 chunks.
Correctness: the report predicate is 0 for valid data and 1 when a sentinel chunk is present; vote results match;
the copied data is checked: all `true`. SASS: both copies are `SYNCS.ARRIVE.TRANS64` + the bulk-copy opcode;
the report adds no instruction in the issuing stream.

Cycles (run 1; run 2 in the raw file):

| bytes | issue: SM100 copy / with report | completion (issue -> wait returns): SM100 / report / report-in-try_wait | read result: test_wait / test_wait.phase_type::primary / in try_wait | SM100 copy + smem sentinel check (complete + check) | sw Lamport poll, warp / lane 0 |
|---|---|---|---|---|---|
| 16 | 77 / 77 | 351 / 352 / 367 | 42 / 46.5 / 0 (8 incl. clocks) | 327 + 252 | 555 / 429 |
| 64 | 77 / 77 | 351 / 352 / 367 | 42 / 46.5 / 0 | 327 + 254 | 557 / 589 |
| 256 | 77 / 77 | 352 / 352 / 367 | 42 / 46.5 / 0 | 327 + 256 | 557 / 1555 |
| 1024 | 77 / 77 | 351 / 352 / 367 | 42 / 46.5 / 0 | 380 + 266 | 577 / 4040 |
| 4096 | 77 / 77 | 351 / 352 / 367 | 42 / 46.5 / 0 | 386 + 436 | 1023 / 12711 |

Back-to-back issue (8 copies on 8 barriers, then wait): 45.5 cyc per copy with or without report, for 16 B,
256 B and 4 KB. Valid vs invalid data: identical timings (within 1 cycle). Spread (3 launches) < 1 cyc except
sw lane-0 at >= 256 B (up to 10 cyc). Completion-latency resolution: the spin loop is a `try_wait` loop whose
per-iteration period was not measured separately (try_wait can suspend the thread internally), so treat
completion numbers as +/- one try_wait period.

| instruction (Rubin) vs best SM100 sequence | SASS | latency (cyc) | throughput | notes |
|---|---|---|---|---|
| copy with validity report vs plain bulk copy | same opcodes | issue 77 vs 77; completion 352 vs 351 (16 B - 4 KB) | 45.5 vs 45.5 cyc/issue | report costs nothing on the copy itself |
| reading the report: `test_wait.parity.phase_type::primary` vs SM100 smem sentinel check after the copy | | 46.5 (or 0 if folded into the try_wait spin) vs 252-266 (<= 1 KB), 436 (4 KB) | | report replaces a warp-wide smem scan + vote |
| hw Lamport poll (copy + wait + report) vs software Lamport poll (warp `ld.relaxed.gpu.v4` + compare + vote) | | ~444 (77 + 367) split-timed; **279 (<= 256 B) / 373 (4 KB) as a tight loop, section 5** vs 555-577 (<= 1 KB), 1023 (4 KB) | | the hw poll also leaves the data in smem; the sw poll leaves it in registers |

What this means for a kernel: the validity report itself is free (same issue cost, same completion latency,
same issue rate); its value is replacing the software check. Per poll, the hardware path is ~280 cycles as a tight loop (section 5; ~440 when
split-timed), 373 at 4 KB; the software poll is ~555 cycles for <= 1 KB with a whole warp and ~1000
cycles at 4 KB, or far more with a single lane. Hand-off latency in a protocol is dominated by how many polls
are needed (the previous round's b5_handoff: sw Lamport wins at small payloads because it needs no copy round
trip into smem before the data is usable).
(Run 2 of section 3 reproduces run 1 within 1 cycle; only the lane-0 software rows differ, by 2.5-10 cycles.)

## 4. Locality domains (`isa_sync_locality.py`)

**What / how.** Buffers: 1 GB per locality domain via `cuMemCreate(CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN)`
(`b6_locality.alloc_domain`, ordinal checked = 0 / 1), plus a default torch (cudaMalloc) 1 GB buffer. A 200-CTA
grid; the first CTA whose `%locality_domain_id` equals the wanted domain measures, the others exit (SMs used:
192 / 172 for domain 0, 50 / 166 for domain 1). "own" = buffer localized to the measuring SM's domain, "other" =
the other domain's buffer, "default" = cudaMalloc.
- Pointer chase: 1 thread, `ld.global.cg.u32` (L1 bypass), one word per 128-B line linked in a random cycle;
  one clock64 pair around 4096 dependent loads (per load = total / 4096; slopes over 256/1024/4096 agree within
  1 cyc, R^2 >= 0.99999). L2 rows: 1 MB chain, one warm lap first. HBM rows: 1 GB chain (random lines, also
  random 2 MB pages, so TLB misses are included), L2 flushed by a 512 MB write before every launch.
  Final chain index checked against the host: all `true`.
- Bandwidth: 1 CTA x 32 warps on one SM, each thread Q independent `ld.global.cg.v4` per step over a
  contiguous 64 MB region (cold, HBM); bytes / (clock64 end - start). Sum checked: all `true`.
- `%locality_domain_id` read: loop of N x (`mov.u32 %r, %locality_domain_id`; add into an accumulator), clock pair
  around N = 4096, minus the same loop without the read.

Latency (cycles per dependent load; runs 1 and 2, 2 launches each; SM domain 0 / SM domain 1):

| memory | L2 hit (1 MB) | HBM miss (1 GB, cold) |
|---|---|---|
| own-domain localized | 293.2 / 292.3 | 762-767 / 756-759 |
| other-domain localized | 293.3 / 292.3 | 1178-1180 / 1174-1177 |
| default cudaMalloc | 293.2 / 292.3 | 936-940 / 938-941 |

Per-SM read bandwidth (B/clk/SM, one SM, 32 warps; min-max over 4 launches = 2 runs x 2):

| Q (v4 loads in flight per thread) | bytes in flight / SM | own-domain | other-domain | default |
|---|---|---|---|---|
| 1 | 16 KB | 15.4-15.6 | 12.0-12.4 | 14.0-18.0 |
| 2 | 32 KB | 30.4-31.0 | 24.8-40.0 | 35.3-37.8 |
| 4 | 64 KB | 57.4-62.1 | 55.1-92.4 | 67.2-72.1 |
| 8 | 128 KB | 87.3-88.6 | 77.0-122.4 | 105.4-108.3 |

Little's law check: at Q=1, 16 KB / 15.5 B/clk = ~1050 cyc effective latency own-domain, 16 KB / 12.1 = ~1350
other-domain: both ~1.4x the single-load chase latency (queueing), with the same own/other ratio (~1.3-1.5x).
At Q=8 own-domain saturates near 88 B/clk/SM while other/default reach 105-122: a single SM streaming from a
localized buffer appears to be limited by the fewer memory channels behind one domain; the other-domain rows
are bimodal from launch to launch (55 vs 92 at Q=4), so treat them as a range.

`%locality_domain_id`: SASS `S2R R, SR_VIRTID` (an S2R, not a CS2R; `%smid` is `S2UR UR, SR_VIRTUALSMID`).
Dependent-use loop: 107 cyc/iter vs 45 without the read -> **~62 cycles** per read when its result is consumed
right away (S2R latency); `%smid` 86 -> ~41 cycles. Read it once per CTA and keep it in a register.

| instruction (Rubin) vs best SM100 sequence | latency (cyc) | per-SM bandwidth | notes |
|---|---|---|---|
| load from own-domain localized memory vs default cudaMalloc (SM100: only default exists) | HBM 760 vs 938 (-19%); L2 293 vs 293 | Q<=1: 15.5 vs 14-18; Q=8: 88 vs 106 | the latency gain is on L2 misses only |
| other-domain localized vs default | HBM 1177 vs 938 (+25%); L2 same | Q=1: 12.1 vs 14-18 | to avoid: what localization costs when the reader is in the wrong domain |
| `%locality_domain_id` | ~62 (S2R) | | no SM100 equivalent (SM100 code would map `%smid` with a table: S2UR ~41 + a load) |

What this means for a kernel: localizing a buffer to the reading SMs' domain cuts an HBM miss from ~938 to ~760
cycles (-178) and a wrong-domain read costs ~1177 (+240 vs default); L2 hits cost the same 293 cycles from any
domain. A latency-bound loop (few loads in flight, e.g. pointer chasing, small-batch decode gathers) gains up to
~19% per miss; a bandwidth-bound single SM with >= 64 KB in flight does not gain (here it lost at Q=8), so the
benefit at full occupancy comes from the chip-level bandwidth measured in results_sync.md (9.3 vs 6.05 TB/s),
not from per-SM latency.

## 5. clock64 vs IKET side by side (`isa_sync_iket.py`, `isa_sync_iket_table.py`)

**What / how.** Same instructions as sections 1-4, re-built as TVMScript kernels (one `T.cuda.func_call` loop
per row; 1 thread; 3 reps per launch, median), each loop bracketed by an IKET range and a clock64 pair at the
same time. Per-op = loop time / iterations (fences: minus the no-fence loop of the same build: clock64
66446 cyc, IKET 38.9 us for 2000 iterations). Loops: fences 2000 iterations (200 for the alias/SYS ones),
bulk wait 200, validity 200 polls (valid data), chase 4096 loads (HBM rows continue the chain on fresh lines
each rep; L2 rows after one warm lap). Calibration: empty IKET range 0-128 ns (32-ns ticks), empty clock64
pair 1 cyc. Two runs (separate run-iket invocations). Correctness (chain values, bulk destinations,
report = valid, final chase index): all `true`.

| row | per | clock64 cyc (run1 / run2) | IKET ns (run1 / run2) | IKET in cyc @1.712 GHz | correct |
|---|---|---|---|---|---|
| SM100 `fence.proxy.async.shared::cta` (lat_s chain, cost over no-fence) | fence | 7.0 / 7.0 | 4.1 / 4.08 | 7.01 | True |
| Rubin async release `sync_restrict::shared::cta` | fence | 7.0 / 7.0 | 4.08 / 4.08 | 6.98 | True |
| Rubin read-only async release | fence | 0.12 / 0.12 | 0.06 / 0.06 | 0.11 | True |
| SM100 `fence.proxy.async` | fence | 124.25 / 124.25 | 72.54 / 72.54 | 124.19 | True |
| Rubin `fence.proxy.alias.acquire.sys` | fence | 4.0 / 4.0 | 2.34 / 2.34 | 4.0 | True |
| Rubin `fence.alias.sync_restrict::read.release.sys` | fence | 0.12 / 0.12 | 0.08 / 0.08 | 0.14 | True |
| SM100 `fence.proxy.alias` | fence | 1781.98 / 1781.58 | 1040.16 / 1040.32 | 1780.67 | True |
| Rubin `fence.proxy.alias.release.sys` | fence | 1723.36 / 1723.17 | 1012.0 / 1011.84 | 1732.47 | True |
| bulk store 256 B x 1 + `wait_group 0` | iteration (K stores + wait) | 52.09 / 52.09 | 30.4 / 30.56 | 52.04 | True |
| bulk store 256 B x 1 + `wait_group.read 0` | iteration (K stores + wait) | 51.1 / 51.1 | 30.08 / 29.92 | 51.49 | True |
| bulk store 256 B x 1 + `wait_group.sync_restrict::proxy::async 0` | iteration (K stores + wait) | 51.1 / 51.1 | 29.92 / 29.92 | 51.22 | True |
| bulk store 1024 B x 4 + `wait_group 0` | iteration (K stores + wait) | 175.09 / 175.09 | 102.4 / 102.4 | 175.3 | True |
| bulk store 1024 B x 4 + `wait_group.read 0` | iteration (K stores + wait) | 174.09 / 174.09 | 101.76 / 101.76 | 174.21 | True |
| bulk store 1024 B x 4 + `wait_group.sync_restrict::proxy::async 0` | iteration (K stores + wait) | 174.09 / 174.09 | 101.76 / 101.76 | 174.21 | True |
| bulk store 4096 B x 1 + `wait_group 0` | iteration (K stores + wait) | 172.1 / 172.1 | 100.64 / 100.64 | 172.29 | True |
| bulk store 4096 B x 1 + `wait_group.read 0` | iteration (K stores + wait) | 171.1 / 171.1 | 100.0 / 100.0 | 171.19 | True |
| bulk store 4096 B x 1 + `wait_group.sync_restrict::proxy::async 0` | iteration (K stores + wait) | 171.09 / 171.09 | 100.0 / 100.0 | 171.19 | True |
| bulk store 4096 B x 8 + `wait_group 0` | iteration (K stores + wait) | 1075.1 / 1075.1 | 627.68 / 627.84 | 1074.54 | True |
| bulk store 4096 B x 8 + `wait_group.read 0` | iteration (K stores + wait) | 1074.1 / 1074.1 | 627.2 / 627.36 | 1073.72 | True |
| bulk store 4096 B x 8 + `wait_group.sync_restrict::proxy::async 0` | iteration (K stores + wait) | 1074.1 / 1074.1 | 627.2 / 627.2 | 1073.72 | True |
| SM100 copy + try_wait + test_wait, 16 B | poll | 279.29 / 279.45 | 163.52 / 163.52 | 279.93 | True |
| Rubin copy w/ report + try_wait + test_wait.phase_type::primary, 16 B | poll | 279.41 / 279.54 | 163.52 / 163.52 | 279.93 | True |
| Rubin copy w/ report, report from try_wait.phase_type::primary, 16 B | poll | 279.45 / 279.41 | 163.52 / 163.52 | 279.93 | True |
| SM100 copy + try_wait + test_wait, 256 B | poll | 280.37 / 279.27 | 164.16 / 163.36 | 281.03 | True |
| Rubin copy w/ report + try_wait + test_wait.phase_type::primary, 256 B | poll | 280.38 / 279.32 | 164.16 / 163.52 | 281.03 | True |
| Rubin copy w/ report, report from try_wait.phase_type::primary, 256 B | poll | 280.36 / 279.33 | 164.16 / 163.52 | 281.03 | True |
| SM100 copy + try_wait + test_wait, 4096 B | poll | 373.35 / 373.82 | 218.4 / 218.72 | 373.88 | True |
| Rubin copy w/ report + try_wait + test_wait.phase_type::primary, 4096 B | poll | 373.25 / 373.69 | 218.24 / 218.56 | 373.61 | True |
| Rubin copy w/ report, report from try_wait.phase_type::primary, 4096 B | poll | 373.35 / 374.73 | 218.4 / 219.2 | 373.88 | True |
| pointer chase L2 (1MB), own memory | load | 298.33 / 298.34 | 174.17 / 174.19 | 298.17 | True |
| pointer chase L2 (1MB), other memory | load | 298.13 / 298.1 | 174.05 / 174.04 | 297.95 | True |
| pointer chase L2 (1MB), default memory | load | 297.49 / 297.49 | 173.68 / 173.72 | 297.33 | True |
| pointer chase HBM (1GB), own memory | load | 766.32 / 766.32 | 447.33 / 447.41 | 765.79 | True |
| pointer chase HBM (1GB), other memory | load | 1179.17 / 1178.52 | 688.42 / 688.05 | 1178.53 | True |
| pointer chase HBM (1GB), default memory | load | 946.87 / 949.06 | 552.81 / 554.09 | 946.37 | True |

The two timers agree to within 1% on every row (largest gap: alias release.sys, 1723 vs 1732 cyc, 0.5%,
within the 32-ns tick over the 200 x 1012 ns loop). Differences from sections 1-4 come from the build and loop
shape, not the timer (both timers see them):
- `fence.proxy.alias` / `alias.release.sys`: 1782 / 1723 cyc here vs 2085 / 2036 in the nvcc build of section 1.
  The SYS-scope MEMBAR cost depends on the surrounding code; the ratio (release.sys ~3% cheaper) is the same.
- Validity poll (copy + wait + read result) as one tight loop: 279 cyc at 16-256 B, 373 at 4 KB, identical
  with and without the report. Section 3 splits each poll with clock64 pairs (issue 77 + complete 352 + read
  42-47 = ~470): the per-phase clock reads serialize the issue with the wait, so use the section 3 numbers only
  for the split, and these numbers for the cost of a poll.
- Bulk store + wait per iteration: 51 cyc (256 B x 1) .. 1074 (4 KB x 8); restricted = `.read`, plain +1 cyc,
  as in section 2 (whose per-phase split again adds clock-induced serialization: 100 + 38 at 256 B x 1).
- Pointer chase: L2 298 cyc (vs 293 in section 4; this loop also selects the buffer from
  `%locality_domain_id`), HBM own / default / other = 766 / 947 / 1179 cyc, as in section 4.
