# Results (agent "sync"): G5 hand-off / fences, G6 locality domains on VR200

Device: NVIDIA VR NVL72 ES (cc 10.7), 200 SMs, L2 112 MiB, driver/runtime 13.5 (13050), cuda-python
`cuda.bindings` 13.5.0. All runs on GPU index 3 of the reserved node.

## 3. Locality domains (probe: `b6_probe.py`)

Host side (cuda-python `cuda.bindings.runtime`, reachable):
- `cudaDevAttrLocalityDomainCount` = **2**
- `cudaDevAttrLocalityDomainMultiprocessorCount` = **94**
- `cudaMemLocationTypeDeviceLocalityDomain` / `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN` exist.
- (`cudaDevAttrMemSyncDomainCount` = 4, unrelated.)

Device side (1024 CTAs reading `%smid`, `%locality_domain_id`, `%locality_domain_supplemental_sm`):
- domain 0: 102 SMs = SM pairs {0,1},{4,5},{8,9},... up to {184,185} (94 SMs) + supplemental SMs 192,193,196,197,198,199;
- domain 1: 98 SMs = SM pairs {2,3},{6,7},... up to {186,187} (94 SMs) + supplemental SMs 188,189,190,191,194,195;
- `%locality_domain_supplemental_sm` = 1 on SMs 188..199 (12 SMs). So 94 "core" SMs per domain, matching the
  attribute; the 12 supplemental SMs are assigned 6 to each domain but are flagged as supplemental.
- Domains interleave at SM-pair (TPC) granularity, so the default block scheduler spreads any grid over both domains.

## 1. Hand-off latency: flag vs hardware Lamport (`b5_handoff.py`)

**What / why it isolates the feature.** Two one-warp CTAs (CTA 0 and CTA `peer`, launched in a 200-CTA grid
so all are resident; the other CTAs exit) ping-pong a P-byte payload N=1000 times over a ring of one-shot slots
(no slot reuse inside a launch, so no re-arm race). The payload is always written with single 16-byte
`st.global.b128` stores and checked bit-exactly by CTA 0 every round. Only the signalling differs:
- **flag** (SM100 way): b128 stores; `bar.warp.sync`; lane 0 `st.release.gpu` flag. Receiver: lane 0 spins on
  `ld.acquire.gpu` flag, `bar.warp.sync`, then `ld.relaxed.gpu.v4` of the data.
- **swlamport** (software Lamport, the pre-Rubin flag-free scheme): slots pre-filled with -0.0; every receiver
  lane spins with `ld.relaxed.gpu.v4` on each of its 16-byte chunks until no word is `0x80000000`.
- **hwlamport** (Rubin): slots pre-filled with -0.0; lane 0 loops `cp.async.bulk ...
  .mbarrier::report::validity::per_16bytes::80000000` into smem on a `layout::v1` mbarrier, wait,
  `test_wait.parity.phase_type::primary` for the report, re-issue until valid; then lanes read smem.
Re-arm of the consumed slot with -0.0 (or reset of the consumed flag) is done right after the receiver's own
next send (off the critical path), so each launch leaves the buffers clean for the next.
RTT = CTA 0's %globaltimer over N round trips / N (median of 5 launches after 1 warm-up; min/max spread < 1%).
Clock: RTT cycles / RTT ns = 1.71 GHz. `tries` = average bulk copies issued per received slot.

**Results** (RTT in ns, run 1 / run 2 — runs were back-to-back launches of the whole script, GPU 3):

| payload B | peer CTA | SM/domain: CTA0 -> peer | flag | sw Lamport | hw Lamport | hw tries/round (CTA0/peer) | flag / hw | correct |
|---|---|---|---|---|---|---|---|---|
| 64 | 1 | 188/0 -> 189/0 | 3206 / 3206 | 819 / 820 | 1802 / 1803 | 2.9/3.44 | 1.78x | True |
| 64 | 2 | 188/0 -> 190/1 | 3695 / 3694 | 1208 / 1206 | 2038 / 2042 | 3.26/3.79 | 1.81x | True |
| 64 | 3 | 188/0 -> 191/1 | 3694 / 3686 | 1204 / 1204 | 2046 / 2048 | 3.28/3.81 | 1.81x | True |
| 64 | 4 | 188/0 -> 192/0 | 3185 / 3189 | 803 / 802 | 1794 / 1792 | 2.88/3.5 | 1.78x | True |
| 64 | 100 | 188/0 -> 72/0 | 3257 / 3254 | 831 / 829 | 1812 / 1809 | 2.93/3.4 | 1.80x | True |
| 64 | 101 | 188/0 -> 73/0 | 3258 / 3261 | 827 / 824 | 1809 / 1811 | 2.92/3.39 | 1.80x | True |
| 256 | 1 | 188/0 -> 189/0 | 3270 / 3271 | 837 / 840 | 1823 / 1824 | 2.92/3.5 | 1.79x | True |
| 256 | 2 | 188/0 -> 190/1 | 4013 / 4014 | 1240 / 1240 | 2169 / 2170 | 3.46/4.14 | 1.85x | True |
| 256 | 3 | 188/0 -> 191/1 | 4012 / 4018 | 1241 / 1238 | 2175 / 2172 | 3.46/4.16 | 1.84x | True |
| 256 | 4 | 188/0 -> 192/0 | 3204 / 3207 | 821 / 823 | 1804 / 1808 | 2.88/3.53 | 1.78x | True |
| 256 | 100 | 188/0 -> 72/0 | 3278 / 3276 | 849 / 848 | 1826 / 1826 | 2.93/3.45 | 1.79x | True |
| 256 | 101 | 188/0 -> 73/0 | 3281 / 3281 | 847 / 846 | 1825 / 1824 | 2.93/3.44 | 1.80x | True |
| 1024 | 1 | 188/0 -> 189/0 | 3559 / 3561 | 1031 / 1031 | 1852 / 1856 | 3.01/3.33 | 1.92x | True |
| 1024 | 2 | 188/0 -> 190/1 | 4755 / 4755 | 1593 / 1589 | 2209 / 2206 | 3.53/3.95 | 2.15x | True |
| 1024 | 3 | 188/0 -> 191/1 | 4753 / 4754 | 1587 / 1587 | 2198 / 2203 | 3.5/3.93 | 2.16x | True |
| 1024 | 4 | 188/0 -> 192/0 | 3477 / 3474 | 1012 / 1013 | 1834 / 1834 | 2.97/3.39 | 1.90x | True |
| 1024 | 100 | 188/0 -> 72/0 | 3588 / 3588 | 1037 / 1037 | 1854 / 1857 | 3.02/3.31 | 1.94x | True |
| 1024 | 101 | 188/0 -> 73/0 | 3586 / 3587 | 1036 / 1036 | 1854 / 1853 | 3.02/3.31 | 1.93x | True |
| 4096 | 1 | 188/0 -> 189/0 | 6351 / 6354 | 2644 / 2643 | 2668 / 2666 | 3.4/4.33 | 2.38x | True |
| 4096 | 2 | 188/0 -> 190/1 | 8344 / 8341 | 4115 / 4114 | 3150 / 3155 | 4.08/5.07 | 2.65x | True |
| 4096 | 3 | 188/0 -> 191/1 | 8332 / 8331 | 4111 / 4110 | 3153 / 3143 | 4.09/5.09 | 2.64x | True |
| 4096 | 4 | 188/0 -> 192/0 | 6115 / 6112 | 2604 / 2602 | 2589 / 2594 | 3.22/4.37 | 2.36x | True |
| 4096 | 100 | 188/0 -> 72/0 | 6433 / 6434 | 2647 / 2645 | 2573 / 2585 | 3.19/4.18 | 2.50x | True |
| 4096 | 101 | 188/0 -> 73/0 | 6433 / 6430 | 2647 / 2647 | 2548 / 2549 | 3.13/4.13 | 2.52x | True |

(The block scheduler put CTA 0 on SM 188 in every launch; peers 2/3 landed in the other locality domain.)

**Conclusion.**
- *Claim "hardware Lamport removes the flag write, poll and fence, so the hand-off is faster": confirmed against
  the flag protocol.* hw Lamport RTT is 1.8x lower at 64-256 B (3.2 -> 1.8 us same domain) and 2.4-2.65x lower at
  4 KB (6.4 -> 2.6 us; 8.3 -> 3.15 us cross-domain). The flag protocol pays release-store + flag poll per direction;
  its cost grows with payload because the release has to wait for all payload stores to be acknowledged.
- *But against software Lamport (the actual pre-Rubin alternative the README describes) hw Lamport is slower for
  small payloads*: 64 B-1 KB sw Lamport is 0.8-1.0 us RTT (same domain) vs 1.8 us for hw. The hw path's poll
  granularity is a whole bulk-copy + mbarrier completion round trip (~300 ns; it needs ~3-4 tries per slot), while
  the sw poll is a single `ld.relaxed.gpu.v4`. hw Lamport wins only at 4 KB cross-domain (3.15 vs 4.11 us,
  1.3x) and ties at 4 KB same-domain (2.6 us both), where the sw receiver needs 8 dependent spin loops per lane
  (each lane owns 8 chunks) and one TMA fetches the whole payload. hw Lamport's RTT is nearly flat in payload
  (1.80 -> 2.57 us from 64 B to 4 KB); sw and flag grow.
- So the README's "Saves ... the consumer's register check" is real but the register check is cheap; the hw
  scheme's benefits are flatter scaling with payload, data landing directly in smem (one instruction from one
  thread), and lower cross-domain sensitivity — not lower minimum latency.
- Cross-domain hand-off (peer in the other locality domain) adds ~0.5 us RTT (flag, 64 B) to 2 us (flag, 4 KB);
  hw Lamport is least sensitive (+0.24 us at 64 B, +0.58 us at 4 KB).

**Caveats.** The sw Lamport receiver spins chunk-by-chunk (issue next chunk's poll only after the previous chunk is
valid); a variant issuing all chunk loads first and re-polling only the invalid ones would likely improve its 4 KB
numbers, i.e. the 4 KB hw advantage over sw may shrink. The hw receiver re-issues the full copy on any invalid chunk.
The flag variant uses `st.release.gpu` (fence + store); a `red.release` or `fence.acq_rel.gpu`+relaxed store would
be similar. Two concurrently-resident *kernels* were not tried (TIRx launches on the default stream); the
two-CTA in-grid setup measures the same SM-to-SM path.

## 2c. Restricted bulk wait (`b5_fences.py bulkwait`)

**What.** One thread loops ITER=2000 times: `cp.async.bulk.global.shared::cta.bulk_group` of S bytes (from the
same smem tile to one of 64 global slots), `commit_group`, then `wait_group D` in one of three forms: plain,
`.read`, `.sync_restrict::proxy::async`. D=0 waits for the store just issued (fully serialized); D=1 keeps one store
in flight (double-buffered epilogue). cycles/iteration from %clock64 (median of 5 launches, spread 0.0 cycles).
All destination slots verified.

| D | S (B) | plain `wait_group` | `.read` | `.sync_restrict::proxy::async` |
|---|---|---|---|---|
| 0 | 128 | 47.26 | 46.26 | 46.26 |
| 0 | 1024 | 78.13 | 77.13 | 77.13 |
| 0 | 4096 | 174.13 | 173.13 | 173.13 |
| 0 | 16384 | 558.13 | 557.13 | 557.13 |
| 1 | 128 | 25.14 | 24.58 | 24.58 |
| 1 | 1024 | 40.14 | 39.64 | 39.64 |
| 1 | 4096 | 129.04 | 129.04 | 129.04 |
| 1 | 16384 | 513.04 | 513.04 | 513.04 |

**Conclusion: no measurable gain** (README claim "allowed to be cheaper" not observed). The restricted wait is
exactly as fast as `.read`; both are 0.5-1 cycle faster than the plain wait, i.e. noise-level. On VR200 the plain
`wait_group` also returns as soon as the smem source has been read (cost scales with S at ~29 cycles/KB, the
smem-read rate of the bulk engine), so there is no "writes performed" latency left for the restricted form to
remove in this pattern. Caveat: only the issuing thread's wait cost is measured; any benefit would be in what
the hardware lets later generic accesses overlap with, which a single-thread loop does not exercise.

## 2a. Fence costs (`b5_fences.py lat`; SASS check `b5_fences_sass.cu`)

**What.** One CTA (32 or 128 threads), every thread runs ITER=2000 x `{PRE; FENCE}` between two %clock64 reads
(second of two passes, median of 5 launches). PRE: none, `ld.shared.v4` (lds), `st.shared.v4` (sts),
`ld.global.v4` (ldg, L1 hit), `st.global.v4` (stg). Table = cycles per iteration (the `none` row is the PRE-only
loop; subtract it for the fence alone; with PRE=none the empty loop is compiled away so the number is the fence
plus ~2.5 cycles of loop overhead). (±x) = half the min-max spread when > 1 cycle.
TIRx exposure: `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster`,
`...::shared::cta.cluster`, `fence.proxy.alias.release.sys` and `fence.proxy.alias.acquire.sys` are **not
accepted by `T.ptx[...]`** (the typed table only has `fence.proxy.{alias,async}{.space}`, the `fabric` alias
variants and `fence.alias.sync_restrict::read.release.sys`; error: "'async::generic' is not a valid modifier for
'fence'"). They were emitted verbatim through `T.cuda.func_call(name, <inline-asm source>)` (rows async_rdrel,
async_rel_cta, alias_rel_sys, alias_acq_sys).

| fence | none, 32 thr | lds, 32 thr | sts, 32 thr | ldg, 32 thr | stg, 32 thr | lds, 128 thr | ldg, 128 thr | stg, 128 thr |
|---|---|---|---|---|---|---|---|---|
| none | 0.0 | 0.01 | 9.94 | 0.01 | 11.98 | 0.01 | 0.02 | 20.57 |
| proxy_async | 122.27 | 122.08 | 136.27 | 122.2 | 338.11 | 125.14 | 125.25 | 423.22 |
| proxy_async_cta | 12.12 (±3) | 12.14 (±3) | 18.4 (±6) | 12.13 (±3) | 18.45 (±6) | 17.06 (±2) | 17.07 (±2) | 51.37 (±3) |
| proxy_alias | 2082.1 | 2082.24 (±3) | 2086.52 | 2082.09 | 2087.11 | 2086.94 | 2086.71 | 2135.0 |
| alias_rdrel_sys | 2.67 | 2.69 | 12.32 (±4) | 2.84 | 12.32 (±4) | 2.69 | 2.83 | 21.11 (±19) |
| acqrel_cta | 12.12 (±4) | 12.14 (±3) | 42.74 (±13) | 12.28 (±3) | 42.76 (±13) | 15.89 (±2) | 16.06 (±2) | 61.17 (±8) |
| acqrel_gpu | 243.26 | 243.08 | 259.25 | 243.2 | 461.19 | 246.15 | 246.41 | 874.14 |
| acqrel_sys | 2155.12 | 2155.05 | 2171.05 | 2155.02 | 2195.54 | 2159.13 | 2159.0 (±77) | 2257.16 |
| release_sys | 2153.68 | 2154.26 | 2166.26 | 2153.62 | 2187.87 | 2153.69 | 2153.53 | 2244.25 (±6) |
| acquire_sys | 4.49 | 4.55 | 12.31 (±4) | 4.7 | 15.99 (±2) | 16.56 | 16.72 | 64.02 |
| async_rdrel | 2.67 | 2.69 | 12.32 (±4) | 2.84 | 12.31 (±4) | 2.69 | 2.83 | 21.11 (±19) |
| async_rel_cta | 12.12 (±3) | 12.14 (±3) | 18.4 (±6) | 12.14 (±4) | 18.4 (±6) | 17.06 (±2) | 17.1 (±2) | 53.46 |
| alias_rel_sys | 2031.76 | 2031.77 (±56) | 2043.0 (±31) | 2031.52 (±73) | 2065.72 | 2031.36 | 2031.45 | 2122.35 |
| alias_acq_sys | 4.49 | 4.49 | 12.31 (±4) | 4.49 | 16.04 (±2) | 16.44 | 16.48 | 64.17 |

SASS (nvcc 13.5, sm_107a; `ld.shared.v4; FENCE; st.global`, `cuobjdump -sass`):

| PTX fence | SASS |
|---|---|
| `fence.proxy.async` | `MEMBAR.ALL.GPU; FENCE.VIEW.ASYNC.S` |
| `fence.proxy.async.shared::cta` | `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` |
| `fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster` | `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` |
| `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` | **nothing** (only the scoreboard wait on the prior load) |
| `fence.proxy.alias` | `MEMBAR.SC.GPU; MEMBAR.SC.SYS; CCTL.IVALL` |
| `fence.proxy.alias.release.sys` | `MEMBAR.ALL.SYS` |
| `fence.proxy.alias.acquire.sys` | `CCTL.IVALL` |
| `fence.alias.sync_restrict::read.release.sys` | **nothing** |
| `fence.acq_rel.sys` | `MEMBAR.ALL.SYS; ERRBAR; CGAERRBAR; CCTL.IVALL` |
| `fence.acquire.sys` | `CCTL.IVALL` |

**Conclusions.**
- *Read-only async release (README "cheap way to satisfy S15"): confirmed, and stronger than claimed.* It costs
  ~2.7 cycles (no SASS instruction) vs **122 cycles** for the full `fence.proxy.async` (MEMBAR.GPU) and ~12-18 cycles
  for the `.shared::cta`-scoped `fence.proxy.async` (MEMBAR.CTA), which is what CUTLASS-style code would use.
  So vs the CTA-scoped fence the per-fence saving is ~10-15 cycles; vs the unscoped one ~120 (338 with stores in
  flight).
- *One-sided alias fences: confirmed for the acquire side and the read-only release; the release-only form saves
  little.* `fence.proxy.alias` (bidirectional) ~2080 cycles; `fence.proxy.alias.release.sys` ~2030 (it is still a
  `MEMBAR.ALL.SYS`, ~2.5% cheaper); `fence.proxy.alias.acquire.sys` ~4.5 cycles (cache invalidate only);
  `fence.alias.sync_restrict::read.release.sys` ~2.7 cycles (no instruction) — i.e. the "I only read your partials"
  release is ~770x cheaper than the bidirectional fence. Note `.sys` MEMBARs are ~2000 cycles on this system
  (VR200 in an NVL72 node) vs 243 for `fence.acq_rel.gpu`.
