# G4 data-movement microbenchmarks on VR200 (agent "move")

Device: NVIDIA VR NVL72 ES (sm_107, 200 SMs, L2 = 112 MiB), CUDA 13.5 container, GPU index 2.
Files: `b4_tma_override.py`, `b4_multicast.py`, `b4_l2_priority.py`, `b4_gather.py`, helpers `b4_util.py`
(CUtensorMap encoding via libcuda, `%globaltimer` in-kernel timing, L2 flush).

Timing note: a TIRx launch from Python costs ~9 us on this host (event timing of back-to-back launches
floors at ~9 us), which hides small kernels. B1-B3 therefore time **inside the kernel**: every CTA writes
`%globaltimer` at entry and exit, duration = max(exit) - min(entry), median of 20-30 launches, each config
measured 2-3 times (spread shown when > 0.05 us). B4 kernels run for milliseconds and use CUDA events.

## B1. TMA instruction-level override vs device tensormap rewrite vs host descriptors

**What / why it isolates the feature.** `b4_tma_override.py`: MoE-style ragged gather. G groups, each with a
random row count in [rows/2, rows] (rows = 128-byte fp32 rows) inside one packed pool; every group is copied
tile by tile (16 x 32 fp32 = 2 KB TMA boxes) into a tile-padded output slab, and TMA must zero-fill rows past
the group's end (pool tail poisoned with 1000.0). One warp per CTA, 2-stage pipeline over a flattened
(group, tile) work list: the load (and any descriptor work) for item i+1 is issued before waiting on item i.
The three variants differ only in how the load gets the group's base address and row count:
- `host` (SM90/SM100): G descriptors encoded on the host (`cuTensorMapEncodeTiled`), stored in a global
  array, load through `&descs[g]` with coordinate (0, 16t).
- `rewrite` (SM90/SM100): one host descriptor; on a group switch the warp copies it to smem,
  `tensormap.replace` global_address (`.alloc_large`) + global_dim[1], `tensormap.cp_fenceproxy` (release)
  to a per-group global slot, `fence.proxy.tensormap::generic.acquire.gpu`, then loads through the slot.
- `override` (SM107): one by-value descriptor; every load is
  `cp.async.bulk.tensor.2d...tile...override::global_address.override::global_dim_stride` with the tile
  address and remaining rows (coordinates 0).

`CTAs=1`: one CTA walks all groups (pure per-group-switch latency). `CTAs=G`: one group per CTA.
All variants produce bit-identical output equal to the NumPy reference (`correct` = True in every row).

**Results (L2-warm: same descriptors/data reused across launches; median us of in-kernel time).**

| G | rows/group (max) | CTAs | tiles | host us | rewrite us | override us | override/host | override/rewrite | ns/group host / rewrite / override | correct |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 1 | 1 | 8 | 2.880 | 8.448 | 3.104 | 1.08 | 0.37 | 360 / 1056 / 388 | True |
| 8 | 1 | 8 | 8 | 1.184 | 2.144 | 1.280 | 1.08 | 0.60 | 148 / 268 / 160 | True |
| 8 | 4 | 1 | 8 | 2.880 | 8.384 | 3.104 | 1.08 | 0.37 | 360 / 1048 / 388 | True |
| 8 | 4 | 8 | 8 | 1.216 | 2.080 | 1.280 | 1.05 | 0.62 | 152 / 260 / 160 | True |
| 8 | 16 | 1 | 8 | 2.880 | 8.160 | 3.136 | 1.09 | 0.38 | 360 / 1020 / 392 | True |
| 8 | 16 | 8 | 8 | 1.152 | 2.144 | 1.216 | 1.06 | 0.57 | 144 / 268 / 152 | True |
| 8 | 64 | 1 | 25 | 7.936 | 15.168 | 8.896 | 1.12 | 0.59 | 992 / 1896 / 1112 | True |
| 8 | 64 | 8 | 25 | 1.728 | 2.816 | 1.888 | 1.09 | 0.67 | 216 / 352 / 236 | True |
| 8 | 128 | 1 | 49 | 14.528 | 23.264 | 16.672 | 1.15 | 0.72 | 1816 / 2908 / 2084 | True |
| 8 | 128 | 8 | 49 | 2.784 | 4.096 | 3.136 | 1.13 | 0.77 | 348 / 512 / 392 | True |
| 32 | 1 | 1 | 32 | 10.048 | 31.712 | 11.584 | 1.15 | 0.37 | 314 / 991 / 362 | True |
| 32 | 1 | 32 | 32 | 1.184 | 2.192 | 1.216 | 1.03 | 0.55 | 37 / 68 / 38 | True |
| 32 | 4 | 1 | 32 | 10.080 | 29.024 | 11.616 | 1.15 | 0.40 | 315 / 907 / 363 | True |
| 32 | 4 | 32 | 32 | 1.184 | 2.208 | 1.216 | 1.03 | 0.55 | 37 / 69 / 38 | True |
| 32 | 16 | 1 | 32 | 10.112 | 24.480 | 11.488 | 1.14 | 0.47 | 316 / 765 / 359 | True |
| 32 | 16 | 32 | 32 | 1.152 | 2.240 | 1.216 | 1.06 | 0.54 | 36 / 70 / 38 | True |
| 32 | 64 | 1 | 113 | 33.376 | 62.240 | 38.080 | 1.14 | 0.61 | 1043 / 1945 / 1190 | True |
| 32 | 64 | 32 | 113 | 1.920 | 3.136 | 2.112 | 1.10 | 0.67 | 60 / 98 / 66 | True |
| 32 | 128 | 1 | 213 | 61.664 | 94.496 | 71.168 | 1.15 | 0.75 | 1927 / 2953 / 2224 | True |
| 32 | 128 | 32 | 213 | 3.008 | 4.448 | 3.360 | 1.12 | 0.76 | 94 / 139 / 105 | True |
| 128 | 1 | 1 | 128 | 38.272 | 109.952 | 44.464 | 1.16 | 0.40 | 299 / 859 / 347 | True |
| 128 | 1 | 128 | 128 | 1.216 | 2.272 | 1.248 | 1.03 | 0.55 | 10 / 18 / 10 | True |
| 128 | 4 | 1 | 128 | 38.368 | 110.112 | 44.704 | 1.17 | 0.41 | 300 / 860 / 349 | True |
| 128 | 4 | 128 | 128 | 1.184 | 2.272 | 1.248 | 1.05 | 0.55 | 9 / 18 / 10 | True |
| 128 | 16 | 1 | 128 | 38.400 | 110.112 | 44.704 | 1.16 | 0.41 | 300 / 860 / 349 | True |
| 128 | 16 | 128 | 128 | 1.184 | 2.272 | 1.248 | 1.05 | 0.55 | 9 / 18 / 10 | True |
| 128 | 64 | 1 | 446 | 130.304 | 225.264 | 150.144 | 1.15 | 0.67 | 1018 / 1760 / 1173 | True |
| 128 | 64 | 128 | 446 | 1.952 | 3.200 (3.168-3.232) | 2.112 | 1.08 | 0.66 | 15 / 25 / 16 | True |
| 128 | 128 | 1 | 837 | 241.024 | 355.600 | 278.992 | 1.16 | 0.78 | 1883 / 2778 / 2180 | True |
| 128 | 128 | 128 | 837 | 3.008 | 4.368 | 3.360 | 1.12 | 0.77 | 24 / 34 / 26 | True |
| 256 | 1 | 1 | 256 | 76.832 | 225.264 | 89.280 | 1.16 | 0.40 | 300 / 880 / 349 | True |
| 256 | 1 | 256 | 256 | 1.248 | 2.368 | 1.344 | 1.08 | 0.57 | 5 / 9 / 5 | True |
| 256 | 4 | 1 | 256 | 76.512 | 227.408 | 89.856 | 1.17 | 0.40 | 299 / 888 / 351 | True |
| 256 | 4 | 256 | 256 | 1.280 | 2.368 | 1.344 | 1.05 | 0.57 | 5 / 9 / 5 | True |
| 256 | 16 | 1 | 256 | 76.960 | 220.544 | 89.984 | 1.17 | 0.41 | 301 / 862 / 352 | True |
| 256 | 16 | 256 | 256 | 1.248 | 2.624 | 1.312 | 1.05 | 0.50 | 5 / 10 / 5 | True |
| 256 | 64 | 1 | 889 | 259.808 | 449.568 (449.552-449.616) | 299.232 | 1.15 | 0.67 | 1015 / 1756 / 1169 | True |
| 256 | 64 | 256 | 889 | 2.016 | 3.344 (3.328-3.408) | 2.176 | 1.08 | 0.65 | 8 / 13 / 8 | True |
| 256 | 128 | 1 | 1677 | 483.232 (483.200-483.264) | 714.528 (714.496-714.560) | 558.976 (558.912-558.992) | 1.16 | 0.78 | 1888 / 2791 / 2184 | True |
| 256 | 128 | 256 | 1677 | 3.104 | 4.832 | 3.456 | 1.11 | 0.72 | 12 / 19 / 14 | True |

**Results (L2-cold: 512 MB buffer overwritten before every launch, so the host descriptor array, the
by-value param descriptor, the rewrite source and the data all start in HBM).** `python b4_tma_override.py --cold`

| G | rows/group (max) | CTAs | tiles | host us | rewrite us | override us | override/host | override/rewrite | ns/group host / rewrite / override | correct |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 1 | 1 | 32 | 19.968 (19.840-19.968) | 37.696 (37.520-37.696) | 13.680 (13.600-13.680) | 0.69 | 0.36 | 624 / 1178 / 428 | True |
| 32 | 1 | 32 | 32 | 2.736 | 4.288 (4.128-4.288) | 2.928 | 1.07 | 0.68 | 86 / 134 / 92 | True |
| 32 | 16 | 1 | 32 | 23.344 (23.280-23.344) | 41.088 (40.992-41.088) | 18.512 | 0.79 | 0.45 | 730 / 1284 / 578 | True |
| 32 | 16 | 32 | 32 | 3.200 | 4.368 | 3.008 (2.848-3.008) | 0.94 | 0.69 | 100 / 136 / 94 | True |
| 32 | 128 | 1 | 213 | 116.608 (116.048-116.608) | 143.648 (142.656-143.648) | 111.648 (111.072-111.648) | 0.96 | 0.78 | 3644 / 4489 / 3489 | True |
| 32 | 128 | 32 | 213 | 6.464 (6.384-6.464) | 7.776 (7.664-7.776) | 6.480 | 1.00 | 0.83 | 202 / 243 / 202 | True |
| 256 | 1 | 1 | 256 | 138.368 (138.192-138.368) | 296.816 (296.688-296.816) | 104.960 (104.448-104.960) | 0.76 | 0.35 | 540 / 1159 / 410 | True |
| 256 | 1 | 256 | 256 | 3.136 (3.040-3.136) | 4.752 | 3.104 | 0.99 | 0.65 | 12 / 19 / 12 | True |
| 256 | 16 | 1 | 256 | 189.936 (189.856-189.936) | 298.880 | 137.760 (137.456-137.760) | 0.73 | 0.46 | 742 / 1168 / 538 | True |
| 256 | 16 | 256 | 256 | 3.552 (3.296-3.552) | 4.864 (4.784-4.864) | 3.200 | 0.90 | 0.66 | 14 / 19 / 12 | True |
| 256 | 128 | 1 | 1677 | 920.848 (920.368-920.848) | 1083.936 (1082.640-1083.936) | 864.704 (863.744-864.704) | 0.94 | 0.80 | 3597 / 4234 / 3378 | True |
| 256 | 128 | 256 | 1677 | 7.312 | 8.544 (8.416-8.544) | 7.488 (7.248-7.488) | 1.02 | 0.88 | 29 / 33 / 29 | True |

**Conclusion.**
- **Override vs device-side rewrite: claim confirmed.** The rewrite path (smem copy + 2x `tensormap.replace` +
  `cp_fenceproxy` + acquire fence + TMA re-fetch of the fresh descriptor) costs ~550-700 ns per group switch on
  the critical path (serial: ~860-1060 ns/group vs ~350 ns/group with override, warm; 1160-1180 vs 410-430 ns
  cold). Override is 2.2-2.8x faster for 1-16-row groups and still 1.25-1.3x faster at 128 rows/group
  (8 tiles per switch). With one group per CTA (all in parallel) the switch cost appears once:
  ~1.0-1.3 us of the 2-5 us kernel (override 0.55-0.88x of rewrite).
- **Override vs one host descriptor per group: depends on whether the per-group descriptors are cached.**
  - Warm (the same G descriptors reused launch after launch, so they sit in L2 / the descriptor cache):
    override is **slower**, by 5-17%. The serial per-tile cost with override is ~330-345 ns vs ~290 ns with a
    cached descriptor, i.e. an override load seems to add ~45 ns latency per TMA issue (consistent across
    all G and row counts; with 1 group per CTA the gap is 0.03-0.35 us).
  - Cold (first touch of the descriptors in the launch): override **wins** for small groups: 0.69-0.79x of
    host time for 1-16 rows/group with the groups walked serially (saves ~130-200 ns per group = a
    descriptor miss to HBM), ~0.94-0.96x at 128 rows/group, and parity (0.90-1.07x) when every group gets
    its own CTA (the misses overlap).
  So the README's "removes the descriptor fetch miss" holds; the win "grows with the number of groups and
  shrinks with group size" holds in the cold case (per-group saving constant, so total saving grows with G);
  but against warm, cached host descriptors override is a small loss, not a gain.
- **Host-side setup.** Encoding G descriptors costs one `cuTensorMapEncodeTiled` per group plus an H2D
  copy; from Python with ctypes this measured ~20-30 us per descriptor (G=256: ~4-7 ms; dominated by Python,
  so only an upper bound) and must be redone whenever group bases/sizes change (every MoE step). Override needs
  none of it: one descriptor for all steps.

**Caveats.** The pipeline is shallow (one warp, 2 stages, 2 KB tiles) so the serial numbers are latency-bound
by design: they show the per-switch cost, not the cost in a GEMM where it can hide behind MMA. The rewrite
variant could be hoisted (rewrite all of a CTA's descriptors in a prologue, as CUTLASS does), which would move
most of its cost off the per-group path; not measured. `prefetch.tensormap` for the host descriptors was not
tried (it could hide the cold miss). Rows per group are random in [rows/2, rows].

Raw JSON lines: run `python b4_tma_override.py` / `--cold` (the tables above are their full output).

## B2. Multicast: one shared B tile stream, cluster of 8

**What / why.** `b4_multicast.py`: every CTA of a cluster of 8 consumes the same stream of 256 B tiles
(8 KB = 32 rows x 64 fp32 each; `--kb=` changes rows per tile), 4-16-stage full/empty ring, warp 0 producer,
warp 1 consumer (sums a 32-element column per tile; checked against torch). All clusters read the same B
(L2-resident), so without multicast L2->SM traffic is 8x the multicast one. Variants:
- `local`: each CTA TMA-loads the whole tile; local `mbarrier.arrive` release (empty count 1).
- `mc16`: CTA r loads 1/8 of the tile and multicasts it with the SM90/SM100 `.multicast::cluster` (16-bit mask).
- `mc32`: same with SM107 `.multicast::cluster::32b`.
  Both release a stage to all 8 producers with the SM107 `mbarrier.arrive.release.cluster.shared::cluster.multicast::cluster::32b`
  (empty count 8), the spelling used in `kernels/g4_multicast32.py`.
- diagnostics: `mc32_relaxed` (same, but the multicast arrive is `.relaxed.cluster`), `mc32_remote`
  (SM90-style release: lane j does `mapa` + `mbarrier.arrive.release.cluster.shared::cluster` on CTA j),
  `local_mcarrive` / `local_mcarrive_relaxed` (local loads, but the release is the multicast arrive aimed at
  the CTA itself, to time the arrive alone).
Time = in-kernel `%globaltimer` span; GB/s columns are computed from bytes (smem fill = bytes landed in all
CTAs' smem; L2->SM = bytes TMA requested from L2: /8 for multicast). All variants correct.

**Results (8 KB tiles, 256 k-steps).**

| file | stages | clusters (CTAs) | variant | us (min-max) | smem fill GB/s | L2->SM read GB/s (computed) | correct |
|---|---|---|---|---|---|---|---|
| b2_run2 | 4 | 1 (8) | local | 30.7 (30.5-31.0) | 546 | 546 | True |
| b2_run2 | 4 | 1 (8) | mc16 | 136.9 (134.9-139.8) | 122 | 15 | True |
| b2_run2 | 4 | 1 (8) | mc32 | 136.4 (135.2-139.0) | 123 | 15 | True |
| b2_run2 | 4 | 25 (200) | local | 35.7 (35.4-36.0) | 11755 | 11755 | True |
| b2_run2 | 4 | 25 (200) | mc16 | 173.4 (172.4-175.1) | 2418 | 302 | True |
| b2_run2 | 4 | 25 (200) | mc32 | 173.5 (172.4-174.6) | 2417 | 302 | True |
| b2_run2 | 8 | 1 (8) | local | 32.1 (32.0-32.1) | 523 | 523 | True |
| b2_run2 | 8 | 1 (8) | mc16 | 134.0 (132.4-134.8) | 125 | 16 | True |
| b2_run2 | 8 | 1 (8) | mc32 | 134.0 (132.3-135.3) | 125 | 16 | True |
| b2_run2 | 8 | 25 (200) | local | 33.7 (33.4-34.0) | 12442 | 12442 | True |
| b2_run2 | 8 | 25 (200) | mc16 | 170.5 (169.2-172.9) | 2460 | 308 | True |
| b2_run2 | 8 | 25 (200) | mc32 | 170.5 (168.7-171.7) | 2459 | 307 | True |
| b2_run2 | 16 | 1 (8) | local | 31.0 (30.9-31.1) | 542 | 542 | True |
| b2_run2 | 16 | 1 (8) | mc16 | 133.3 (131.8-134.7) | 126 | 16 | True |
| b2_run2 | 16 | 1 (8) | mc32 | 132.8 (132.0-134.9) | 126 | 16 | True |
| b2_run2 | 16 | 25 (200) | local | 63.3 (63.2-63.6) | 6622 | 6622 | True |
| b2_run2 | 16 | 25 (200) | mc16 | 269.7 (268.1-271.9) | 1555 | 194 | True |
| b2_run2 | 16 | 25 (200) | mc32 | 270.1 (268.4-271.6) | 1553 | 194 | True |
| b2_run3 | 4 | 1 (8) | local | 30.8 (30.6-31.6) | 545 | 545 | True |
| b2_run3 | 4 | 1 (8) | local_mcarrive | 152.0 (151.8-152.2) | 110 | 110 | True |
| b2_run3 | 4 | 1 (8) | local_mcarrive_relaxed | 38.2 (38.1-38.4) | 439 | 439 | True |
| b2_run3 | 4 | 1 (8) | mc16 | 136.7 (135.3-139.8) | 123 | 15 | True |
| b2_run3 | 4 | 1 (8) | mc32 | 137.1 (135.1-139.0) | 122 | 15 | True |
| b2_run3 | 4 | 1 (8) | mc32_relaxed | 49.2 (49.2-49.4) | 341 | 43 | True |
| b2_run3 | 4 | 1 (8) | mc32_remote | 145.3 (143.9-147.6) | 116 | 14 | True |
| b2_run3 | 4 | 25 (200) | local | 35.8 (35.4-36.1) | 11724 | 11724 | True |
| b2_run3 | 4 | 25 (200) | local_mcarrive | 184.2 (183.5-185.4) | 2277 | 2277 | True |
| b2_run3 | 4 | 25 (200) | local_mcarrive_relaxed | 40.4 (40.2-41.5) | 10386 | 10386 | True |
| b2_run3 | 4 | 25 (200) | mc16 | 173.5 (172.7-174.7) | 2417 | 302 | True |
| b2_run3 | 4 | 25 (200) | mc32 | 173.2 (172.5-174.7) | 2422 | 303 | True |
| b2_run3 | 4 | 25 (200) | mc32_relaxed | 50.0 (49.9-50.0) | 8391 | 1049 | True |
| b2_run3 | 4 | 25 (200) | mc32_remote | 179.0 (177.1-181.3) | 2343 | 293 | True |

**Observations so far.**
- `mc16` and `mc32` are indistinguishable at cluster 8 (within 0.5%): the 32-bit mask form costs nothing
  extra. That is the only cluster size where both run (see the cluster probe below), so a 32b-specific gain
  cannot be measured on this device through TIRx.
- Multicast is **4-5x slower** than local loads here, and the cause is the release, not the multicast load:
  `local_mcarrive` (local loads + one `mbarrier.arrive.release.cluster...multicast::cluster::32b` to itself
  per step) is as slow as `mc32` (152 vs 137 us at 1 cluster), while the same arrive with `.relaxed.cluster`
  costs little (38 us vs 31 us). A `.release.cluster` arrive costs ~0.45-0.55 us per call and serializes the
  consumer; the SM90-style 8 remote arrives (`mc32_remote`) are just as slow (145/179 us). With
  `.relaxed.cluster` the multicast stream runs at 49-50 us, still slower than `local` (31-36 us).
- No L2-bandwidth win: `local` is not L2-bound in this configuration (its time is ~flat from 8 to 200 CTAs:
  30.8 -> 35.8 us, 11.7 TB/s of L2->SM delivered at 200 CTAs), so cutting L2 reads 8x cannot help, while
  multicast adds cross-CTA synchronization (every producer waits for all 8 consumers).

## B3. L2 priority: keep reused weights resident while streaming activations

**What / why.** `b4_l2_priority.py`: one single-warp CTA per SM (200), 6 rounds. Each round every CTA
bulk-copies (`cp.async.bulk` global->smem, 16 KB chunks, 8-stage ring) its slice of the weights W (same bytes
every round), then a fresh slice of activations (112.5 MiB = 1x L2 per round, never reused; 675 MiB total).
A 32-word checksum per chunk is compared with torch (all `correct`). L2 is flushed (512 MB write) before every
launch, so round 0 reads W from HBM and later rounds hit only if W survived. Variants differ only in hints:
`none`; `ef_stream` (activation loads carry a `createpolicy.fractional.L2::evict_first` cache_hint);
`el_load` (SM90/SM100 way: weight loads carry an evict_last cache_hint); `el_prefetch` (SM107: at kernel start
`cp.async.bulk.prefetch.L2.global.L2::evict_last` over the CTA's W slice, plain weight loads); and the `+ef`
combinations. Every evict_last variant ends with `applypriority.async.bulk.global.bulk_group.L2::evict_normal`
over its W slice. HBM proxy: Nsight Compute L2 lookup hit/miss sectors for the kernel's loads
(`python b4_ncu.py l2prio b4_l2_priority.py --once`; `dram__bytes_read` reports n/a on this ES part).
If every reuse hit, the weight hits would be 5/6 of the weight sectors (0.25: 4.6 M, 0.5: 9.2 M, 0.75: 13.8 M,
1.0: 18.4 M sectors).


*default L2 configuration (persisting set-aside = 0)* -- in-kernel us (best of 2 runs x median of 10 launches; both run medians in the raw data agree within ~1%)

| W / L2 | W MB | none | ef_stream | el_load | el_prefetch | el_load+ef | el_prefetch+ef | best vs none |
|---|---|---|---|---|---|---|---|---|
| 0.25 | 28.1 | 97.9 | 87.2 | 93.6 | 89.1 | 87.2 | 86.9 | el_prefetch+ef 0.89x |
| 0.5 | 56.2 | 114.9 | 98.6 | 115.0 | 107.5 | 99.3 | 101.3 | ef_stream 0.86x |
| 0.75 | 84.4 | 133.5 | 125.8 | 135.2 | 131.5 | 128.4 | 128.8 | ef_stream 0.94x |
| 1.0 | 112.5 | 149.1 | 150.0 | 151.6 | 151.0 | 151.3 | 151.6 | none 1.00x |

*persisting-L2 set-aside raised to the device max (70 MiB) with cudaDeviceSetLimit* -- in-kernel us (best of 2 runs x median of 10 launches; both run medians in the raw data agree within ~1%)

| W / L2 | W MB | none | ef_stream | el_load | el_prefetch | el_load+ef | el_prefetch+ef | best vs none |
|---|---|---|---|---|---|---|---|---|
| 0.25 | 28.1 | 141.2 | 127.8 | 125.2 | 123.8 | 127.7 | 127.7 | el_prefetch 0.88x |
| 0.5 | 56.2 | 167.2 | 135.0 | 136.2 | 132.3 | 134.1 | 132.1 | el_prefetch+ef 0.79x |
| 0.75 | 84.4 | 193.3 | 169.0 | 164.5 | 150.0 | 158.0 | 150.1 | el_prefetch 0.78x |
| 1.0 | 112.5 | 219.2 | 218.1 | 190.4 | 177.7 | 190.0 | 178.5 | el_prefetch 0.81x |

*Nsight Compute, default configuration, one launch per variant after an L2 flush:*

| W / L2 | variant | ncu kernel us | L2 read sectors (M) | L2 hit sectors (M) | hit % |
|---|---|---|---|---|---|
| 0.25 | none | 95.8 | 27.65 | 0.00 | 0.0 |
| 0.25 | ef_stream | 85.3 | 27.65 | 5.47 | 19.8 |
| 0.25 | el_load | 91.2 | 27.65 | 0.70 | 2.5 |
| 0.25 | el_prefetch | 88.9 | 27.65 | 2.13 | 7.7 |
| 0.25 | el_load+ef | 85.7 | 27.65 | 5.48 | 19.8 |
| 0.25 | el_prefetch+ef | 86.8 | 27.65 | 5.48 | 19.8 |
| 0.5 | none | 112.6 | 33.18 | 0.00 | 0.0 |
| 0.5 | ef_stream | 100.4 | 33.18 | 10.23 | 30.8 |
| 0.5 | el_load | 114.4 | 33.18 | 0.01 | 0.0 |
| 0.5 | el_prefetch | 108.5 | 33.18 | 2.53 | 7.6 |
| 0.5 | el_load+ef | 98.2 | 33.18 | 10.22 | 30.8 |
| 0.5 | el_prefetch+ef | 99.5 | 33.18 | 10.06 | 30.3 |
| 0.75 | none | 134.0 | 38.71 | 0.00 | 0.0 |
| 0.75 | ef_stream | 119.8 | 38.71 | 5.98 | 15.5 |
| 0.75 | el_load | 132.3 | 38.71 | 0.00 | 0.0 |
| 0.75 | el_prefetch | 132.0 | 38.71 | 2.78 | 7.2 |
| 0.75 | el_load+ef | 122.0 | 38.71 | 5.70 | 14.7 |
| 0.75 | el_prefetch+ef | 124.8 | 38.71 | 5.07 | 13.1 |
| 1.0 | none | 147.0 | 44.24 | 0.00 | 0.0 |
| 1.0 | ef_stream | 147.8 | 44.24 | 0.17 | 0.4 |
| 1.0 | el_load | 151.4 | 44.24 | 0.00 | 0.0 |
| 1.0 | el_prefetch | 150.2 | 44.24 | 2.38 | 5.4 |
| 1.0 | el_load+ef | 151.8 | 44.24 | 0.16 | 0.4 |
| 1.0 | el_prefetch+ef | 149.8 | 44.24 | 2.60 | 5.9 |

*Nsight Compute at W = 0.5 L2 with the persisting set-aside at 70 MiB:* hits (M sectors) none 0.06, ef_stream
11.01, el_load 4.65, el_prefetch 5.53, el_load+ef 10.95, el_prefetch+ef 10.99 (of 33.18 M read).

**Conclusion.**
- **Default configuration (what a kernel gets unless the host sets a persisting-L2 limit): the SM107
  evict_last bulk prefetch gives only partial protection, and evict_first on the stream does better.**
  Without hints the stream evicts W completely (0 hits, LRU-like). `el_load` (the SM100 way) retains
  almost nothing (0-0.7 M hits): with the default persisting set-aside of 0, an evict_last policy on loads
  is close to a no-op. `el_prefetch` retains a fixed ~2.1-2.8 M sectors (~70-90 MB of reuse hits over 5
  rounds) at every W size and saves 4-9% (0.25-0.5 L2), nothing at >=0.75. Marking the stream evict_first
  keeps all of W at 0.25-0.5 L2 (hits = full reuse) and is the best single hint (0.86-0.89x of `none`);
  adding the evict_last prefetch on top makes no further difference. At W = 1.0 L2 no variant helps.
- **With the persisting set-aside raised to its maximum (70 MiB)**, evict_last becomes effective and the
  SM107 prefetch is the best variant at every W size: 0.78-0.88x of `none`, and better than the SM100-style
  evict_last loads (e.g. W = 0.75: 150 vs 164 us; W = 1.0: 178 vs 190 us). **But** raising the set-aside
  slowed every variant by 30-45% versus the default configuration (none at W = 0.5: 167 vs 115 us; best:
  132 vs 99 us), so in absolute time the best configuration measured is the default one with evict_first on
  the stream.
- So the README claim "evict_last prefetch keeps reused weights resident and removes the HBM refetches" is
  **only partly observed**: the prefetch does set a priority that survives a 1x-L2 stream (unlike evict_last
  loads in the default configuration), but the effect is bounded (about 2.5 M sectors retained without a
  set-aside), and the same reuse is obtained more cheaply by demoting the stream. `applypriority` was used as
  the demotion step in every evict_last variant; its own effect (on a following kernel) was not measured.

**Caveats.** One stream/reuse pattern (weights read in full before each round's stream). L2 flush between
launches, so the numbers include a cold first round. Persisting-L2 behaviour on this ES part may differ from
production. ncu L2 hits include ~0.9 M stream-sector hits in the evict_first variants (hits exceed the
weight-only maximum at 0.25), so treat the hit counts as approximate.
