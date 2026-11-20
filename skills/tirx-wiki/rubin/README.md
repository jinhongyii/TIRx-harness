# Rubin (SM107) features in TIRx

Rubin (VR200, compute capability 10.7, targets `sm_107a` / `sm_107f`) adds
hardware features on top of Blackwell (SM100). The PTX ISA says what each new
instruction does, but not what it is for. This page explains each feature
from first principles, in four parts:

- **Problem**: which cost exists without the feature;
- **Saves**: what the feature removes, such as bytes, round trips, fences,
  instructions or registers;
- **Speeds up**: which part of a kernel gets faster as a result;
- **Needs / no gain when**: the preconditions, and when the feature buys
  nothing.

Each entry also gives the TIRx spelling and links to a runnable kernel in
[kernels/](kernels/). [STATUS.md](STATUS.md) records what TIRx and the
TIRx-harness checkers do with each kernel, and [findings/](findings/) has the
per-kernel detail.

The mechanisms come from the PTX ISA 9.5 and the CUDA Programming Guide.
Performance effects are first reasoned from the mechanism. The
[instruction-level costs](#instruction-level-costs-measured) below are the
primary measurements: latency, throughput, pipe and SASS of each Rubin
instruction next to the best SM100 sequence that does the same job. From
these numbers you can estimate the effect on your own kernel. The
**Measured** bullets inside each feature are whole-kernel A/B runs. They show
the effect in one example kernel only, because the feature's share of the
kernel differs from case to case. All measurements are from a VR200
engineering-sample part (200 SMs, 112 MiB L2); absolute numbers may differ on
production parts. Unmeasured performance claims stay `[VERIFY]`.

## Instruction-level costs (measured)

**Method.** Each number comes from a long timed loop: a dependent chain for
latency, and independent chains swept over ILP × warps for throughput. Two
timers bracket the same region in the same launch:
- `clock64` is the SM cycle counter (`CS2R SR_CLOCKLO`); two back-to-back
  reads cost 1 cycle;
- IKET (In-Kernel Event Tracing, `tvm_tirx.backend.cuda.iket`, which needs
  `nvidia-cutlass-dsl` ≥ 4.8 for sm_107; 4.7 fails) reports `%globaltimer`
  ns in 32 ns steps.

On every row both timers agree within 1%. The cycles/ns ratio is the SM
clock: about 1.71 GHz for ALU, memory and sync loops, and 1.55–1.57 GHz under
sustained MMA load. Cycles are therefore the primary unit. IKET resolves only
regions much longer than 32 ns, so single-op latencies below a few hundred
cycles rely on `clock64`.

Things that change the result are the code around the timer, not the timer
itself:
- clock reads placed between the phases of a poll serialize it (about 470
  cycles instead of 279 for a tight loop);
- the same fence costs about 15% less in a TIRx/NVRTC build than in an nvcc
  build;
- a plain `ld/st.shared` baseline may be removed by the compiler.

Compare rows within one build only. The SASS of every timed loop and
the raw data are in the results files:
[ALU](bench/results_isa_alu.md), [MMA](bench/results_isa_mma.md),
[data movement](bench/results_isa_move.md), [sync and placement](bench/results_isa_sync.md).

| Feature | Rubin instruction | Best SM100 sequence | What the numbers mean for a kernel |
|---|---|---|---|
| Mixed-precision packed math | bf16x2 FMA + rz add: latency 8.4 cyc, 31.6 words/clk/SM, 2 SASS | 19.3 cyc, 19.7/clk, 5 SASS | Faster when the FMA pipe or the dependency chain is the limit. No gain in a memory-bound kernel |
| Packed int8x4 add.sat/max/min/set.eq | 5.3 cyc, 122/clk/SM, 1 SASS, own integer pipe | 18–27 cyc, 8–21/clk | Large ALU saving; the kernel gains only if it is ALU-bound |
| `cvt.scaled::n1::ue8m0` | 14.4 cyc, F2FP pipe | 20.8 cyc (2 FMUL + cvt), same 16/clk measured | Shorter latency and 2 fewer FMA-pipe ops per pair. Throughput is set by F2FP either way |
| `sin/cos .2pi` | 18.1 cyc, 1 MUFU | 26.1 cyc (2 FMUL + MUFU), both 16/clk | Shorter latency only; MUFU throughput unchanged, shared with `ex2` |
| `ue5m3x2` convert | down 20.8 cyc, 9.1/clk; up 8.4 cyc | 28.8 cyc, 6.4/clk; up 20.3 cyc | Cheaper scale-factor conversion |
| `collector::b` (f16, M=128, ss) | N=64: 44.5, N=96: 48.0 cyc/MMA | 48.0, 56.0; same at N≥128 | Saves smem read bandwidth (128 B/clk). Helps only when smem reads, not math (N/2 cyc) or issue (~45 cyc), set the MMA rate |
| `decompress::lut::b` (FP8, K=64) | cycles per K element: 1.38 / 1.75 / 2.5 at N=64/128/256 | K=32: 1.5 / 2.0 / 4.0; dense K=64: 1.5 / 2.0 / 3.0 | Fastest FP8 MMA form per K and reads 41–58% of the smem bytes, on top of halving weight bytes from HBM |
| `kind::ti16` | same cyc/MMA and latency as f16 | `kind::i8` does not exist on sm_107 | The integer MMA on Rubin runs at the f16 rate |
| `commit.sync_restrict::...::mma::a` | A slot freed ~0 / ~40 / ~290 cyc earlier at N=64/128/256 (≥4 MMAs in flight) | plain commit | Worth it when A's ring is short and N is large. Issue it before the plain commit, because commits complete in order |
| TMA `.override::global_address` | +10 cyc latency (+20 with dim/stride); back-to-back ≈ plain TMA (~75 cyc per 2 KB from L2) | `tensormap.replace` + fenceproxy + acquire: ~470 extra cyc per retarget, mostly the acquire | Retargeting is nearly free. A cached per-group descriptor in global memory is also free after the first use (+580 cyc cold) |
| `multicast::cluster::32b` | same issue (51 cyc) and delivery as the 16-bit mask | 16-bit mask | Only needed for clusters above 16 (device max 28; TIRx can't set non-portable, S17) |
| multicast `mbarrier.arrive` (cluster 8) | release 253 cyc issue / 776 round trip; relaxed 12 / 535 | fence + 8 `mapa` arrives: 292 / 817; relaxed 48 / 573 | About 40 cycles per stage release. A `.release.cluster` arrive costs ~250 cyc to issue, so use one per stage, not per CTA |
| `ld.proxy::readonly` | warp-uniform address → `LDCU`: L1 18 cyc, L2 276, HBM 916 | `ld.global`/`.nc`: 37–39 / 291 / 943 | Gains only for warp-uniform addresses; per-thread addresses compile to plain `LDG` |
| `prefetch.L1::32B.valid_addr` | really fills L1 (`LDG.E.U8`); a load ≥400 cyc (L2) / ≥1200 cyc (HBM) later is an L1 hit | `prefetch.global.L1` (`CCTL.E.PF1`) never yields an L1 hit, only L2 | Use when the prefetch distance covers the source latency |
| L2 hints / `applypriority` | `.L2::cache_hint` adds 0 latency; `applypriority` 4 cyc per line; `createpolicy` 19 cyc once | — | Cost is negligible; the benefit depends on the L2 working set |
| Read-only async release fence | ~0 cyc (no SASS); 56 cyc with bulk stores in flight | `fence.proxy.async.shared::cta` 7 cyc; full `fence.proxy.async` 124 cyc | Matters only against the full fence; about the same as the CTA-scoped fence |
| `fence.proxy.alias.acquire.sys` | 4 cyc | bidirectional `fence.proxy.alias` 1782 cyc | Large saving on the acquire side. `release.sys` (1723 cyc) saves almost nothing |
| `wait_group.sync_restrict::proxy::async` | same SASS as `.read` (`DEPBAR.LE SB0`) | plain wait +1 cyc | No measurable difference, including for a following smem write or TMA load |
| Validity report on `cp.async.bulk` | +0 cyc on the copy; tight-loop poll ~280 cyc; report read 46.5 cyc (0 if folded into try_wait) | software Lamport poll ~555 cyc (≤1 KB); a warp scan of smem 252–436 cyc | About half the per-poll cost of software Lamport |
| Locality domains | HBM pointer chase: own domain 766 cyc | default allocation 947, other domain 1179; L2 hit 298 for all | About 180 cyc lower HBM latency than a default allocation, if compute is placed in the same domain |
| TMA latency (for oversized smem) | issue blocks ~47 cyc; completion ~330 cyc (L2), 700–1150 (HBM); one SM ~114 B/clk (L2), ~93 B/clk (HBM) | — | Stages needed ≈ bandwidth × latency / stage bytes. Beyond 227 KB this matters only when few SMs must sustain a large share of HBM bandwidth |
| TMEM 576 columns | alloc ~245 cyc, dealloc ~257 cyc, independent of size | exclusive 512 columns: same | Capacity only, no extra cost |

> **Scope.** This page covers features that matter inside one GPU.
> `fabric.*` and `multimem.*` (multi-GPU) are out of scope. `tcgen05.shift`,
> `.ashift`, `kind::i8` and `K=96` already exist on SM100/SM103 and are not
> Rubin features, although [kernels/g2_conv_ashift.py](kernels/g2_conv_ashift.py)
> exercises shift on SM107. A few PTX 9.4/9.5 additions also work on older
> targets; these are marked *(not SM107-only)*.

## Feature map

| Group | What it optimizes | Features |
|---|---|---|
| [G1](#g1-larger-on-chip-working-set) | On-chip capacity | [Oversized shared memory](#oversized-shared-memory-327kb-per-block), [576-column TMEM and `.exclusive` alloc](#576-column-tmem-and-exclusive-allocation) |
| [G2](#g2-tensor-core-operand-supply-and-formats) | Operand bandwidth and number formats of the tensor core | [`collector::b`](#collector-buffer-for-b-collectorb), [early A release on commit](#early-release-of-a-tcgen05commitsync_restrictsharedreadmmaa), [LUT-B decompression](#codebook-weights-decompresslutb), [UE5M3 scale](#ue5m3-scale-factors), [`kind::ti16`](#wider-integer-mma-kindti16), [`spcompress`](#structured-sparsity-compression-spcompress--spdecompress) |
| [G3](#g3-non-mma-arithmetic) | Softmax, epilogue, quantization and RoPE arithmetic | [Mixed-precision packed math](#mixed-precision-packed-arithmetic), [packed int8/int16](#packed-int8int16-arithmetic-and-compare), [scaled `cvt`](#scaled-conversion-cvtscaledn1ue8m0), [new `cvt` formats and modes](#new-conversion-formats-and-modes-ue5m3x2-rz-pzo), [`sin/cos .2pi`](#sincos-2pi), [`.noftz` reductions](#noftz-f32-atomics-and-reductions) |
| [G4](#g4-data-movement) | TMA issue cost, L2 traffic and cache residency | [TMA override](#tma-instruction-level-override), [`multicast::cluster::32b`](#32-bit-multicast-mask-multicastcluster32b), [`im2col_no_offs::w`](#im2col-stores-im2col_no_offsw), [`alloc_class`](#tensormap-allocation-class-alloc_class), [L2 priority controls](#l2-priority-controls-eviction_priority-on-bulk-prefetch-applypriority), [`prefetch .valid_addr`](#safe-l1-prefetch-prefetchvalid_addr-l132b), [`ld.proxy::readonly`](#read-only-proxy-loads-ldproxyreadonly) |
| [G5](#g5-synchronization-and-hand-off) | Synchronization latency | [TMA validity report](#tma-validity-report-hardware-lamport), [read-only release fence](#read-only-release-to-the-async-proxy), [alias acquire/release fences](#one-sided-alias-fences), [restricted bulk wait](#restricted-bulk-wait-wait_groupsync_restrictproxyasync) |
| [G6](#g6-placement) | Placement on a multi-die GPU | [Locality domains](#locality-domains), [per-CTA memory](#per-cta-global-memory) |

## Run the kernels

From a TIRx-harness checkout with `tirx-harness` installed:

```bash
PYTHONPATH=$PWD/tools python skills/tirx-wiki/rubin/run_checks.py            # all cases, no GPU
PYTHONPATH=$PWD/tools python skills/tirx-wiki/rubin/run_checks.py G2 --gpu   # one group, plus SM107 GPU
```

Each case is a `RubinCase` ([kernels/case.py](kernels/case.py)) with an
independent NumPy reference. The runner always runs Synccheck, Racecheck
and NumSim, and compares NumSim against the reference. With `--gpu`, it also
runs the kernel on the device, compares the GPU result against both the
reference and NumSim, and runs each case in its own process.

---

## G1 Larger on-chip working set

Most tile-pipelined kernels size two things from on-chip capacity:

- **How many stages are in flight.** To hide memory latency, bytes in flight
  per SM must reach bandwidth × latency.
- **How large a tile is.** A larger tile reuses each loaded byte for more
  FLOPs.

Rubin raises both limits.

### Oversized shared memory (327KB per block)
*CC 10.7, CUDA Programming Guide compute-capabilities table. Kernel:
[g1_oversized_smem.py](kernels/g1_oversized_smem.py).*

- **Problem.** On SM100 a block gets at most 227KB of shared memory. A
  pipeline whose stage is 32–64KB fits only 3–7 stages. If that is fewer
  than bandwidth × latency requires, the consumer stalls on every refill.
  Tile sizes face the same cap.
- **Saves.** Nothing is removed; the limit moves. SM107 has 328KB of shared
  memory per SM, and one block may use up to 327KB of it. That is about 44%
  more bytes for stages or larger tiles.
- **Speeds up.**
  - Latency-bound streaming loops such as GEMV, decode attention and
    weight-streaming GEMM: more stages keep more requests in flight.
  - Reuse-bound tiles: a larger tile does more FLOPs per byte loaded.
  - Kernels that need a large, smem-resident operand, such as attention
    with a large head dimension or a large K-panel.
- **Measured (VR200 ES, [bench/results_mma.md](bench/results_mma.md)).**
  - With all 200 SMs streaming 1GB, bandwidth flattens at about 9.7 TB/s
    from 3–4 stages of 32KB. 8–10 stages add nothing.
  - When fewer SMs must carry the bandwidth, 10 stages beat the best ring
    that fits in 227KB: +26% on 50 SMs and +24% on 25 SMs. With a heavier
    consumer the gain is +12–14%.
  - Setting the mode costs nothing.
  - Takeaway: extra stages pay off when bytes in flight *per SM* are the
    limit (few streaming SMs, or SMs shared with other work), not for a
    full-GPU streaming kernel.
- **Needs / no gain when.**
  - A 327KB block takes the whole SM's shared memory, so the design must be
    one CTA per SM.
  - It needs dynamic shared memory and an explicit opt-in:
    `cudaSharedMemoryModeAllowOversizedSharedMemory`, through the function
    or launch attribute.
  - No gain if the kernel already saturates bandwidth with fewer stages, if
    it relies on 2+ CTAs/SM for latency hiding, or if its data is in static
    shared memory (ptxas caps that at 227KB).
  - The unified L1/shared storage is finite, so taking more shared memory
    leaves less L1 `[VERIFY]`.
- **TIRx.**
  ```python
  T.device_entry(launch=T.cuda.LaunchConfig(grid=..., block=...,
      dynamic_smem_bytes=321 * 1024, shared_memory_mode="allow_oversized"))  # or "prefer_oversized"
  buf = T.alloc_tensor(ty_args=[T.Tensor((n,), "float32", scope="shared.dyn")])
  ```
  - The TIRx CUDA runtime must be built against CUDA ≥ 13.4 headers. The
    PyPI 0.1.0 wheel is built with 13.1 and drops the mode.
  - A tcgen05 operand placed at or above 256KB needs the SM107 15-bit
    descriptor start field; see STATUS S4/S5.

### 576-column TMEM and exclusive allocation
*`tcgen05.alloc.exclusive`, sm_107f, PTX 9.4 (§9.7.18.7.1). Kernel:
[g1_tmem576.py](kernels/g1_tmem576.py).*

- **Problem.**
  - Tensor memory holds the MMA accumulators, scale factors and A operands.
  - On SM100, an allocation is a power of two up to 512 columns. A
    128×N fp32 accumulator uses N columns, so N is capped at 512 per CTA.
  - Non-power-of-two needs waste space: an accumulator plus one scale buffer
    can round up to the next power of two.
- **Saves.**
  - The `.exclusive` allocation removes the power-of-two rule: any multiple
    of 32 columns, up to 576 on sm_107f.
  - It makes 64 more columns usable, and avoids losing columns to rounding.
- **Speeds up.**
  - Wider N tiles per CTA: fewer CTAs share the same A, so A is re-read
    from L2/HBM fewer times.
  - Room for an extra TMEM-resident buffer next to a full-width
    accumulator, such as scale factors, a TMEM A operand, or a ping-pong
    second accumulator that lets the epilogue overlap the next tile's MMA.
- **Needs / no gain when.**
  - Exclusive means the CTA owns that TMEM; it cannot be shared with a
    co-resident CTA. This fits a one-CTA-per-SM design.
  - No gain when the tile already fits in ≤ 512 power-of-two columns.
- **TIRx.** `T.ptx.tcgen05.alloc` / `dealloc` with the `.exclusive` qualifier
  (see the kernel). A non-exclusive allocation above 512 columns is rejected
  by the checkers and is an illegal instruction on the GPU.

---

## G2 Tensor core operand supply and formats

Once a tensor core is fast enough, an MMA is often limited by how fast it
can be fed. The limits are shared-memory read bandwidth, weight bytes from
HBM, and the smem slot cycle. These features cut bytes per useful MAC, or
free buffers sooner.

### Collector buffer for B (`collector::b`)
*`tcgen05.mma ... .collector::b::{fill,use,lastuse,discard}`, sm_107f, PTX
9.4. SM100 has this only for A. Kernel:
[g2_blockscaled_ue5m3.py](kernels/g2_blockscaled_ue5m3.py).*

- **Problem.** Every `tcgen05.mma` reads its B operand from shared memory.
  When consecutive MMAs use the same B tile, such as two M-subtiles against
  one B, or a TMEM-resident A against a fixed B, the same bytes are read
  from smem again for each MMA.
- **Saves.**
  - `fill` reads B once into the tensor core's collector buffer. Later
    `use` / `lastuse` MMAs read it from there, so smem reads of B drop from
    n to 1 per reuse run.
  - If A also comes from TMEM, the reusing MMAs make no smem reads at all.
- **Speeds up.**
  - MMAs that are bound by smem read bandwidth rather than math: small-M
    tiles, low-precision kinds with high MAC rates, and B-stationary loops.
  - The freed smem bandwidth also serves concurrent TMA writes and epilogue
    traffic.
- **Measured ([bench/results_mma.md](bench/results_mma.md)).**
  - The collector helps only when both operands come from smem, M=128 and
    64 ≤ N < 128. That is the case where smem reads (about 128 B/clk) are
    the limit: N=96 gains +15%, reaching the math bound; N=64 gains +6%.
  - No gain at N ≥ 128, N=32, or with A in TMEM. Reuse beyond 2 adds
    nothing.
  - f16, e4m3 and ti16 behave the same.
- **Needs / no gain when.**
  - The reuse must be back-to-back in issue order, with no MMA using a
    different B in between.
  - The programmer guarantees the collector still holds the right B; the
    hardware does not check it.
  - No gain for large-tile dense GEMMs that are math-bound.
- **TIRx.** A qualifier on `T.ptx.tcgen05.mma`. The kernel issues the same
  GEMM with and without the collector and gets an identical result.

### Early release of A (`tcgen05.commit.sync_restrict::shared::read::mma::a`)
*sm_107f, PTX 9.4. No dedicated kernel yet.*

- **Problem.** A `tcgen05.commit` arrives on the mbarrier only when the prior
  MMAs complete. The producer cannot refill the A smem slot until then,
  even though the MMA finished reading A much earlier.
- **Saves.** This variant arrives as soon as the prior MMAs have read A from
  shared memory, so the time between "A read" and "MMA done" no longer
  holds the slot.
- **Speeds up.** The ring cycle of the A buffer: the next A load can start
  earlier, so fewer stages hide the same latency, or the same stages hide
  more `[VERIFY]`.
- **Measured ([bench/results_mma.md](bench/results_mma.md)).**
  - With 2 stages, N=256 gains +15% (566 → 493 ns per k-tile) and N=64
    gains +2.5%. With 3 stages, N=256 gains +10%.
  - No gain at 4+ stages.
  - TIRx accepts it as a raw `T.ptx` string.
- **Needs / no gain when.**
  - It does not signal MMA completion; a separate commit is still needed
    before reading the accumulator.
  - Useless when A lives in TMEM, or when the ring already has enough slack.

### Codebook weights (`decompress::lut::b`)
*`tcgen05.mma.kind::f8f6f4.decompress::lut::b`, sm_107f, PTX 9.4. Kernel:
[g2_lut_b_spcompress.py](kernels/g2_lut_b_spcompress.py).*

- **Problem.**
  - With weights quantized to a small codebook (e.g. 3-bit indices into 8
    FP8 values), SM100 must expand indices to FP8 in registers or smem
    before the MMA.
  - That expansion costs ALU work, extra smem writes and reads, and FP8-size
    smem space.
- **Saves.**
  - The MMA reads the packed indices directly: 3 bits per element instead
    of 8. It looks them up in a table held in the collector/TMEM.
  - Descriptor bit 53 selects which 24-byte half of the 48 bytes read is
    used.
  - Weight bytes from HBM and smem shrink by about 8/3×, and the
    dequantization pass disappears.
- **Speeds up.** Weight-bandwidth-bound GEMMs, such as decode/small-batch
  linear layers, at the same precision of the decoded values.
- **Measured ([bench/results_mma.md](bench/results_mma.md)).** In a
  weight-streaming GEMM, LUT-B is 1.35× faster than FP8 at the same stage
  count and 1.48× at the same smem budget. That is less than 8/3×, for two
  reasons:
  - the index layout reads 48B padded to 64B, so weight bytes only halve;
  - activations still stream, so bytes per k-tile drop only 48KB → 32KB.
- **Needs / no gain when.**
  - The model must actually use a codebook quantization.
  - No gain for compute-bound large-batch GEMMs, where weight bytes are
    amortized.

### UE5M3 scale factors
*Scale type for block-scaled `tcgen05.mma{.sp}`, sm_107f, PTX 9.4. UE5M3 is
an unsigned 8-bit float with 5 exponent bits, 3 mantissa bits and no
infinity. Kernels: [g2_blockscaled_ue5m3.py](kernels/g2_blockscaled_ue5m3.py),
[g3_softmax_quant.py](kernels/g3_softmax_quant.py)
(`g3_quant_fp4_ue5m3`).*

- **Problem.** Block-scaled FP4 needs a per-block scale. The existing scale
  formats each give something up:
  - UE8M0 is a power of two only, so up to about 2× of each block's range
    is wasted.
  - UE4M3 has a mantissa but only 4 exponent bits, which gives limited
    dynamic range across blocks.
- **Saves.** Quantization error, not time. UE5M3 keeps 3 mantissa bits, for
  scale steps of 1/8 instead of 2×, and has a wide exponent, so blocks of
  very different magnitude still get a precise scale. Storage stays 1 byte
  per block.
- **Speeds up.** Indirectly: better FP4 accuracy can let a model stay in FP4
  instead of falling back to FP8. Same MMA throughput as other scale types.
- **Needs / no gain when.** The producing quantizer must emit UE5M3, via
  `cvt ... .ue5m3x2`. It gives nothing for formats already accurate enough
  with UE8M0.

### Wider integer MMA (`kind::ti16`)
*`tcgen05.mma{.sp,.ws}.kind::ti16`, sm_107f, PTX 9.4. Operands are
`.s1z4m11`, a 16-bit container for signed integers in
[−(2¹¹−1), 2¹¹−1], accumulated in S32. Kernel:
[g2_sparse_ti16.py](kernels/g2_sparse_ti16.py).*

- **Problem.** The integer MMA on SM100 is int8 only. Higher-precision
  integer products, such as 12-bit quantized operands or schemes that split
  wide values into integer slices, need several int8 MMAs per product plus
  shift-and-add recombination.
- **Saves.** One MMA multiplies 12-bit signed integers exactly, so it
  replaces the multi-slice int8 decomposition and its recombination
  arithmetic.
- **Speeds up.** Exact integer or emulated-high-precision GEMMs that would
  otherwise need several int8 passes `[VERIFY]`.
- **Measured ([bench/results_mma.md](bench/results_mma.md)).** ti16 runs at
  the f16 rate (2.48 POPS on the ES part) and accepts `collector::b`.
  `kind::i8` is **not available on SM107**: PTX lists it for sm_100a/110a
  only, and it fails to build for sm_107. On Rubin, ti16 is therefore the
  integer MMA, not an addition next to int8.
- **Needs / no gain when.**
  - Values must fit in 12 bits signed.
  - The S32 accumulator bounds K × |a| × |b|.
  - No gain for int8 data.

### Structured-sparsity compression (`spcompress` / `spdecompress`)
*`tcgen05.ld{.red}.spcompress`, `spcompress`, `spdecompress`, sm_107a, PTX
9.4. Kernel: [g2_lut_b_spcompress.py](kernels/g2_lut_b_spcompress.py).*

- **Problem.** A sparse MMA (`tcgen05.mma.sp`) consumes 2:4-compressed
  operands plus metadata. To produce them on the fly from the previous
  layer's output, or for activation sparsity, SM100 needs a separate
  pruning pass: a top-2-of-4 selection, compaction and metadata packing,
  all in ALU code.
- **Saves.**
  - `tcgen05.ld.spcompress` selects, compacts and emits metadata while
    reading the accumulator out of TMEM, for example keeping the 2 largest
    by absolute value per 4.
  - `spcompress` and `spdecompress` do the same on registers.
  - The pruning pass, and its extra global round trip, disappear.
- **Speeds up.** Pipelines that feed sparse MMAs from computed data. They
  get the 2× MMA rate and the halved operand bytes of sparsity without a
  separate compression kernel.
- **Needs / no gain when.**
  - The selection rule (max / abs-max) must be acceptable numerically.
  - Ties are implementation-specific.
  - No gain for dense pipelines.

---

## G3 Non-MMA arithmetic

The work around the MMA uses ordinary ALU instructions: softmax
(scale, max, `exp2`, sum), epilogue scaling and bias, quantization, and RoPE.
As the tensor core gets faster, that work becomes the critical path.
These features cut instructions per element.

### Mixed-precision packed arithmetic
*`add/sub/mul/fma` with mixed `.f16x2`/`.bf16x2`/`.f32x2` operand types, e.g.
`fma.rn.f32x2.bf16x2.f32x2.f32x2` or `add.rz.bf16x2.f32x2.f32x2`; sm_107f,
PTX 9.4. Plain `.f32x2` already exists on SM100. Kernels:
[g3_rope.py](kernels/g3_rope.py),
[g3_softmax_quant.py](kernels/g3_softmax_quant.py).*

- **Problem.** An epilogue that mixes bf16/f16 data with fp32 math needs
  explicit conversions: unpack bf16x2 to two f32, compute, and pack back.
  Each conversion is an extra instruction per element pair.
- **Saves.** The conversion is folded into the arithmetic instruction. It
  can take bf16x2 inputs and produce f32x2, or take f32x2 inputs and round
  to bf16x2/f16x2 on output, and it still processes two lanes per
  instruction.
- **Speeds up.** Issue-bound epilogues and elementwise math on 16-bit
  tensors, such as RoPE, residual + scale, and bias + activation.
- **Measured ([bench/results_alu.md](bench/results_alu.md)).**
  - In an ALU-bound loop it is 1.45–1.67× faster: 2 instructions per word,
    `FHFMA2.F32` + `FHADD2.BF16`, against about 5.
  - In a memory-bound bf16 elementwise kernel at about 7 TB/s, there is no
    gain.
- **Needs / no gain when.** No gain when the kernel is memory-bound or
  already all-fp32.

### Packed int8/int16 arithmetic and compare
*`add/sub/min/max/neg` with `.u8x4`/`.s8x4` (`.sat`, `.relu`), and `set` with
`.u8x4/.s8x4/.u16x2/.s16x2`; sm_107f, PTX 9.4. Kernel:
[g3_int8_epilogue.py](kernels/g3_int8_epilogue.py).*

- **Problem.** int8 epilogues (residual add, clamp, ReLU, compare) operate
  per byte. Without packed forms, each byte needs unpack, op, saturate and
  repack, or tricky bit manipulation.
- **Saves.** Four int8 lanes or two int16 lanes per instruction, with
  saturation and ReLU built in.
- **Speeds up.** int8 elementwise and epilogue code, about 4× fewer ALU
  instructions per byte `[VERIFY]`.
- **Measured ([bench/results_alu.md](bench/results_alu.md)).**
  - In an ALU loop it is 6.6–7.8× faster than CUDA `__v*4` intrinsics and
    2.3–4.2× faster than byte-wise code. The new opcodes are `VIADD.S8`,
    `VIMNMX.S8` and `VISET.S8`.
  - In an int8 residual+ReLU6 kernel: 23.6 µs, against 27.0 with intrinsics
    and 35.6 with scalar code.
- **Needs / no gain when.** Data must already be packed int8/int16 in
  registers. No gain for float data.

### Scaled conversion (`cvt.scaled::n1::ue8m0`)
*`cvt.rn.satfinite.scaled::n1::ue8m0.{e4m3x2,e5m2x2,e2m1x2,...}.f32`,
sm_107f, PTX 9.4. Kernel: [g3_softmax_quant.py](kernels/g3_softmax_quant.py).*

- **Problem.** MX quantization (FP8/FP4 values with a power-of-two block
  scale) computes `cvt(x / 2^e)` per element. That is a multiply by the
  inverse scale, then a convert, two instructions per pair.
- **Saves.** The convert takes the UE8M0 scale as an operand and applies it
  exactly, as an exponent adjustment, with no rounding from a separate
  multiply.
- **Speeds up.** The quantize step of FP8/FP4 output epilogues, such as
  attention output to MXFP8 or activation quantization for the next GEMM.
- **Measured ([bench/results_alu.md](bench/results_alu.md)).** No
  throughput gain (0.99–1.01×), both in an ALU loop and in an MXFP8
  quantizer. The convert unit is the limit (about 31 conversions/clk/SM),
  and the removed multiplies ran on another pipe anyway. Its value is
  exactness, and possibly freeing FMA-pipe slots inside a busier fused
  epilogue (not measured).
- **Needs / no gain when.** Power-of-two (UE8M0) scales only. Other scale
  types still need the multiply.

### New conversion formats and modes (`ue5m3x2`, `.rz`, `.pzo`)
*sm_107f, PTX 9.4. Kernel: [g3_softmax_quant.py](kernels/g3_softmax_quant.py)
(`g3_quant_fp4_ue5m3`).*

- **`ue5m3x2`.** Converts f32 to and from the UE5M3 scale type, so a
  quantizer can produce G2's UE5M3 scales directly. Without it the encoding
  must be built by hand with bit operations.
- **`.rz` to FP8/FP6/FP4.** Round-toward-zero. It guarantees `|q| ≤ |x|`,
  so a scaled value never rounds up past the block maximum. This saves a
  re-check or clamp in quantizers that need that bound.
- **`.pzo` (positive zero output).** Results that would be −0 come out as
  +0. That saves a canonicalization instruction where a −0 bit pattern
  would be misread. One example is G5's validity report, where the
  sentinel is a −0-like pattern.
- **No gain when** the default round-to-nearest and signed zero are
  acceptable.

### `sin`/`cos .2pi`
*`sin/cos.approx.2pi.f32`, PTX 9.5. Kernel: [g3_rope.py](kernels/g3_rope.py).*

- **Problem.** RoPE and other periodic encodings naturally compute angles in
  turns: position × frequency. Plain `sin.approx` takes radians, so each
  angle needs a multiply by 2π first. That costs an instruction, and the
  rounding of the large product loses accuracy for big positions.
- **Saves.** The instruction takes the argument in units of turns directly,
  which removes the 2π multiply and its rounding error.
- **Speeds up.** RoPE and similar trig-heavy epilogues: one fewer
  instruction per angle, and better accuracy at large positions.
- **Measured ([bench/results_alu.md](bench/results_alu.md)).**
  - **Speed:** 1.01–1.04×, no real gain. MUFU at 16/clk/SM is the limit,
    not the two removed multiplies.
  - **Accuracy:** at RoPE positions up to 128K, the error is about 1e-2 for
    every variant. It comes from computing `pos × freq` in f32, not from
    the sine. Only with a hi+lo angle split does `.2pi` show its edge
    (4.2e-7 vs 5.2e-7).
- **Needs / no gain when.** Angles must be expressible in turns. It is still
  an approximate instruction, so NumSim matches the GPU within the PTX
  bound, not bit for bit.

### `.noftz` f32 atomics and reductions
*`.noftz` on f32 `atom`, `red`, `cp.reduce.async.bulk`, PTX 9.4.*

- **Problem.** f32 atomic add and bulk reduce flush subnormals to zero.
  Small partial sums, such as split-K or gradient accumulation with tiny
  values, lose precision.
- **Saves.** It preserves subnormals in the hardware reduction, which saves
  the workaround: rescaling, or reducing in a wider type elsewhere.
- **Speeds up.** Nothing directly. It lets a kernel keep the fast hardware
  reduction where accuracy previously forced a slower path.
- **Measured ([bench/results_alu.md](bench/results_alu.md)).** Same speed
  (±0.5%). The default form flushes subnormal sums to exactly 0, while
  `.noftz` gives exact sums.
- **Needs / no gain when.** Only matters when partial sums can be
  subnormal.

---

## G4 Data movement

The TMA moves tiles asynchronously, but each move has fixed costs: a
descriptor, an L2 read, and cache residency decisions. These features cut
those fixed costs or the L2 traffic.

### TMA instruction-level override
*`.override::global_address` and `.override_attribute`
(`.override::global_dim{_stride}`) on `cp.async.bulk.tensor`,
`cp.reduce.async.bulk.tensor` and `cp.async.bulk.prefetch.tensor`; sm_107f,
PTX 9.4 (§9.7.10.28.5.2). Kernel:
[g4_ragged_gather.py](kernels/g4_ragged_gather.py).*

- **Problem.** A tensormap fixes the base address, dimensions and strides.
  In grouped GEMM or MoE, every group or expert has its own base and shape.
  SM100 offers two options, both with costs:
  - Prepare one tensormap per group on the host and pass N descriptors.
  - Rewrite a descriptor on the device: `tensormap.replace`, then
    `fence.proxy.tensormap` / `cp_fenceproxy`, and the TMA unit re-fetches
    the descriptor.
- **Saves.** One descriptor serves every group. The base address, and
  optionally the dim/stride, are instruction operands. That removes the
  per-group descriptor rewrite, the proxy fence, the descriptor fetch miss,
  and the host-side N-descriptor setup.
- **Speeds up.** Group switches in MoE and grouped GEMM. The win grows with
  the number of groups and shrinks with group size; small ragged groups are
  the best case, e.g. a decode step where each expert sees a few tokens.
- **Measured ([bench/results_move.md](bench/results_move.md)).**
  - **Against a device-side tensormap rewrite**, which costs about
    550–700 ns per switch: override is 2.2–2.8× faster for 1–16-row groups,
    and 1.25× at 128 rows.
  - **Against one host-prepared descriptor per group**, it wins only when
    the descriptors are cold (0.69–0.79× time). With warm descriptors reused
    across launches, override is 5–17% slower, about +45 ns per load.
  - Use it instead of device rewrites. Against host descriptors, it mainly
    saves setup and host-side plumbing.
- **Needs / no gain when.**
  - With an attribute override, the tile mode must be used, the start
    coordinates must be zero, and the address override is mandatory.
  - `[addr, addr + TENSOR_MAP_LARGE_ALLOC_MIN_SIZE)` must be allocated.
  - A store with a dim override clips to the overridden bounds (STATUS S9).
  - No gain for a single static-shape GEMM.

### 32-bit multicast mask (`multicast::cluster::32b`)
*On `cp.async.bulk{.tensor}`, `mbarrier.{arrive,arrive_drop,expect_tx,complete_tx}`
and `tcgen05.commit`; sm_107f, PTX 9.4. Kernel:
[g4_multicast32.py](kernels/g4_multicast32.py).*

- **Problem.** The SM100 multicast mask is 16 bits. One TMA load can feed at
  most 16 CTAs, and a portable cluster has 8. The CTAs that share an
  operand (B in a GEMM, KV in attention) beyond that each issue their own
  L2 read.
- **Saves.** One L2 read and one TMA issue serve up to 32 CTAs, so L2→SM
  traffic for the shared operand falls in proportion to the cluster size.
  The matching mbarrier and commit forms let the completion signal reach
  all 32 CTAs.
- **Speeds up.** L2-bandwidth-bound kernels where many CTAs consume the same
  tile, such as large-cluster GEMMs or attention over a shared KV block.
- **Measured ([bench/results_move.md](bench/results_move.md)).**
  - With a cluster of 8, `.32b` and the 16-bit mask perform identically.
  - Multicast as written with the documented
    `mbarrier.arrive.release.cluster...multicast::cluster::32b` release was
    3–5× *slower* than each CTA loading its own copy: each release costs
    about 0.5 µs.
  - With a `.relaxed` arrive it was 4% faster, and only where local loads
    were L2-bound (32KB tiles × 200 CTAs). That was a diagnostic, not a
    recommended ordering.
  - Cluster limits: 8 by default, 28 with non-portable sizes allowed.
    32 is above the device limit. Clusters >8 launch through the driver
    once `NON_PORTABLE_CLUSTER_SIZE_ALLOWED` is set, but TIRx cannot set it
    (STATUS S11).
  - **On this part, no `.32b`-specific gain is reachable.**
- **Needs / no gain when.**
  - It needs a cluster larger than 16. Such sizes are non-portable and
    must be launchable; on VR200 through TIRx, clusters of 16 and 32 did
    not launch (STATUS S11).
  - No gain without cross-CTA operand sharing.

### im2col stores (`im2col_no_offs::w`)
*On `cp.async.bulk.tensor` (store) and `cp.reduce.async.bulk.tensor`,
sm_107f, PTX 9.4 (§5.5.5). Not yet in a kernel.*

- **Problem.** `im2col::w` exists only for loads. A convolution backward or
  output path that wants to scatter or reduce an im2col-shaped tile back
  into the NHWC tensor must issue tiled stores per pixel row, or compute
  the addresses itself.
- **Saves.** The TMA store/reduce does the im2col address generation, so one
  instruction writes a whole pixel column.
- **Speeds up.** Convolution kernels whose output (or weight-gradient
  reduction) is naturally im2col-shaped `[VERIFY]`.
- **Needs / no gain when.** The bounding box must stay inside the tensor (no
  negative offsets), and an out-of-bounds coordinate is a runtime error.

### TensorMap allocation class (`alloc_class`)
*`tensormap.replace...alloc_class` and `tensormap.query.alloc_class_large`,
PTX 9.5, sm_90a+ (not SM107-only). Kernel:
[g4_tensormap_alloc_class.py](kernels/g4_tensormap_alloc_class.py).*

- **Problem.** A tensormap records whether its tensor lies in a "large"
  allocation. The TMA uses this, and the address override requires the
  `TENSOR_MAP_LARGE_ALLOC_MIN_SIZE` range to be allocated. A device-side
  rewrite of the base address silently resets the class to small.
- **Saves.** It lets device code keep or set the right class when rewriting
  a descriptor, and query it, so the rewrite path does not lose the large
  allocation property.
- **Speeds up.** Correctness and enablement more than speed: it keeps
  device-rewritten descriptors valid for large-allocation behavior.

### L2 priority controls (`eviction_priority` on bulk prefetch, `applypriority`)
*`cp.async.bulk.prefetch{.tensor}.L2.level::eviction_priority`,
`applypriority.async.bulk{.tensor}`; sm_107f, PTX 9.4. Kernel:
[g4_ragged_gather.py](kernels/g4_ragged_gather.py).*

- **Problem.** L2 holds a working set of weights reused across CTAs and time,
  plus activations streamed once. Without hints, the streamed data evicts
  the reused data, so the weights are refetched from HBM. On SM100, setting
  a priority on a bulk range means touching it with a cache-policy load.
- **Saves.**
  - A bulk prefetch can now pull a range into L2 with a chosen eviction
    priority, such as evict_last for weights about to be reused.
  - `applypriority` changes the priority of a range that is already
    resident, with no data movement, e.g. demoting it to evict_normal when
    its reuse ends.
  - The HBM refetches of reused data go away.
- **Speeds up.** L2-capacity-bound kernels and multi-kernel pipelines that
  reuse weights or KV across steps.
- **Measured ([bench/results_move.md](bench/results_move.md)).** L2 is
  112 MiB. Reused weights were 0.25–1× L2, with one L2-worth of streamed
  data per round.
  - With no hints, the stream evicts the weights completely.
  - SM100-style evict_last loads retain almost nothing.
  - The SM107 evict_last bulk prefetch retains about 2.5M sectors and saves
    4–9% when weights ≤ 0.5× L2.
  - Marking the *stream* evict_first is best (0.86×).
  - With a 70 MiB persisting-L2 set-aside, the prefetch becomes the best
    hint (0.78–0.88×), but every variant runs 30–45% slower than in the
    default configuration.
  - Nothing helps at 1× L2.
- **Needs / no gain when.** These are hints only. No gain when the working
  set fits L2 anyway, or when nothing is reused.

### Safe L1 prefetch (`prefetch.valid_addr`, `.L1::32B`)
*PTX 9.4. Kernel: [g4_ragged_gather.py](kernels/g4_ragged_gather.py).*

- **Problem.** A software prefetch of a computed address, such as the next
  gathered row, is unconstrained, so the hardware must treat it cautiously.
- **Saves.** `.valid_addr` promises that the address is valid, and `.L1::32B`
  promises at least 32 bytes. Both let the hardware commit to the
  prefetch `[VERIFY]`.
- **Speeds up.** Irregular gathers, such as an embedding lookup, a
  paged-KV indirection or a MoE token gather, where the next address is
  known early.
- **Measured ([bench/results_move.md](bench/results_move.md)).** It
  compiles to a 1-byte load (`LDG.E.U8`).
  - +11–30% for plain-load gathers from HBM; 1.0–1.25× better than
    `prefetch.global.L1`.
  - Slower on L2-resident data, or combined with `ld.global.nc` (down to
    0.46×).
- **Needs / no gain when.** The address must really be valid; otherwise the
  behavior is undefined. No gain for TMA-fed tiles.

### Read-only proxy loads (`ld.proxy::readonly`)
*PTX 9.4.*

- **Problem.** An ordinary load must stay coherent with possible writes
  through other proxies and aliases, which limits how freely the hardware
  can cache and reorder it.
- **Saves.** The qualifier declares that the location is read-only for the
  kernel's lifetime. This drops the coherence obligations, much like the
  old `ld.global.nc` / `__ldg` contract with an explicit proxy
  `[VERIFY]`.
- **Speeds up.** Loads of weights and constants.
- **Measured ([bench/results_move.md](bench/results_move.md)).** No
  gain: it compiles to the same plain `LDG.E`. `ld.global.nc`
  (`LDG.E.CONSTANT`) is 1.16–1.9× faster in the same gather.
- **Needs / no gain when.** If anything writes the location during the
  kernel, results are undefined.

---

## G5 Synchronization and hand-off

Each hand-off between producer and consumer has a fixed cost: a flag write,
a fence, and a wait. These features remove one of those steps, or narrow a
fence or wait to what really conflicts.

### TMA validity report ("hardware Lamport")
*`.report_mechanism` (`mbarrier::report::validity::per_16bytes::*`,
`per_element::ff`) on `cp.async.bulk{.tensor}`, `mbarrier.init.layout::v1`,
`mbarrier.*wait.phase_type::{primary,conditional}`; sm_107f, PTX 9.4.
Kernel: [g5_lamport.py](kernels/g5_lamport.py).*

- **Problem.** A cross-CTA or cross-kernel hand-off (all-reduce epilogue,
  decode step, MoE stage) usually goes:
  - the producer writes data, issues a fence, then writes a flag;
  - the consumer polls the flag, then loads the data.

  That costs two dependent global round trips plus a fence. Software
  "Lamport" schemes avoid the flag by pre-filling the buffer with a sentinel
  (e.g. −0) and polling the data itself, but the consumer then has to check
  the data in registers.
- **Saves.**
  - The TMA load itself reports whether each 16-byte chunk (or element)
    still holds the sentinel.
  - The mbarrier wait returns that verdict, and the consumer retries the
    load until it is valid.
  - The flag write, the flag poll and the producer fence go away, as does
    the consumer's register check.
- **Speeds up.** The latency of fine-grained hand-offs: chains of short
  kernels, often overlapped with PDL, and megakernel CTA-to-CTA handoffs.
- **Measured ([bench/results_sync.md](bench/results_sync.md)).** Two CTAs
  pass a payload back and forth; times are per round trip.
  - **Against a flag + fence hand-off:** 64–256B takes 1.8 µs against
    3.2 µs (1.8× faster); 4KB takes 2.6 µs against 6.4 µs (2.4×).
  - **Against software Lamport** (polling the data in registers): software
    is faster up to 1KB (0.8–1.0 µs), because each hardware retry is a whole
    bulk copy plus a barrier wait, about 3–4 tries per slot. The two tie at
    4KB in the same domain, and hardware wins 1.3× at 4KB across locality
    domains.
  - Hardware latency stays nearly flat as the payload grows.
  - In short, it replaces flag protocols. Against software Lamport it pays
    off only for multi-KB payloads or cross-domain hand-offs.
- **Needs / no gain when.** The producer must follow the rules:
  - never write the sentinel value, e.g. use `cvt .pzo` or an explicit
    `add.rn.f32 +0.0`, since TVMScript folds `v + 0.0` (STATUS S14);
  - write each location once;
  - write each 16-byte chunk with one 16-byte store.

  The buffer must be re-armed with sentinels between uses. No gain when the
  hand-off cost is already amortized over long kernels.

### Read-only release to the async proxy
*`fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster`,
PTX 9.4.*

- **Problem.** A consumer that reads a TMA-filled smem stage with ordinary
  loads must order those reads before the next TMA write into the stage,
  because generic reads and async-proxy writes are different proxies. The
  general `fence.proxy.async` orders all prior generic accesses, reads and
  writes, both ways.
- **Saves.** A release fence restricted to prior reads of `shared::cluster`
  memory. It is the minimum needed to hand a stage back to the TMA.
- **Speeds up.** The consumer-release step of every TMA ring with generic
  consumers, such as softmax or epilogue warps reading smem.
- **Measured ([bench/results_sync.md](bench/results_sync.md)).**
  - **Fence cost:** about 3 cycles, and it compiles to no instruction. The
    full `fence.proxy.async` costs 122 cycles; the CTA-scoped form costs
    12–18.
  - **In a TMA ring with 4 reader warps:**
    - the full fence cuts throughput 2.3–3.8×;
    - the read-only release matches no-fence at 2KB tiles;
    - at 4–8KB tiles it is 3–9% slower than the CTA-scoped fence (cause
      not found);
    - the CTA-scoped fence is already within 1–4% of no fence.
  - So the big win is replacing the *full* fence.
- **Needs / no gain when.** It is non-cumulative and covers reads only; a
  consumer that also wrote the stage needs the full fence. Racecheck
  already requires a proxy fence at this point (STATUS S15); this fence is
  the cheap way to satisfy it.

### One-sided alias fences
*`fence.proxy.alias.{acquire,release}.sys` (PTX 9.4), and
`fence.alias.sync_restrict::read.release.sys` (PTX 9.5, sm_90+, not
SM107-only). Kernel: [g5_restricted_wait.py](kernels/g5_restricted_wait.py)
(split-K cases).*

- **Problem.** Accessing the same physical memory through two virtual
  addresses (a virtual alias) behaves like two proxies, so ordering needs
  an alias proxy fence. Unicast and multicast mappings of one buffer are an
  example. The older form is bidirectional.
- **Saves.**
  - A release-only fence on the producer and an acquire-only fence on the
    consumer.
  - When the producer only *read* the aliased buffer, as in "I am done
    reading your partials, you may overwrite", a read-only release.
- **Speeds up.** Hand-offs over aliased buffers, such as split-K workspaces
  and multicast/fabric buffers, at a lower fence cost `[VERIFY]`.
- **Measured ([bench/results_sync.md](bench/results_sync.md)).**
  - The bidirectional `fence.proxy.alias` costs about 2082 cycles.
  - Acquire-only costs 4.5 cycles, and the read-only release 2.7 cycles:
    large savings.
  - Release-only `.release.sys` still costs 2032 cycles, because it
    compiles to a full system memory barrier.
- **Needs / no gain when.** Only relevant when the buffer is actually
  accessed through aliases.

### Restricted bulk wait (`wait_group.sync_restrict::proxy::async`)
*PTX 9.5, sm_100+ (not SM107-only). Kernel:
[g5_restricted_wait.py](kernels/g5_restricted_wait.py).*

- **Problem.** Before reusing a smem staging buffer, a TMA-store epilogue
  waits for the bulk store to finish reading it. The plain wait also orders
  the store before all later *generic* accesses.
- **Saves.** The wait only orders against later async-proxy accesses. When
  the next writer of the buffer is itself a TMA load, the wait does not
  also have to cover generic accesses.
- **Speeds up.** Double-buffered epilogues and load-after-store reuse of
  staging buffers.
- **Measured ([bench/results_sync.md](bench/results_sync.md)).** No
  gain: it costs exactly the same as `wait_group.read`, and the plain wait
  is at most 1 cycle slower, for 128B–16KB stores. Its value is semantic
  (the minimum ordering), not speed, on this part.
- **Needs / no gain when.** If the next writer is a generic store, this wait
  is insufficient. The `g5_epilogue_neg_restricted_then_generic` control
  shows Racecheck flagging that misuse.

---

## G6 Placement

### Locality domains
*`%locality_domain_id`, `%locality_domain_supplemental_sm` (PTX 9.5, sm_100+).
Host side: green contexts localized with
`cudaDevSmResourceGroupLocalityDomainId` and memory allocated in a locality
domain (CUDA Programming Guide §4.8; tvm-tirx #242). Kernel:
[g6_locality.py](kernels/g6_locality.py).*

- **Problem.** A locality domain is a portion of the GPU containing SMs and
  device memory. A CTA that reads memory attached to another domain pays
  for the longer path, and by default CTAs and allocations are placed
  without regard to domains.
- **Saves.** Cross-domain traffic. Memory is allocated in a domain, and the
  kernel runs on that domain's SMs, through a green context, or reads its
  own domain ID and picks the matching replica or queue.
- **Speeds up.** Memory-bound kernels whose read-only operands can be
  replicated or partitioned per domain, such as decode weights and KV
  pages, and persistent schedulers that keep each domain's work local
  `[VERIFY]`.
- **Measured ([bench/results_sync.md](bench/results_sync.md)).**
  - **Topology:** this part has 2 domains of 94 SMs each, plus 12
    supplemental SMs split 6/6. Domains alternate in SM pairs.
    Supplemental SMs may report different domain IDs from one launch to the
    next.
  - **Domain-pinned replicas:** reading your own domain's copy beats
    reading the other domain's: 9.30 vs 6.05 TB/s with the whole GPU
    (1.54×), and 4.79 vs 3.35 TB/s with one domain's CTAs (1.43×).
  - **Against an ordinary allocation** (8.8–9.3 TB/s): local replicas gain
    only 0–6%. When only one domain's CTAs run, the ordinary allocation is
    faster (6.4 vs 4.8 TB/s), because it is spread over both domains'
    memory.
  - Takeaway: localize memory together with compute. Localizing memory
    alone, or reading remote, costs bandwidth.
  - All needed host APIs are reachable from cuda-python 13.5.
- **Needs / no gain when.**
  - Replication costs memory capacity.
  - The domain count and SMs per domain depend on the system configuration
    and must be queried.
  - No gain for compute-bound kernels.

### Per-CTA global memory
*`.minperctamemory` directive, `%perctamemoryoffset`, `%perctamemorysize`;
PTX 9.4, sm_80+ (not SM107-only). Kernel:
[g6_percta_memory.py](kernels/g6_percta_memory.py), which documents the
gap.*

- **Problem.** Kernels that need a private global scratch per CTA (spills,
  large per-CTA staging, split-K partials) allocate a buffer on the host and
  index it by CTA ID. The host must know the grid size, and the buffer is
  sized for all CTAs even if only the resident ones need it.
- **Saves.** The driver provides each CTA a slice and the kernel reads its
  address from a special register, so there is no host-side workspace
  plumbing or indexing.
- **Speeds up.** Mostly simplicity and memory footprint; the slice may also
  sit closer to the CTA `[VERIFY]`.
- **TIRx.** Not expressible today: TIRx cannot emit `.minperctamemory`, and
  without it ptxas rejects the registers (STATUS S13).
