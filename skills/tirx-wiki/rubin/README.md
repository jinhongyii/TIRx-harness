# Rubin (SM107) features in TIRx

Rubin (VR200, compute capability 10.7, targets `sm_107a` / `sm_107f`) adds
hardware features on top of Blackwell (SM100). The PTX ISA says what each new
instruction does, but not what it is for. This page covers, for each feature:

- **Problem**: the cost that exists without the feature;
- **Saves**: what the feature removes (bytes, round trips, fences,
  instructions or registers);
- **Speeds up**: which part of a kernel gets faster as a result;
- **Measured**: the instruction-level cost on VR200, next to the best SM100
  instruction sequence that does the same job;
- **No gain when**: preconditions, and when the feature buys nothing;
- **TIRx**: how to write it, and the pitfalls that still apply;
- **Example**: a runnable kernel in [kernels/](kernels/).

Scope: features that matter inside one GPU. `fabric.*` and `multimem.*`
(multi-GPU) are out of scope. `tcgen05.shift`, `.ashift`, `kind::i8` and
`K=96` already exist on SM100/SM103 and are not Rubin features. Some PTX
9.4/9.5 additions also work on older targets; they are marked *(not
SM107-only)*.

TIRx versions: "0.1.0" is the current PyPI release of `apache-tvm-tirx`.
Several TIRx problems found on Rubin are fixed on tvm-tirx `main` but not in
0.1.0; each one says which workaround 0.1.0 needs.

## Reading the measurements

- All numbers are **SM cycles** on a VR200 engineering sample (200 SMs,
  112 MiB L2). Production parts may differ.
- The SM clock is about 1.71 GHz, and about 1.56 GHz under sustained MMA
  load. Convert cycles to time with the clock your kernel actually runs at.
- **Latency** is one thread running a dependent chain. **Throughput** is
  independent chains at saturation, in ops per clock per SM.
- Every number was taken with both `clock64` and IKET in the same launch;
  they agree within 1%.
- "SM100" columns are the SM100 instruction sequences run **on VR200**, not
  on real SM100 hardware.
- Instruction costs say what a feature costs, not how much a whole kernel
  gains. The gain depends on how much of the kernel's critical path the
  feature touches. Claims that no measurement backs are marked `[VERIFY]`.
- Pitfalls when measuring:
  - Code around the timer changes the result; the timer itself costs 1
    cycle. Reading the clock between the phases of a poll serialized it
    (about 470 cycles instead of 279).
  - Compare numbers only within one build. The same alias fence costs 2085
    cycles in an nvcc build and 1782 in a TIRx/NVRTC build. Some ops are
    slower in TIRx-generated code than in raw CUDA (LOP3 5.6 vs 4.3, L1
    load 39 vs 37); not investigated.
  - A plain `ld/st.shared` in a timed baseline can be removed by the
    compiler. Use `.volatile` or `asm volatile`.

## Overview

| Feature | Optimizes | Measured, in one line |
|---|---|---|
| [Oversized shared memory](#oversized-shared-memory-327kb-per-block) | Stages in flight, tile size | Capacity only: 227KB → 327KB per block |
| [576-column TMEM](#576-column-tmem-and-exclusive-allocation) | Accumulator width | Alloc/dealloc cost the same as 512 columns |
| [`collector::b`](#collector-buffer-for-b-collectorb) | smem read bandwidth of MMA | N=96: 48.0 vs 56.0 cyc/MMA (−14%); no change at N ≥ 128 |
| [Early A release](#early-release-of-a-tcgen05commitsync_restrictsharedreadmmaa) | A-slot turnaround | Frees A ~290 cyc earlier at N=256; ~0 at N=64 |
| [LUT-B](#codebook-weights-decompresslutb) | Weight bytes | Fastest FP8 form at every N: 1.38–2.5 cyc per K element |
| [Dense `f8f6f4` K=64](#dense-f8f6f4-with-k64) | FP8 MMA rate | Faster per K than K=32 only at N=256 |
| [UE5M3 scale](#ue5m3-scale-factors) | FP4 accuracy | Not measured (accuracy feature) |
| [`kind::ti16`](#wider-integer-mma-kindti16) | Integer MMA | Same cost as f16; `kind::i8` does not exist on sm_107 |
| [`spcompress`](#structured-sparsity-compression-spcompress--spdecompress) | Sparse operand production | Not measured |
| [Mixed packed math](#mixed-precision-packed-arithmetic) | bf16/f32 epilogue math | 2.3× shorter chain, 1.6× rate |
| [Packed int8/int16](#packed-int8int16-arithmetic-and-compare) | int8 epilogues | 6–15× rate, on its own pipe |
| [Scaled `cvt`](#scaled-conversion-cvtscaledn1ue8m0) | MX quantization | Lower latency, same rate (F2FP-bound) |
| [`ue5m3x2`, `.rz`, `.pzo`](#new-conversion-formats-and-modes-ue5m3x2-rz-pzo) | Quantizer arithmetic | `ue5m3x2` cvt: 1 op instead of 4–5 |
| [`sin/cos .2pi`](#sincos-2pi) | RoPE | Lower latency, same rate (MUFU-bound) |
| [`.noftz` reductions](#noftz-f32-atomics-and-reductions) | Subnormal accuracy | Same throughput as the default |
| [TMA override](#tma-instruction-level-override) | Retargeting a TMA | ~53 cyc per load against ~900 for a device rewrite |
| [`multicast::cluster::32b`](#32-bit-multicast-mask-multicastcluster32b) | Clusters above 16 | Same cost as the 16-bit mask |
| [`im2col_no_offs::w` stores](#im2col-stores-im2col_no_offsw) | Convolution output | Not measured |
| [`alloc_class`](#tensormap-allocation-class-alloc_class) | Device descriptor rewrites | replace 1–35 cyc, query 78 cyc |
| [L2 priority controls](#l2-priority-controls-eviction_priority-on-bulk-prefetch-applypriority) | L2 residency | Negligible instruction cost |
| [`prefetch .valid_addr`](#safe-l1-prefetch-prefetchvalid_addr-l132b) | Gather latency | Actually fills L1; the old form only reaches L2 |
| [`ld.proxy::readonly`](#read-only-proxy-loads-ldproxyreadonly) | Uniform constant loads | L1 hit 18 vs 37 cyc, only with a warp-uniform address |
| [Validity report](#tma-validity-report-hardware-lamport) | Cross-CTA hand-off | Poll ~280 vs ~555 cyc for software Lamport |
| [Read-only async release](#read-only-release-to-the-async-proxy) | Handing a stage back to TMA | ~0 cyc vs 124 for the full fence; no better than the CTA fence |
| [One-sided alias fences](#one-sided-alias-fences) | Aliased-buffer hand-off | Acquire 4 vs 1782 cyc; release saves almost nothing |
| [Restricted bulk wait](#restricted-bulk-wait-wait_groupsync_restrictproxyasync) | Staging-buffer reuse | Same SASS and time as `wait_group.read` |
| [Locality domains](#locality-domains) | Multi-die placement | HBM latency 766 local vs 947 default vs 1179 remote |
| [Per-CTA memory](#per-cta-global-memory) | Per-CTA scratch | Not expressible in TIRx |

## Machine parameters

Measured on VR200; useful for sizing pipelines.

| Parameter | Value |
|---|---|
| `tcgen05.mma` issue, one thread | 1 MMA per ~45 cyc at best |
| f16/ti16 MMA math, M=128 | N/2 cyc per K=16 MMA |
| Shared-memory operand read by MMA | 128 B/clk/SM |
| Single MMA latency (issue → commit observed) | 180–280 cyc |
| TMA issue (issuing thread blocked) | ~47 cyc per `cp.async.bulk.tensor` |
| TMA small-tile completion | ~330 cyc from L2; 700–1150 cyc from HBM |
| TMA bandwidth of one SM, rest of the chip idle | ~114 B/clk from L2; ~93 B/clk from HBM; needs ≥ 64–128 KB in flight |
| Dependent global load | L1 37–39, L2 ~290, HBM ~940 cyc |
| TMEM alloc / dealloc | ~245 / ~257 cyc, regardless of column count |
| `clock64` read | 1 cyc (`CS2R SR_CLOCKLO`) |

## Example kernels

Each feature links to a kernel in [kernels/](kernels/). Every kernel has an
independent NumPy reference and passes Synccheck, Racecheck and NumSim; the
GPU run matches the reference on VR200. From a TIRx-harness checkout with
`tirx-harness` installed:

```bash
PYTHONPATH=$PWD/tools python skills/tirx-wiki/rubin/run_checks.py            # all cases, no GPU
PYTHONPATH=$PWD/tools python skills/tirx-wiki/rubin/run_checks.py G2 --gpu   # one group, plus SM107 GPU
```

---

## G1 Larger on-chip working set

Most tile-pipelined kernels size two things from on-chip capacity:

- **How many stages are in flight.** To hide memory latency, bytes in flight
  per SM must reach bandwidth × latency.
- **How large a tile is.** A larger tile reuses each loaded byte for more
  FLOPs.

Rubin raises both limits.

### Oversized shared memory (327KB per block)
*CC 10.7, CUDA Programming Guide compute-capabilities table.*

- **Problem.** On SM100 a block gets at most 227KB of shared memory. A
  pipeline whose stage is 32–64KB fits only 3–7 stages. If that is fewer
  than bandwidth × latency requires, the consumer stalls on every refill.
  Tile sizes face the same cap.
- **Saves.** Nothing is removed; the limit moves. SM107 has 328KB of shared
  memory per SM, and one block may use up to 327KB, about 44% more bytes
  for stages or larger tiles.
- **Speeds up.**
  - Latency-bound streaming loops (GEMV, decode attention, weight-streaming
    GEMM), when the SM cannot keep enough bytes in flight.
  - Reuse-bound tiles: a larger tile does more FLOPs per byte loaded.
  - Kernels that need a large smem-resident operand, such as attention with
    a large head dimension.
- **Measured.** No instruction cost: this is a capacity limit. The relevant
  machine parameter is that one SM needs 64–128 KB of TMA loads in flight to
  reach its own bandwidth (~93 B/clk from HBM). Extra stages therefore help
  when bytes in flight *per SM* are the limit, e.g. when few SMs carry the
  traffic, not when every SM streams and the chip's total bandwidth is the
  limit.
- **No gain when.**
  - A 327KB block takes the whole SM's shared memory, so the design must be
    one CTA per SM; no gain if the kernel relies on 2+ CTAs/SM.
  - The kernel already saturates bandwidth with fewer stages.
  - The data is in static shared memory: ptxas caps that at 227KB.
  - The unified L1/shared storage is finite, so more shared memory leaves
    less L1 `[VERIFY]`.
- **TIRx.**
  ```python
  T.device_entry(launch=T.cuda.LaunchConfig(grid=..., block=...,
      dynamic_smem_bytes=321 * 1024, shared_memory_mode="allow_oversized"))  # or "prefer_oversized"
  buf = T.alloc_tensor(ty_args=[T.Tensor((n,), "float32", scope="shared.dyn")])
  ```
  - Dynamic shared memory only, with an explicit mode.
  - The PyPI 0.1.0 wheel's CUDA runtime is built with CUDA 13.1 and drops
    the mode. Rebuild the TIRx CUDA runtime against CUDA ≥ 13.4 headers.
  - In 0.1.0, more than 227KB without a mode is accepted only with a
    cluster launch (`cluster=1` works). Fixed on tvm-tirx `main`
    (apache/tvm-tirx#256).
  - A tcgen05 operand at or above 256KB needs the SM107 15-bit descriptor
    start field. In 0.1.0, `T.cuda.tcgen05.encode_matrix_descriptor` writes
    only 14 bits and silently truncates the address (fixed on `main`,
    apache/tvm-tirx#254). Workaround:
    `desc = (desc & ~0x7FFF) | (cvta_generic_to_shared(ptr) >> 4)`.
  - Until mlc-ai/TIRx-harness#64 lands, NumSim and the checkers reject such
    an operand ("reserved bits"), although the kernel is correct.
- **Example.** [g1_oversized_smem.py](kernels/g1_oversized_smem.py): a
  10-stage × 32KB TMA ring GEMV.

### 576-column TMEM and exclusive allocation
*`tcgen05.alloc.exclusive`, sm_107f, PTX 9.4 (§9.7.18.7.1).*

- **Problem.**
  - Tensor memory holds the MMA accumulators, scale factors and A operands.
  - On SM100, an allocation is a power of two up to 512 columns. A 128×N
    fp32 accumulator uses N columns, so N is capped at 512 per CTA.
  - Non-power-of-two needs waste space: an accumulator plus one scale
    buffer can round up to the next power of two.
- **Saves.**
  - `.exclusive` drops the power-of-two rule: any multiple of 32 columns,
    up to 576 on sm_107f.
  - 64 more usable columns, and no columns lost to rounding.
- **Speeds up.**
  - Wider N tiles per CTA: fewer CTAs share the same A, so A is re-read
    from L2/HBM fewer times.
  - Room for a TMEM-resident buffer next to a full-width accumulator: scale
    factors, a TMEM A operand, or a second accumulator that lets the
    epilogue overlap the next tile's MMA.
- **Measured.** Alloc 248 / dealloc 255 cyc for 576 columns, the same as
  for 512. The extra columns are free.
- **No gain when.**
  - Exclusive means the CTA owns that TMEM and cannot share it with a
    co-resident CTA, which fits a one-CTA-per-SM design only.
  - The tile already fits in ≤ 512 power-of-two columns.
- **TIRx.** `T.ptx.tcgen05.alloc` / `dealloc` with the `.exclusive`
  qualifier. A non-exclusive allocation above 512 columns is rejected by the
  checkers and is an illegal instruction on the GPU.
- **Example.** [g1_tmem576.py](kernels/g1_tmem576.py): a 128×576 wide-N
  GEMM, with an A operand placed above 256KB of shared memory.

---

## G2 Tensor core operand supply and formats

Once a tensor core is fast enough, an MMA is often limited by how fast it
can be fed: shared-memory read bandwidth (128 B/clk/SM), weight bytes from
HBM, and the smem slot cycle. These features cut bytes per useful MAC, or
free buffers sooner.

### Collector buffer for B (`collector::b`)
*`tcgen05.mma ... .collector::b::{fill,use,lastuse,discard}`, sm_107f, PTX
9.4. SM100 has the collector only for A.*

- **Problem.** Every `tcgen05.mma` reads B from shared memory. When
  consecutive MMAs use the same B tile, such as two M-subtiles against one B,
  the same bytes are read again for each MMA.
- **Saves.** `fill` reads B once into the collector; later `use` /
  `lastuse` MMAs read it from there. With R MMAs sharing one B, smem reads of
  B drop by (R−1)/R. If A also comes from TMEM, the reusing MMAs read no smem
  at all.
- **Speeds up.** MMAs bound by smem read bandwidth rather than math. The
  freed bandwidth also serves concurrent TMA writes and epilogue traffic.
- **Measured.** f16, M=128, A and B in smem, B reused by 4 MMAs (cyc/MMA):

  | N | collector::b | plain MMA |
  |---|---|---|
  | 64 | 44.5 | 48.0 |
  | 96 | 48.0 | 56.0 |
  | 128 | 64 | 64 |
  | 256 | 128 | 128 |

  It gains only where the smem read is the limit, i.e. 64 ≤ N < 128 with A
  in smem. At N ≥ 128 the math (N/2 cyc) is the limit. No effect with A in
  TMEM, and no effect on latency.
- **No gain when.**
  - The reuse is not back-to-back in issue order; an MMA with a different B
    in between breaks it.
  - Large-tile dense GEMMs that are math-bound.
  - The hardware does not check that the collector holds the right B; the
    program must guarantee it.
- **TIRx.** A qualifier on `T.ptx.tcgen05.mma`.
- **Example.** [g2_blockscaled_ue5m3.py](kernels/g2_blockscaled_ue5m3.py):
  the same NVFP4 GEMM with and without the collector, with identical results.

### Early release of A (`tcgen05.commit.sync_restrict::shared::read::mma::a`)
*sm_107f, PTX 9.4.*

- **Problem.** A `tcgen05.commit` arrives on the mbarrier only when the prior
  MMAs complete. The producer cannot refill the A smem slot until then,
  although the MMA finished reading A much earlier.
- **Saves.** This commit arrives as soon as the prior MMAs have read A from
  shared memory, so the time between "A read" and "MMA done" no longer holds
  the slot.
- **Speeds up.** The A ring cycle: the next A load starts earlier, so a
  short ring hides more latency.
- **Measured.** With ≥ 4 MMAs in flight, the A slot is freed earlier by ~0,
  ~40 and ~290 cyc at N = 64, 128 and 256. Commits complete in issue order,
  so issue this commit **before** the plain one.
- **No gain when.**
  - Small N: the read and the math finish at almost the same time.
  - A lives in TMEM, or the ring already has enough slack.
  - It does not signal MMA completion; a plain commit is still needed before
    reading the accumulator.
- **TIRx.** Accepted as a raw `T.ptx` string.
- **Example.** None yet.

### Codebook weights (`decompress::lut::b`)
*`tcgen05.mma.kind::f8f6f4.decompress::lut::b`, sm_107f, PTX 9.4.*

- **Problem.** With weights quantized to a small codebook (e.g. 3-bit
  indices into 8 FP8 values), SM100 must expand the indices to FP8 in
  registers or smem before the MMA. That costs ALU work, extra smem writes
  and reads, and FP8-size smem space.
- **Saves.**
  - The MMA reads the packed indices directly, 3 bits per element instead of
    8, and looks them up in a table.
  - Descriptor bit 53 selects which 24-byte half of the 48 bytes read is
    used.
  - The dequantization pass disappears; weights in HBM stay 3-bit.
- **Speeds up.** Weight-bandwidth-bound GEMMs, such as decode and
  small-batch linear layers.
- **Measured.** Cycles per K element:

  | N | LUT-B (K=64) | `f8f6f4` K=32 | dense `f8f6f4` K=64 |
  |---|---|---|---|
  | 64 | **1.38** | 1.5 | 1.5 |
  | 128 | **1.75** | 2.0 | 2.0 |
  | 256 | **2.5** | 4.0 | 3.0 |

  LUT-B is the fastest FP8 form at every N. It reads 41–58% of the smem
  bytes of a dense K=64 MMA. The index layout reads 48 B padded to 64 B, so
  smem weight bytes only halve rather than shrink 8/3×.
- **No gain when.** The model does not use codebook quantization, or the
  GEMM is compute-bound at large batch, where weight bytes are amortized.
- **TIRx.** A qualifier chain on `T.ptx.tcgen05.mma`.
- **Example.** [g2_lut_b_spcompress.py](kernels/g2_lut_b_spcompress.py).

### Dense `f8f6f4` with K=64
*`tcgen05.mma.kind::f8f6f4` with K=64 per MMA on sm_107. SM100 uses K=32.*

- **Problem.** At K=32 an FP8 MMA is often limited by issue: one MMA per
  ~45 cyc per thread, so small and medium N cannot reach the math rate.
- **Saves.** Half as many MMAs per K.
- **Measured.** 64 + 0.5·N cyc per MMA, bound by the smem read. That is
  faster per K element than K=32 only at N=256 (3.0 vs 4.0 cyc); at
  N = 64 and 128 it is the same (see the table above).
- **No gain when.** N ≤ 128.
- **Example.** None.

### UE5M3 scale factors
*Scale type for block-scaled `tcgen05.mma{.sp}`, sm_107f, PTX 9.4. UE5M3 is
an unsigned 8-bit float with 5 exponent bits, 3 mantissa bits and no
infinity; its exponent bias is 15.*

- **Problem.** Block-scaled FP4 needs a per-block scale, and the existing
  formats each give something up:
  - UE8M0 is a power of two only, so up to about 2× of each block's range is
    wasted.
  - UE4M3 has a mantissa but only 4 exponent bits, so limited dynamic range
    across blocks.
- **Saves.** Quantization error, not time: scale steps of 1/8 instead of 2×,
  with a wide exponent. Storage stays 1 byte per block.
- **Speeds up.** Indirectly: better FP4 accuracy can let a model stay in FP4
  instead of falling back to FP8.
- **Measured.** No MMA-level measurement. For the conversions that produce
  and read UE5M3, see [`ue5m3x2`](#new-conversion-formats-and-modes-ue5m3x2-rz-pzo).
- **No gain when.** UE8M0 is already accurate enough.
- **TIRx.** Selected through instruction-descriptor bits; the quantizer
  emits scales with `cvt ... .ue5m3x2`.
- **Example.** [g2_blockscaled_ue5m3.py](kernels/g2_blockscaled_ue5m3.py)
  (GEMM), [g3_softmax_quant.py](kernels/g3_softmax_quant.py)
  (`g3_quant_fp4_ue5m3`, quantizer).

### Wider integer MMA (`kind::ti16`)
*`tcgen05.mma{.sp,.ws}.kind::ti16`, sm_107f, PTX 9.4. Operands are
`.s1z4m11`, a 16-bit container for signed integers in [−(2¹¹−1), 2¹¹−1],
accumulated in S32.*

- **Problem.** Higher-precision integer products, such as 12-bit quantized
  operands or schemes that split wide values into integer slices, would need
  several int8 MMAs per product plus shift-and-add recombination.
- **Saves.** One MMA multiplies 12-bit signed integers exactly.
- **Speeds up.** Exact integer or emulated high-precision GEMMs
  `[VERIFY]`.
- **Measured.** Identical to f16 in cyc/MMA and latency. It accepts
  `collector::b`.
- **Note.** `kind::i8` is **not available on sm_107**: PTX lists it for
  sm_100a/110a only, and it fails to build. On Rubin, ti16 is the integer
  MMA.
- **No gain when.** Values do not fit 12 bits signed, or K × |a| × |b|
  overflows S32.
- **Example.** [g2_sparse_ti16.py](kernels/g2_sparse_ti16.py) (sparse ti16).

### Structured-sparsity compression (`spcompress` / `spdecompress`)
*`tcgen05.ld{.red}.spcompress`, `spcompress`, `spdecompress`, sm_107a, PTX
9.4.*

- **Problem.** A sparse MMA (`tcgen05.mma.sp`) consumes 2:4-compressed
  operands plus metadata. To produce them on the fly from the previous
  layer's output, SM100 needs a separate pruning pass: top-2-of-4 selection,
  compaction and metadata packing, all in ALU code.
- **Saves.**
  - `tcgen05.ld.spcompress` selects, compacts and emits metadata while
    reading the accumulator out of TMEM, e.g. keeping the 2 largest by
    absolute value per 4.
  - `spcompress` / `spdecompress` do the same on registers.
  - The pruning pass, and its extra global round trip, disappear.
- **Speeds up.** Pipelines that feed sparse MMAs from computed data.
- **Measured.** Not measured.
- **No gain when.** The selection rule (max / abs-max) is not acceptable
  numerically, or the pipeline is dense. Ties are implementation-specific.
- **Example.** [g2_lut_b_spcompress.py](kernels/g2_lut_b_spcompress.py)
  (spcompress epilogue).

---

## G3 Non-MMA arithmetic

The work around the MMA uses ordinary ALU instructions: softmax (scale, max,
`exp2`, sum), epilogue scaling and bias, quantization, and RoPE. As the
tensor core gets faster, that work becomes the critical path. These features
cut instructions per element. Throughput is per SM per clock; "SASS ops"
counts the instructions one result needs.

### Mixed-precision packed arithmetic
*`add/sub/mul/fma` with mixed `.f16x2`/`.bf16x2`/`.f32x2` operands, e.g.
`fma.rn.f32x2.bf16x2.f32x2.f32x2` or `add.rz.bf16x2.f32x2.f32x2`; sm_107f,
PTX 9.4. Plain `.f32x2` already exists on SM100.*

- **Problem.** An epilogue that mixes bf16/f16 data with fp32 math must
  unpack bf16x2 to two f32, compute, and pack back: extra instructions per
  pair.
- **Saves.** The conversion is folded into the arithmetic. It can take bf16x2
  inputs and produce f32x2, or round f32x2 results to bf16x2/f16x2, two lanes
  per instruction.
- **Speeds up.** Issue-bound epilogues and elementwise math on 16-bit tensors
  (RoPE, residual + scale, bias + activation).
- **Measured.** Mixed `fma.f32x2` + `add.rz.bf16x2.f32x2` against unpack +
  FFMA2 + FADD2 + F2FP pack:

  | | Rubin | SM100 |
  |---|---|---|
  | Latency | 8.4 | 19.3 |
  | Throughput (words) | 31.6 | 19.7 |
  | SASS ops | 2 (`FHFMA2.F32`, `FHADD2.BF16`) | 5 |

  2.3× shorter chain and 1.6× rate, on the FMA pipe.
- **No gain when.** The kernel is memory-bound, or already all-fp32.
- **Example.** [g3_rope.py](kernels/g3_rope.py),
  [g3_softmax_quant.py](kernels/g3_softmax_quant.py).

### Packed int8/int16 arithmetic and compare
*`add/sub/min/max/neg` with `.u8x4`/`.s8x4` (`.sat`, `.relu`), and `set`
with `.u8x4/.s8x4/.u16x2/.s16x2`; sm_107f, PTX 9.4.*

- **Problem.** int8 epilogues (residual add, clamp, ReLU, compare) work per
  byte. Without packed forms each byte needs unpack, op, saturate and repack,
  or SWAR bit tricks.
- **Saves.** Four int8 lanes or two int16 lanes per instruction, with
  saturation and ReLU built in.
- **Speeds up.** int8 elementwise and epilogue code.
- **Measured.** `add.sat` / `max` / `min` / `set.eq` `.s8x4` against
  `__vaddss4`, SWAR, `__vmins4`, `__vcmpeq4`:

  | | Rubin | SM100 |
  |---|---|---|
  | Latency | 5.3 | 18–27 |
  | Throughput | **122** | 8–21 |
  | SASS ops | 1 (`VIADD.S8`, `VIMNMX.S8`, `VISET.S8`) | 4–14 |

  6–15× the rate. The new ops run on their own integer pipe, separate from
  LOP3 and FMA, so they overlap with float work.
- **No gain when.** The data is not packed int8/int16 in registers.
- **Example.** [g3_int8_epilogue.py](kernels/g3_int8_epilogue.py).

### Scaled conversion (`cvt.scaled::n1::ue8m0`)
*`cvt.rn.satfinite.scaled::n1::ue8m0.{e4m3x2,e5m2x2,e2m1x2,...}.f32`,
sm_107f, PTX 9.4.*

- **Problem.** MX quantization (FP8/FP4 values with a power-of-two block
  scale) computes `cvt(x / 2^e)`: a multiply by the inverse scale, then a
  convert.
- **Saves.** The convert takes the UE8M0 scale as an operand and applies it
  exactly, as an exponent adjustment, with no separate multiply.
- **Speeds up.** The quantize step of FP8/FP4 output epilogues.
- **Measured.** Against 2× FMUL + cvt, to e4m3x2 / e2m1x2:

  | | Rubin | SM100 |
  |---|---|---|
  | Latency | 14.4 | 20.8 |
  | Throughput | 16 | 16 |
  | SASS ops | F2FP | 2 FMUL + F2FP |

  Lower latency and 2 fewer FMA-pipe ops, but the same rate: the F2FP
  convert unit is the limit. Its value is exactness, and FMA-pipe slots freed
  for a busier fused epilogue.
- **No gain when.** Scales are not powers of two.
- **TIRx.** A `T.ptx.cvt` qualifier chain. ptxas 13.5 hits an internal
  compiler error (C7907) when the scale register is block-uniform (derived
  from `blockIdx`); under NVRTC the process can die silently. A
  thread-varying or memory-loaded scale compiles.
- **Example.** [g3_softmax_quant.py](kernels/g3_softmax_quant.py)
  (`g3_softmax_mxfp8`).

### New conversion formats and modes (`ue5m3x2`, `.rz`, `.pzo`)
*sm_107f, PTX 9.4.*

- **`ue5m3x2`.** Converts f32 to and from the UE5M3 scale type, so a
  quantizer can produce [UE5M3 scales](#ue5m3-scale-factors) directly instead
  of building the encoding with bit operations.
- **`.rz` to FP8/FP6/FP4.** Round toward zero guarantees `|q| ≤ |x|`, so a
  scaled value never rounds past the block maximum. It saves a re-check or
  clamp in quantizers that need that bound.
- **`.pzo` (positive zero output).** Results that would be −0 come out as +0,
  which saves a canonicalization where a −0 bit pattern would be misread,
  e.g. the sentinel of the [validity report](#tma-validity-report-hardware-lamport).
- **Measured.**

  | Rubin | SM100 equivalent | Latency Rubin / SM100 | Throughput Rubin / SM100 | SASS ops |
  |---|---|---|---|---|
  | `cvt.rz.satfinite.ue5m3x2.f32` | cvt f16x2 + shift/merge | 20.8 / 28.8 | 9.1 / 6.4 | F2FP / 4 |
  | `cvt.{f16x2,bf16x2}.ue5m3x2` | integer expand | 8.4 / 20.3 | 32 (f16), 16 (bf16) / 21.3 | 1 / 4–5 |

  `.rz` and `.pzo` were not measured.
- **No gain when.** Round-to-nearest and signed zero are acceptable.
- **Example.** [g3_softmax_quant.py](kernels/g3_softmax_quant.py)
  (`g3_quant_fp4_ue5m3`).

### `sin`/`cos .2pi`
*`sin/cos.approx.2pi.f32`, PTX 9.5.*

- **Problem.** RoPE and other periodic encodings compute angles in turns
  (position × frequency). Plain `sin.approx` takes radians, so each angle
  needs a multiply by 2π, which costs an instruction and loses accuracy for
  large products.
- **Saves.** The argument is in turns, so the 2π multiply and its rounding
  disappear.
- **Speeds up.** Latency of trig-heavy epilogues; accuracy at large angles.
- **Measured.** Against FMUL + `sin.approx`:

  | | Rubin | SM100 |
  |---|---|---|
  | Latency | 18.1 | 26.1 |
  | Throughput | 16 | 16 |
  | SASS ops | 1 | 3 |

  Lower latency only. Throughput is bound by MUFU, which it shares with
  `ex2`.
- **No gain when.** The kernel is throughput-bound on MUFU, or angles are not
  naturally in turns. In RoPE the error is dominated by computing
  `pos × freq` in f32, not by the sine.
- **TIRx.** `T.ptx.sin` / `cos` with the `.2pi` qualifier (`.ftz` required).
  NumSim matches the GPU within the PTX error bound, not bit for bit.
- **Example.** [g3_rope.py](kernels/g3_rope.py).

### `.noftz` f32 atomics and reductions
*`.noftz` on f32 `atom`, `red`, `cp.reduce.async.bulk`, PTX 9.4.*

- **Problem.** f32 atomic add and bulk reduce flush subnormals to zero, so
  tiny partial sums (split-K, gradient accumulation) are lost.
- **Saves.** The workaround: rescaling, or reducing in a wider type
  elsewhere.
- **Speeds up.** Nothing directly; it keeps the hardware reduction usable
  where accuracy previously forced a slower path.
- **Measured.** `red.global.add.f32` with and without `.noftz`, at 1 to 4M
  addresses: the same throughput (±0.5%). With subnormal increments the
  default form ends at exactly 0, and `.noftz` gives the exact sum.
- **No gain when.** Partial sums are never subnormal.
- **TIRx.** A subnormal f32 literal such as `T.float32(1e-40)` generates a
  constant that NVRTC rejects as out of range; pass such values at run time.
- **Example.** None.

---

## G4 Data movement

The TMA moves tiles asynchronously, but each move has fixed costs: a
descriptor, an L2 read, and cache residency decisions. These features cut
those fixed costs or the L2 traffic.

### TMA instruction-level override
*`.override::global_address` and `.override::global_dim{_stride}` on
`cp.async.bulk.tensor`, `cp.reduce.async.bulk.tensor` and
`cp.async.bulk.prefetch.tensor`; sm_107f, PTX 9.4 (§9.7.10.28.5.2).*

- **Problem.** A tensormap fixes the base address, dimensions and strides. In
  grouped GEMM or MoE, each group or expert has its own base and shape. SM100
  offers two options:
  - one host-prepared tensormap per group, passed as N descriptors;
  - a device-side rewrite: `tensormap.replace`, `cp_fenceproxy`, a
    `fence.proxy.tensormap` acquire, and a descriptor re-fetch.
- **Saves.** One descriptor serves every group. The base address, and
  optionally dim/stride, are instruction operands, which removes the rewrite,
  the proxy fences and the descriptor fetch.
- **Speeds up.** Group switches in MoE and grouped GEMM, most with many small
  ragged groups, e.g. a decode step where each expert sees a few tokens.
- **Measured.**

  | Way to retarget a TMA | Issue | Complete | Back-to-back per load |
  |---|---|---|---|
  | `.override::global_address` | 50–60 | ~366 | 53 (+20 latency with `override::global_dim_stride`) |
  | Device rewrite (replace + fences + acquire) | ~860 | ~1770 | ~900; the acquire alone ~750 |
  | Per-group descriptor in global memory, warm | same as a plain TMA | | |
  | Per-group descriptor, cold first use | +580 | | 135 |

  Retargeting with an override costs about the same as a plain TMA. It beats
  a device rewrite by far, and beats host-prepared descriptors only when
  those would be cold.
- **No gain when.**
  - A single static-shape GEMM.
  - Descriptors per group would stay warm in cache across launches.
- **TIRx.** A qualifier on `T.ptx.cp.async.bulk.tensor`. Rules:
  - with an attribute override, the tile mode must be used, the start
    coordinates must be zero, and the address override is mandatory;
  - `[addr, addr + TENSOR_MAP_LARGE_ALLOC_MIN_SIZE)` (128KB) must be
    allocated;
  - a TMA store or reduction with a dim override is clipped at the
    overridden bounds.
- **Example.** [g4_ragged_gather.py](kernels/g4_ragged_gather.py): an MoE
  ragged gather.

### 32-bit multicast mask (`multicast::cluster::32b`)
*On `cp.async.bulk{.tensor}`, `mbarrier.{arrive,arrive_drop,expect_tx,complete_tx}`
and `tcgen05.commit`; sm_107f, PTX 9.4.*

- **Problem.** The SM100 multicast mask is 16 bits, so one TMA load feeds at
  most 16 CTAs. CTAs sharing an operand beyond that each issue their own L2
  read.
- **Saves.** One L2 read and one TMA issue serve up to 32 CTAs. The matching
  mbarrier and commit forms carry the completion signal to all of them.
- **Speeds up.** L2-bandwidth-bound kernels where many CTAs consume the same
  tile, such as large-cluster GEMMs.
- **Measured.**

  | Rubin | SM100 equivalent | Rubin | SM100 |
  |---|---|---|---|
  | TMA `.multicast::cluster::32b` | 16-bit mask multicast | issue 51; arrives ~10 cyc after a local load | identical |
  | `mbarrier.arrive.release.cluster...multicast::cluster::32b` | fence + 8 `mapa` remote arrives | issue 253, round trip 776 | 292 / 817 |
  | `.relaxed` multicast arrive | 8 relaxed `mapa` arrives | issue 12, round trip 535 | 48 / 573 |

  The multicast load costs the same as with a 16-bit mask. The multicast
  arrive saves ~40 cyc per stage release (8 separate `.release` arrives cost
  2514).
- **No gain when.**
  - The cluster has 16 CTAs or fewer: the 16-bit mask already covers it.
  - On VR200 the device maximum is 28 CTAs with non-portable sizes allowed
    (8 portable), so 32 is out of reach.
  - No cross-CTA operand sharing.
- **TIRx.** Clusters above 8 need the
  `CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED` function attribute.
  TIRx 0.1.0 cannot set it, so such launches fail with
  `CUDA_ERROR_INVALID_CLUSTER_SIZE`; fixed on tvm-tirx `main`
  (apache/tvm-tirx#258).
- **Example.** [g4_multicast32.py](kernels/g4_multicast32.py): a cluster
  GEMM broadcast with the 32-bit mask.

### im2col stores (`im2col_no_offs::w`)
*On `cp.async.bulk.tensor` (store) and `cp.reduce.async.bulk.tensor`,
sm_107f, PTX 9.4 (§5.5.5).*

- **Problem.** `im2col::w` exists only for loads. A convolution output or
  backward path that scatters or reduces an im2col-shaped tile back into the
  NHWC tensor must issue tiled stores per pixel row, or compute the addresses
  itself.
- **Saves.** The TMA store/reduce does the im2col address generation.
- **Speeds up.** Convolution kernels whose output or weight-gradient
  reduction is naturally im2col-shaped `[VERIFY]`.
- **Measured.** Not measured.
- **No gain when.** The bounding box can leave the tensor: there are no
  negative offsets, and an out-of-bounds coordinate is a runtime error.
- **Example.** None.

### TensorMap allocation class (`alloc_class`)
*`tensormap.replace...alloc_class` and `tensormap.query.alloc_class_large`,
PTX 9.5, sm_90a+ (not SM107-only).*

- **Problem.** A tensormap records whether its tensor lies in a "large"
  allocation (at least 128KB accessible from the global address). A
  device-side rewrite of the base address silently resets the class to small.
- **Saves.** Device code can keep or set the class when rewriting a
  descriptor, and query it.
- **Speeds up.** Correctness more than speed: device-rewritten descriptors
  keep the large-allocation property.
- **Measured.** `tensormap.replace .alloc_*` 1–35 cyc; `tensormap.query` 78
  cyc. A TMA through a large-class descriptor took 770 cyc against 609
  through a small one; not explained, re-check before relying on it.
- **No gain when.** Descriptors come from the host: `cuTensorMapEncode*`
  already picks large exactly when the encoded span is at least 128KB.
- **TIRx.** Rules that NumSim enforces, as measured on SM107:
  - an out-of-bounds TMA through a large-class descriptor needs 128KB
    accessible from the global address (PTX makes it undefined otherwise);
  - `tensormap.query` touches the descriptor address of every lane that
    reaches it, even lanes whose predicate is false, so guard it with a
    branch, not a predicate, when some lanes hold invalid addresses.
- **Example.** [g4_tensormap_alloc_class.py](kernels/g4_tensormap_alloc_class.py).

### L2 priority controls (`eviction_priority` on bulk prefetch, `applypriority`)
*`cp.async.bulk.prefetch{.tensor}.L2.level::eviction_priority`,
`applypriority.async.bulk{.tensor}`; sm_107f, PTX 9.4.*

- **Problem.** L2 holds weights reused across CTAs and time, plus
  activations streamed once. Without hints the stream evicts the reused
  data, which is then refetched from HBM. On SM100, setting the priority of a
  bulk range means touching it with cache-policy loads.
- **Saves.**
  - A bulk prefetch pulls a range into L2 with a chosen eviction priority,
    e.g. evict_last for weights about to be reused.
  - `applypriority` changes the priority of a resident range without moving
    data, e.g. demoting it when its reuse ends.
- **Speeds up.** L2-capacity-bound kernels and multi-kernel pipelines that
  reuse weights or KV across steps.
- **Measured.** `.L2::cache_hint` evict_first/last adds 0 cyc to the load;
  `applypriority` costs 4 cyc per line; `createpolicy` 19 cyc, once.
- **No gain when.** The working set fits L2 anyway, or nothing is reused.
  These are hints only.
- **Example.** [g4_ragged_gather.py](kernels/g4_ragged_gather.py).

### Safe L1 prefetch (`prefetch.valid_addr`, `.L1::32B`)
*PTX 9.4.*

- **Problem.** A software prefetch of a computed address, such as the next
  gathered row, may target an invalid address, so the hardware treats it
  cautiously.
- **Saves.** `.valid_addr` promises that the address is valid, and `.L1::32B`
  that at least 32 bytes are.
- **Speeds up.** Irregular gathers (embedding lookup, paged-KV indirection,
  MoE token gather) where the next address is known early.
- **Measured.** `prefetch.global.L1::32B.valid_addr` compiles to a 1-byte
  load (`LDG.E.U8`), issues in 5 cyc and fills L1: a load ≥ 400 cyc later
  (L2 source) or ≥ 1200 cyc later (HBM source) hits L1. The SM100
  `prefetch.global.L1` (`CCTL.E.PF1`) never yielded an L1 hit, only L2.
- **No gain when.** The address is not known far enough ahead, or the data
  comes through TMA. An invalid address is undefined behavior.
- **Example.** [g4_ragged_gather.py](kernels/g4_ragged_gather.py).

### Read-only proxy loads (`ld.proxy::readonly`)
*PTX 9.4.*

- **Problem.** An ordinary load must stay coherent with writes through other
  proxies and aliases.
- **Saves.** The qualifier declares the location read-only for the kernel's
  lifetime, which drops those obligations.
- **Speeds up.** Loads of constants with a warp-uniform address.
- **Measured.** With a warp-uniform address it compiles to `LDCU`: L1 18,
  L2 276, HBM 916 cyc, against 37–39 / 291 / 943 for `ld.global` and
  `ld.global.nc`. With a per-thread address it compiles to the plain `LDG`
  and gains nothing.
- **No gain when.** The address varies per thread. If anything writes the
  location during the kernel, results are undefined.
- **Example.** None.

---

## G5 Synchronization and hand-off

Each hand-off between producer and consumer has a fixed cost: a flag write,
a fence, and a wait. These features remove one of those steps, or narrow a
fence or wait to what really conflicts.

### TMA validity report ("hardware Lamport")
*`.report_mechanism` (`mbarrier::report::validity::per_16bytes::*`,
`per_element::ff`) on `cp.async.bulk{.tensor}`, `mbarrier.init.layout::v1`,
`mbarrier.*wait.phase_type::{primary,conditional}`; sm_107f, PTX 9.4.*

- **Problem.** A cross-CTA or cross-kernel hand-off usually goes: the
  producer writes data, fences, and writes a flag; the consumer polls the
  flag, then loads the data. Software "Lamport" schemes drop the flag by
  pre-filling the buffer with a sentinel (e.g. −0) and polling the data
  itself, but the consumer must then check the data in registers.
- **Saves.** The TMA load itself reports whether each 16-byte chunk (or
  element) still holds the sentinel, and the mbarrier wait returns that
  verdict. The flag write, flag poll, producer fence and register check go
  away.
- **Speeds up.** The latency of fine-grained hand-offs: chains of short
  kernels (often with PDL) and CTA-to-CTA hand-offs in megakernels.
- **Measured.** The copy with a report costs the same as without (+0 cyc).
  One poll costs ~280 cyc; reading the report costs 46.5 cyc, or 0 when
  folded into `try_wait`. The software Lamport poll (`ld.relaxed.v4` +
  compare, full warp) costs ~555 cyc up to 1KB and 1023 at 4KB. Half the
  cost per poll.
- **No gain when.** The hand-off cost is already amortized over long
  kernels. Each hardware retry is a whole bulk copy plus a barrier wait.
- **TIRx.** Qualifiers on `cp.async.bulk` and the `mbarrier` ops. Producer
  rules:
  - never write the sentinel: use `cvt ... .pzo`, or an explicit
    `add.rn.f32` with +0.0. TVMScript 0.1.0 folds `v + 0.0` away, which
    keeps −0 (fixed on tvm-tirx `main`, apache/tvm-tirx#255);
  - write each location once;
  - write each 16-byte chunk with one 16-byte store;
  - re-arm the buffer with sentinels between uses.

  Racecheck reports this pattern as an error, because it orders by data
  values rather than by synchronization.
- **Example.** [g5_lamport.py](kernels/g5_lamport.py).

### Read-only release to the async proxy
*`fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster`,
PTX 9.4.*

- **Problem.** A consumer that reads a TMA-filled smem stage with ordinary
  loads must order those reads before the next TMA write into the stage,
  because they are different proxies. The general `fence.proxy.async`
  orders all prior generic accesses, both reads and writes.
- **Saves.** A release fence restricted to prior reads of `shared::cluster`,
  the minimum needed to hand a stage back to the TMA.
- **Speeds up.** The consumer-release step of TMA rings with generic
  consumers (softmax or epilogue warps reading smem).
- **Measured.**

  | Fence | Cost |
  |---|---|
  | `...sync_restrict::shared::cluster::read.cluster` | ~0, no SASS; **56** with bulk stores in flight |
  | `...sync_restrict::shared::cta.cluster` | 7, same SASS as the CTA fence |
  | `fence.proxy.async.shared::cta` (SM100) | 7; 0 with bulk stores in flight |
  | `fence.proxy.async` (full) | 124 |

  It beats only the full fence. It is not cheaper than the CTA-scoped
  fence, and costs more when bulk stores are pending.
- **No gain when.** The CTA-scoped fence suffices. The fence is
  non-cumulative and covers reads only; a consumer that also wrote the stage
  needs the full fence.
- **TIRx.** `T.ptx[...]` in 0.1.0 does not accept this fence; emit it as
  inline asm through `T.cuda.func_call`. Racecheck requires a proxy fence
  between generic reads of a TMA-filled stage and handing it back to the
  TMA. CUTLASS pipelines often omit it, but the PTX proxy rules require it.
- **Example.** None.

### One-sided alias fences
*`fence.proxy.alias.{acquire,release}.sys` (PTX 9.4), and
`fence.alias.sync_restrict::read.release.sys` (PTX 9.5, sm_90+, not
SM107-only).*

- **Problem.** Accessing the same physical memory through two virtual
  addresses behaves like two proxies, so ordering needs an alias fence, e.g.
  between the unicast and multicast mappings of one buffer. The older form
  is bidirectional.
- **Saves.** A release-only fence on the producer and an acquire-only fence
  on the consumer. When the producer only *read* the aliased buffer ("done
  reading your partials, you may overwrite"), a read-only release.
- **Speeds up.** Hand-offs over aliased buffers, such as split-K workspaces
  and multicast buffers.
- **Measured.**

  | Fence | Rubin | SM100 `fence.proxy.alias` |
  |---|---|---|
  | `fence.proxy.alias.acquire.sys` | **4** | 1782 |
  | `fence.proxy.alias.release.sys` | 1723 | 1782 |
  | `fence.alias.sync_restrict::read.release.sys` | ~1, no SASS | 1782 |

  Large savings on the acquire side and for the read-only release.
  Release-only still compiles to a full system memory barrier.
- **No gain when.** The buffer is not accessed through aliases.
- **TIRx.** `T.ptx[...]` in 0.1.0 does not accept
  `fence.proxy.alias.{release,acquire}.sys`; use inline asm through
  `T.cuda.func_call`. Racecheck models the read-only release as a full
  release and reports the result as `incomplete`.
- **Example.** [g5_restricted_wait.py](kernels/g5_restricted_wait.py)
  (split-K cases).

### Restricted bulk wait (`wait_group.sync_restrict::proxy::async`)
*PTX 9.5, sm_100+ (not SM107-only).*

- **Problem.** Before reusing a smem staging buffer, a TMA-store epilogue
  waits for the bulk store to finish reading it. The plain wait also orders
  the store before all later generic accesses.
- **Saves.** The wait orders only against later async-proxy accesses, for
  when the next writer of the buffer is itself a TMA.
- **Measured.** Same SASS as `wait_group.read` (`DEPBAR.LE SB0`) and the same
  time, also before a following smem write or TMA. The plain wait is at most
  1 cyc slower. No speed difference; its value is stating the minimum
  ordering.
- **No gain when.** Always, for speed, on this part. If the next writer is a
  generic store, this wait is insufficient, and Racecheck reports it.
- **Example.** [g5_restricted_wait.py](kernels/g5_restricted_wait.py)
  (epilogue cases).

---

## G6 Placement

### Locality domains
*`%locality_domain_id`, `%locality_domain_supplemental_sm` (PTX 9.5,
sm_100+). Host side: green contexts localized with
`cudaDevSmResourceGroupLocalityDomainId`, and memory allocated in a locality
domain (CUDA Programming Guide §4.8; apache/tvm-tirx#242).*

- **Problem.** A locality domain is a portion of the GPU with its own SMs and
  device memory. A CTA that reads memory attached to another domain pays for
  the longer path, and by default CTAs and allocations ignore domains.
- **Saves.** Cross-domain traffic: allocate memory in a domain and run on
  that domain's SMs, through a green context, or read the domain ID and pick
  the matching replica or queue.
- **Speeds up.** Memory-bound kernels whose read-only operands can be
  replicated or partitioned per domain (decode weights, KV pages), and
  persistent schedulers that keep each domain's work local `[VERIFY]`.
- **Measured.**
  - Topology on this part: 2 domains of 94 SMs, plus 12 supplemental SMs
    split 6/6; domains alternate by SM pair. Supplemental SMs may report a
    different domain ID from one launch to the next.
  - Dependent HBM load: 766 cyc from memory in the CTA's own domain, 947
    from a default `cudaMalloc`, 1179 from the other domain. An L2 hit costs
    298 in all three cases.
  - Reading `%locality_domain_id`: ~62 cyc (`S2R SR_VIRTID`); read it once
    per CTA.
- **No gain when.**
  - Memory is localized but the CTA runs in the other domain: that is
    slower than a default allocation.
  - Compute-bound kernels, or no room to replicate data.
  - The domain count and SMs per domain depend on the system and must be
    queried.
- **TIRx.** `T.cuda.mov_sreg(32, "locality_domain_id")`. NumSim models two
  domains (`domain = cluster % 2`) and alternates the supplemental flag, so
  both code paths run under simulation.
- **Example.** [g6_locality.py](kernels/g6_locality.py): per-domain replica
  reads.

### Per-CTA global memory
*`.minperctamemory` directive, `%perctamemoryoffset`, `%perctamemorysize`;
PTX 9.4, sm_80+ (not SM107-only).*

- **Problem.** A kernel that needs private global scratch per CTA allocates a
  buffer on the host and indexes it by CTA ID; the host must know the grid
  size.
- **Saves.** The driver gives each CTA a slice, and the kernel reads its
  address from a special register.
- **Speeds up.** Mostly simplicity and memory footprint `[VERIFY]`.
- **Measured.** Not measured.
- **TIRx.** Not expressible: TIRx cannot emit `.minperctamemory`, and without
  it ptxas rejects the registers. NumSim does not model them either.
- **Example.** [g6_percta_memory.py](kernels/g6_percta_memory.py) documents
  the gap.
