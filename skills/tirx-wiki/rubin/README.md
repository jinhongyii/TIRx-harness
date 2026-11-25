# Rubin (SM107) features in TIRx

Rubin (VR200, compute capability 10.7, targets `sm_107a` / `sm_107f`) adds
hardware features on top of Blackwell (SM100). For each feature this page
gives:

- **Problem**: what an SM100 kernel has to do without the feature;
- **Mechanism**: what the new instruction or mode does instead;
- **Measured**: instruction-level microbenchmark numbers on VR200, next to the
  SM100 instruction sequence that does the same job;
- **TIRx**: the spelling, copied from a working kernel, and the rules and
  pitfalls that still apply, with the exact error text where there is one;
- **Example**: a runnable kernel in [kernels/](kernels/).

The page states measured costs, not whether a feature pays off. Whether it
does depends on where the kernel's critical path is; work that out from the
numbers for the kernel at hand.

Scope: features that matter inside one GPU. `fabric.*` and `multimem.*`
(multi-GPU) are out of scope. `tcgen05.shift`, `.ashift`, `kind::i8` and
`K=96` already exist on SM100/SM103 and are not Rubin features. Some PTX
9.4/9.5 additions also work on older targets; they are marked *(not
SM107-only)*.

TIRx versions: "0.1.0" is the current PyPI release of `apache-tvm-tirx`.
Several TIRx problems found on Rubin are fixed on tvm-tirx `main` but not in
0.1.0; each one gives the 0.1.0 workaround and the upstream fix.

To find a feature, search this file for the PTX spelling (e.g.
`collector::b`), the TIRx spelling, or the error message.

## Reading the measurements

- All numbers are **SM cycles** on a VR200 engineering sample (200 SMs,
  112 MiB L2). Production parts may differ.
- The SM clock is about 1.71 GHz, and about 1.56 GHz under sustained MMA
  load.
- **Latency** is one thread running a dependent chain. **Throughput** is
  independent chains at saturation, in ops per clock per SM. **SASS ops** is
  the number of instructions per result.
- Every number was taken with both `clock64` and IKET in the same launch;
  they agree within 1%.
- "SM100" columns are the SM100 instruction sequences run **on VR200**, not
  on real SM100 hardware.
- Measurement pitfalls:
  - Code around the timer changes the result; the timer itself costs 1
    cycle. Reading the clock between the phases of a poll serialized it
    (about 470 cycles instead of 279).
  - Compare numbers only within one build. The same alias fence costs 2085
    cycles in an nvcc build and 1782 in a TIRx/NVRTC build. Some ops are
    slower in TIRx-generated code than in raw CUDA (LOP3 5.6 vs 4.3, L1 load
    39 vs 37); not investigated.
  - A plain `ld/st.shared` in a timed baseline can be removed by the
    compiler. Use `.volatile` or `asm volatile`.

## Overview

| Feature | PTX | Key numbers (Rubin vs SM100 sequence) |
|---|---|---|
| [Oversized shared memory](#oversized-shared-memory-327kb-per-block) | launch attribute | 327KB vs 227KB per block |
| [576-column TMEM](#576-column-tmem-and-exclusive-allocation) | `tcgen05.alloc.exclusive` | alloc 248 / dealloc 255, same as 512 columns |
| [B collector](#collector-buffer-for-b-collectorb) | `collector::b` | A, B in smem: N=64 / 96: 44.6 / 48.1 vs 48.1 / 56.1 cyc/MMA; N=128 / 256: same cyc, smem bytes read per MMA 8192 → 5120 / 12288 → 6144 |
| [Early A release](#early-release-of-a-tcgen05commitsync_restrictsharedreadmmaa) | `commit.sync_restrict::shared::read::mma::a` | A freed ~0 / ~40 / ~290 cyc earlier at N=64/128/256 |
| [Codebook weights](#codebook-weights-decompresslutb) | `decompress::lut::b` | 1.38 / 1.75 / 2.5 cyc per K at N=64/128/256 vs 1.5 / 2.0 / 4.0 |
| [Dense FP8 K=64](#dense-f8f6f4-with-k64) | `kind::f8f6f4`, idesc bit 29 | 64 + 0.5·N cyc/MMA |
| [UE5M3 scales](#ue5m3-scale-factors) | block-scale idesc | not measured |
| [12-bit integer MMA](#wider-integer-mma-kindti16) | `kind::ti16` | same as f16 |
| [Sparse compression](#structured-sparsity-compression-spcompress--spdecompress) | `spcompress` | not measured |
| [Mixed packed math](#mixed-precision-packed-arithmetic) | `fma.rn.f32x2.bf16x2...` | lat 8.4 vs 19.3; 31.6 vs 19.7 words/clk |
| [Packed int8](#packed-int8int16-arithmetic-and-compare) | `add.sat.s8x4`, ... | lat 5.3 vs 18–27; 122 vs 8–21 ops/clk |
| [Scaled cvt](#scaled-conversion-cvtscaledn1ue8m0) | `cvt...scaled::n1::ue8m0` | lat 14.4 vs 20.8; 16 vs 16 |
| [UE5M3 cvt, `.rz`, `.pzo`](#new-conversion-formats-and-modes-ue5m3x2-rz-pzo) | `cvt...ue5m3x2` | lat 20.8 vs 28.8 (encode), 8.4 vs 20.3 (decode) |
| [Trig in turns](#sincos-2pi) | `sin/cos.approx.2pi` | lat 18.1 vs 26.1; 16 vs 16 |
| [`.noftz` reductions](#noftz-f32-atomics-and-reductions) | `red/atom...noftz.f32` | same throughput as default |
| [TMA override](#tma-instruction-level-override) | `.override::global_address` | 53 vs ~900 cyc per retargeted load |
| [32-bit multicast](#32-bit-multicast-mask-multicastcluster32b) | `multicast::cluster::32b` | load: same as 16-bit; arrive: 776 vs 817 round trip |
| [im2col stores](#im2col-stores-im2col_no_offsw) | `im2col_no_offs::w` | not measured |
| [Allocation class](#tensormap-allocation-class-alloc_class) | `tensormap.replace .alloc_*` | replace 1–35, query 78 |
| [L2 priority](#l2-priority-controls-eviction_priority-on-bulk-prefetch-applypriority) | `applypriority`, `eviction_priority` | +0 on load; 4 cyc/line |
| [L1 prefetch](#safe-l1-prefetch-prefetchvalid_addr-l132b) | `prefetch.L1::32B.valid_addr` | fills L1; SM100 form never hit L1 |
| [Read-only loads](#read-only-proxy-loads-ldproxyreadonly) | `ld.global.proxy::readonly` | uniform address: L1 18 vs 37–39 |
| [Validity report](#tma-validity-report-hardware-lamport) | `mbarrier::report::validity` | poll ~280 vs ~555 (≤1KB) |
| [Read-only async release](#read-only-release-to-the-async-proxy) | `fence.proxy.async::generic.release.sync_restrict...` | ~0 (56 with stores in flight) vs 7 (CTA) / 124 (full) |
| [One-sided alias fences](#one-sided-alias-fences) | `fence.proxy.alias.{acquire,release}.sys` | acquire 4, release 1723 vs 1782 |
| [Restricted bulk wait](#restricted-bulk-wait-wait_groupsync_restrictproxyasync) | `wait_group.sync_restrict::proxy::async` | same SASS and time as `.read` |
| [Locality domains](#locality-domains) | `%locality_domain_id` | HBM 766 local / 947 default / 1179 remote; 128 MiB stream 25.0 vs 28.4 µs |
| [Per-CTA memory](#per-cta-global-memory) | `.minperctamemory` | not expressible in TIRx |

## Machine parameters

| Parameter | Value |
|---|---|
| `tcgen05.mma` issue, one thread | ~45–48 cyc per MMA after the first (~100–120) |
| f16/ti16 MMA math, M=128 | N/2 cyc per K=16 MMA (4096 MAC/clk/SM) |
| Shared-memory operand read by MMA | 128 B/clk/SM |
| Single MMA latency (issue → commit observed) | 180–280 cyc |
| TMA issue (issuing thread blocked) | ~47 cyc per `cp.async.bulk.tensor` |
| TMA small-tile completion | ~330 cyc from L2; 700–1150 cyc from HBM |
| TMA bandwidth of one SM, rest of the chip idle | ~114 B/clk from L2; ~93 B/clk from HBM; reached with ≥ 64–128 KB in flight |
| Dependent global load | L1 37–39, L2 ~290, HBM ~940 cyc |
| TMEM alloc / dealloc | ~245 / ~257 cyc, regardless of column count |
| `clock64` read | 1 cyc (`CS2R SR_CLOCKLO`) |

## Example kernels

[kernels/](kernels/) holds one example kernel per feature: the TIRx source of
the kernel only, written as TVMScript and parsed with
[kernels/source.py](kernels/source.py). Each has been checked clean by
Synccheck and Racecheck, matches an independent NumPy reference in NumSim,
and matches it on a VR200 GPU. To run one, write the host side as for any
TIRx kernel: compile it for `sm_107a` and pass torch tensors and TensorMaps.

---

## G1 On-chip capacity

### Oversized shared memory (327KB per block)
*CC 10.7, CUDA Programming Guide compute-capabilities table.*

- **Problem.** On SM100 a block gets at most 227KB of shared memory, which
  bounds the number of pipeline stages and the tile size.
- **Mechanism.** SM107 has 328KB of shared memory per SM, and one block may
  use up to 327KB of dynamic shared memory after opting in with
  `cudaSharedMemoryModeAllowOversizedSharedMemory` (function or launch
  attribute). Static shared memory stays capped at 227KB by ptxas. A 327KB
  block occupies the whole SM's shared memory.
- **Measured.** Not an instruction. For sizing: one SM reaches its TMA
  bandwidth (~93 B/clk from HBM, ~114 B/clk from L2) with 64–128 KB of loads
  in flight; see [Machine parameters](#machine-parameters).
- **TIRx.**
  ```python
  T.device_entry(launch=T.cuda.LaunchConfig(grid=..., block=...,
      dynamic_smem_bytes=321 * 1024, shared_memory_mode="allow_oversized"))  # or "prefer_oversized"
  buf = T.alloc_tensor(ty_args=[T.Tensor((n,), "float32", scope="shared.dyn")])
  ```
  - The PyPI 0.1.0 wheel's CUDA runtime is built with CUDA 13.1 and silently
    drops the mode. Rebuild the TIRx CUDA runtime against CUDA ≥ 13.4
    headers.
  - In 0.1.0, more than 227KB without a mode fails with
    `oversized shared memory needs a cluster launch`; `cluster=1` works
    around it. Fixed on tvm-tirx `main` (apache/tvm-tirx#256).
  - More than 327KB is rejected at launch with `CUDA_ERROR_INVALID_VALUE`;
    the checkers report it as `invalid_launch`.
  - A tcgen05 operand at or above 256KB needs the SM107 15-bit descriptor
    start field. In 0.1.0, `T.cuda.tcgen05.encode_matrix_descriptor` writes
    14 bits and silently truncates the address (fixed on `main`,
    apache/tvm-tirx#254). Workaround, after encoding:
    ```python
    desc = T.bitwise_or(T.bitwise_and(desc, T.bitwise_not(T.uint64(0x7FFF))),
        T.cast(T.shift_right(T.cuda.cvta_generic_to_shared(T.address_of(ptr)), T.uint32(4)), "uint64"))
    ```
- **Example.** [g1_oversized_smem.py](kernels/g1_oversized_smem.py): a
  10-stage × 32KB TMA ring GEMV.

### 576-column TMEM and exclusive allocation
*`tcgen05.alloc.exclusive`, sm_107f, PTX 9.4 (§9.7.18.7.1).*

- **Problem.** On SM100 a TMEM allocation is a power of two up to 512
  columns, so a 128×N fp32 accumulator has N ≤ 512, and an accumulator plus
  another buffer rounds up to the next power of two.
- **Mechanism.** `.exclusive` allocates any multiple of 32 columns, up to 576
  on sm_107f. The CTA owns those columns exclusively. Non-exclusive
  allocations keep the power-of-two rule up to 512.
- **Measured.** Alloc 248 / dealloc 255 cyc for 576 columns; 248 / 255 for
  512.
- **TIRx.**
  ```python
  T.ptx["tcgen05.alloc.exclusive.cta_group::1.sync.aligned.shared::cta.b32"](tmem.ptr_to([0]), 576)
  T.ptx["tcgen05.dealloc.exclusive.cta_group::1.sync.aligned.b32"](tmem[0], 576)
  ```
  A non-exclusive allocation above 512 columns is reported by the checkers
  as `tcgen_invalid_columns` and raises an illegal instruction on the GPU.
- **Example.** [g1_tmem576.py](kernels/g1_tmem576.py): a 128×576 GEMM, with
  an A operand placed above 256KB of shared memory.

---

## G2 Tensor core operands and formats

### Collector buffer for B (`collector::b`)
*`tcgen05.mma ... .collector::b::{fill,use,lastuse,discard}`, sm_107f, PTX
9.4. SM100 has the collector only for A.*

- **Problem.** Every `tcgen05.mma` reads B from shared memory, also when
  consecutive MMAs use the same B tile.
- **Mechanism.** `fill` reads B into the collector; later `use` / `lastuse`
  MMAs read it from there. With R MMAs sharing one B (R ≥ 2), B is read from
  shared memory once instead of R times. The hardware does not check that
  the collector holds the intended B.
- **Measured.** f16, M=128, K=16, R=4; cyc/MMA and shared-memory bytes read
  per MMA:

  | Operands, N | plain | `collector::b` | smem bytes/MMA plain → collector |
  |---|---|---|---|
  | A, B in smem, N=64 | 48.1 | 44.6 | 6144 → 4608 |
  | A, B in smem, N=96 | 56.1 | 48.1 | 7168 → 4864 |
  | A, B in smem, N=128 | 64.1 | 64.1 | 8192 → 5120 |
  | A, B in smem, N=256 | 128.1 | 128.1 | 12288 → 6144 |
  | A in TMEM, N=64 / 96 / 128 / 256 | 45.6 / 48.1 / 64.1 / 128.1 | same | B only |

  The plain rows equal the largest of three limits: issue (~45 cyc), math
  (N/2 cyc) and shared-memory reads (bytes / 128 B/clk). Single-MMA latency
  is the same with and without the collector. f16, e4m3 and ti16 gave the
  same results.
- **TIRx.** Append the qualifier to the MMA spelling:
  ```python
  mma = "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16"
  T.ptx[mma + ".collector::a::discard.collector::b::fill"](
      tmem[0], desc_a0, desc_b, idesc, sf, sf + T.uint32(8), T.ptx.pred(kt > 0))
  T.ptx[mma + ".collector::a::discard.collector::b::lastuse"](
      tmem[0] + T.uint32(N), desc_a1, desc_b, idesc, sf, sf + T.uint32(8), T.ptx.pred(...))
  ```
- **Example.** [g2_blockscaled_ue5m3.py](kernels/g2_blockscaled_ue5m3.py):
  the same NVFP4 GEMM with and without the collector, with identical results.

### Early release of A (`tcgen05.commit.sync_restrict::shared::read::mma::a`)
*sm_107f, PTX 9.4.*

- **Problem.** `tcgen05.commit` arrives when the prior MMAs complete, so the A
  smem slot stays held until then, although the MMAs read A earlier.
- **Mechanism.** This commit arrives once the prior MMAs have read A from
  shared memory. It does not signal MMA completion; a plain commit is still
  needed before the accumulator is read.
- **Measured.** With ≥ 4 MMAs in flight, the A slot is released earlier than
  with a plain commit by ~0, ~40 and ~290 cyc at N = 64, 128 and 256.
  Commits complete in issue order: issued after a plain commit, it arrives
  no earlier than that commit.
- **TIRx.** Issue it before the plain commit:
  ```python
  T.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.sync_restrict::shared::read::mma::a.shared::cluster.b64"](a_empty.ptr_to([s]))
  T.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](acc_full.ptr_to([0]))
  ```
- **Example.** None.

### Codebook weights (`decompress::lut::b`)
*`tcgen05.mma.kind::f8f6f4.decompress::lut::b`, sm_107f, PTX 9.4.*

- **Problem.** Codebook-quantized weights (e.g. 3-bit indices into 8 FP8
  values) must be expanded to FP8 in registers or shared memory before an
  SM100 MMA.
- **Mechanism.** The MMA reads packed indices from shared memory and looks
  them up in a table copied into TMEM. The MMA reads 48 bytes per row of B;
  descriptor bit 53 selects which 24-byte half is used, so one B tile serves
  two K halves.
- **Measured.** M=128, cycles per K element (cyc/MMA ÷ K):

  | N | LUT-B, K=64 | `f8f6f4` K=32 (SM100 shape) | dense `f8f6f4` K=64 |
  |---|---|---|---|
  | 64 | 1.38 | 1.5 | 1.5 |
  | 128 | 1.75 | 2.0 | 2.0 |
  | 256 | 2.5 | 4.0 | 3.0 |

  LUT-B reads 41–58% of the shared-memory bytes of a dense K=64 MMA. One
  LUT or K=64 MMA has ~30–90 cyc more latency than a K=32 MMA. SASS:
  `UTCQMMA.LUTB`, plus one `UTCCP` for the table.
- **TIRx.**
  ```python
  T.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](tmem[0] + T.uint32(LUT_COL), desc_lut)
  T.ptx["tcgen05.mma.cta_group::1.kind::f8f6f4.decompress::lut::b"](
      tmem[0], desc_a0, desc_b, tmem[0] + T.uint32(LUT_COL), T.uint32(IDESC),
      T.uint32(0), T.uint32(0), T.uint32(0), T.uint32(0), T.ptx.pred(T.uint32(1)))
  T.ptx["tcgen05.mma.cta_group::1.kind::f8f6f4.decompress::lut::b"](
      tmem[0], desc_a1, desc_b | T.uint64(1 << 53), ...)   # second 24-byte half
  ```
- **Example.** [g2_lut_b_spcompress.py](kernels/g2_lut_b_spcompress.py).

### Dense `f8f6f4` with K=64
*`tcgen05.mma.kind::f8f6f4` with K=64 (instruction-descriptor bit 29),
sm_107. SM100 uses K=32.*

- **Problem.** At K=32 a long K loop needs one MMA, and one ~45-cycle issue
  slot, per 32 elements.
- **Mechanism.** One MMA covers K=64. Same SASS opcode (`UTCQMMA`); K is in
  the instruction descriptor.
- **Measured.** 64 + 0.5·N cyc per MMA at every N, which equals
  (A + B bytes) / 128 B/clk. K=32: max(45, N/2, bytes / 128). Per K element,
  see the table in [Codebook weights](#codebook-weights-decompresslutb).
- **TIRx.** Set bit 29 of the instruction descriptor; the MMA spelling is
  the plain `tcgen05.mma.cta_group::1.kind::f8f6f4`.
- **Example.** None.

### UE5M3 scale factors
*Scale type for block-scaled `tcgen05.mma{.sp}`, sm_107f, PTX 9.4. UE5M3 is
an unsigned 8-bit float with 5 exponent bits (bias 15), 3 mantissa bits and
no infinity.*

- **Problem.** SM100 block scales are UE8M0 (powers of two) or UE4M3 (4
  exponent bits).
- **Mechanism.** A third 1-byte scale type, selected in the instruction
  descriptor, with 1/8 steps and a 5-bit exponent.
- **Measured.** Not measured at the MMA level. The conversions that produce
  and read UE5M3 are in
  [the next G3 entry](#new-conversion-formats-and-modes-ue5m3x2-rz-pzo).
- **TIRx.** Instruction-descriptor bits (PTX Table 53, `.kind::mxf4nvf4`);
  see `_idesc` in the example. Quantizers emit scales with
  `T.ptx["cvt.rp.satfinite.ue5m3x2.f32"]`.
- **Example.** [g2_blockscaled_ue5m3.py](kernels/g2_blockscaled_ue5m3.py)
  (GEMM), [g3_softmax_quant.py](kernels/g3_softmax_quant.py)
  (`g3_quant_fp4_ue5m3`, quantizer).

### Wider integer MMA (`kind::ti16`)
*`tcgen05.mma{.sp,.ws}.kind::ti16`, sm_107f, PTX 9.4. Operands are
`.s1z4m11`: 16-bit containers for signed integers in [−2047, 2047],
accumulated in S32.*

- **Problem.** Integer products wider than 8 bits need several int8 MMAs plus
  shift-and-add recombination.
- **Mechanism.** One MMA multiplies 12-bit signed integers exactly into S32.
- **Measured.** Same cyc/MMA and latency as `kind::f16` at every N. It
  accepts `collector::b`. `kind::i8` does not exist on sm_107: PTX lists it
  for sm_100a/110a only, and it fails to build for sm_107.
- **TIRx.**
  ```python
  T.ptx["tcgen05.mma.sp.cta_group::1.kind::ti16"](...)   # sparse form; see the example for operands
  ```
- **Example.** [g2_sparse_ti16.py](kernels/g2_sparse_ti16.py).

### Structured-sparsity compression (`spcompress` / `spdecompress`)
*`tcgen05.ld{.red}.spcompress`, `spcompress`, `spdecompress`, sm_107a, PTX
9.4.*

- **Problem.** Producing 2:4-compressed operands and metadata for
  `tcgen05.mma.sp` from computed data needs a top-2-of-4 selection,
  compaction and metadata packing in ALU code.
- **Mechanism.** `tcgen05.ld.spcompress` does the selection (e.g. the 2
  largest by absolute value of each 4), compaction and metadata output while
  reading TMEM. `spcompress` / `spdecompress` do the same on registers. Ties
  are implementation-specific.
- **Measured.** Not measured.
- **TIRx.**
  ```python
  SPCOMPRESS = f"tcgen05.ld.spcompress.sync.aligned.32x32b.x{N}.max.sp::2:4.abs.f32.b2"
  T.ptx[SPCOMPRESS](*packed_regs, tmem[0] + T.uint32(warp * 32 << 16))
  T.ptx.tcgen05.wait__ld.sync.aligned()
  ```
- **Example.** [g2_lut_b_spcompress.py](kernels/g2_lut_b_spcompress.py).

---

## G3 ALU arithmetic

### Mixed-precision packed arithmetic
*`add/sub/mul/fma` with mixed `.f16x2`/`.bf16x2`/`.f32x2` operands; sm_107f,
PTX 9.4. Plain `.f32x2` already exists on SM100.*

- **Problem.** Mixing bf16/f16 data with fp32 math needs explicit unpack and
  pack instructions.
- **Mechanism.** The arithmetic instruction takes bf16x2/f16x2 inputs and
  produces f32x2, or rounds f32x2 results to bf16x2/f16x2, two lanes per
  instruction.
- **Measured.** `fma.rn.f32x2.bf16x2.f32x2.f32x2` + `add.rz.bf16x2.f32x2.f32x2`
  against unpack + FFMA2 + FADD2 + F2FP pack:

  | | Rubin | SM100 |
  |---|---|---|
  | Latency | 8.4 | 19.3 |
  | Throughput (words/clk) | 31.6 | 19.7 |
  | SASS ops | 2 (`FHFMA2.F32`, `FHADD2.BF16`) | 5 |
  | Pipe | FMA | FMA |
- **TIRx.**
  ```python
  T.ptx["fma.rn.f32x2.bf16x2.f32x2.f32x2"](out_u64[0], w_bf16x2, T.cuda.make_float2(c, c), acc_u64[0])
  ```
- **Example.** [g3_rope.py](kernels/g3_rope.py),
  [g3_softmax_quant.py](kernels/g3_softmax_quant.py).

### Packed int8/int16 arithmetic and compare
*`add/sub/min/max/neg` with `.u8x4`/`.s8x4` (`.sat`, `.relu`), and `set` with
`.u8x4/.s8x4/.u16x2/.s16x2`; sm_107f, PTX 9.4.*

- **Problem.** Without packed forms, int8 code unpacks bytes or uses SWAR bit
  tricks (`__vaddss4` and friends).
- **Mechanism.** Four int8 or two int16 lanes per instruction, with
  saturation and ReLU built in.
- **Measured.** `add.sat` / `max` / `min` / `set.eq` `.s8x4` against
  `__vaddss4`, SWAR, `__vmins4`, `__vcmpeq4`:

  | | Rubin | SM100 |
  |---|---|---|
  | Latency | 5.3 | 18–27 |
  | Throughput (ops/clk) | 122 | 8–21 |
  | SASS ops | 1 (`VIADD.S8`, `VIMNMX.S8`, `VISET.S8`) | 4–14 |

  The new opcodes run on their own integer pipe, separate from LOP3 and FMA.
- **TIRx.**
  ```python
  T.ptx["add.sat.s8x4"](d, a, b)
  T.ptx["max.relu.s8x4"](d, a, b)
  T.ptx["min.s8x4"](d, a, b)
  T.ptx["set.eq.s8x4"](d, a, b)
  ```
- **Example.** [g3_int8_epilogue.py](kernels/g3_int8_epilogue.py).

### Scaled conversion (`cvt.scaled::n1::ue8m0`)
*`cvt.rn.satfinite.scaled::n1::ue8m0.{e4m3x2,e5m2x2,e2m1x2,...}.f32`,
sm_107f, PTX 9.4.*

- **Problem.** MX quantization computes `cvt(x / 2^e)`: a multiply by the
  inverse scale, then a convert.
- **Mechanism.** The convert takes the UE8M0 scale as an operand and applies
  it as an exponent adjustment, with no separate multiply and no extra
  rounding.
- **Measured.** To e4m3x2 / e2m1x2, against 2× FMUL + cvt:

  | | Rubin | SM100 |
  |---|---|---|
  | Latency | 14.4 | 20.8 |
  | Throughput | 16 | 16 |
  | SASS ops | 1 F2FP | 2 FMUL + F2FP |

  Both forms are limited by the F2FP unit.
- **TIRx.**
  ```python
  # operand a -> upper byte, b -> lower byte
  T.ptx["cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.f32"](q16, x1, x0, scale8)
  ```
  ptxas 13.5 fails with `ptxas fatal: (C7907) Internal compiler error` when
  the scale register is block-uniform (e.g. derived from `blockIdx`); under
  NVRTC the process can die silently. A thread-varying or memory-loaded
  scale compiles.
- **Example.** [g3_softmax_quant.py](kernels/g3_softmax_quant.py)
  (`g3_softmax_mxfp8`).

### New conversion formats and modes (`ue5m3x2`, `.rz`, `.pzo`)
*sm_107f, PTX 9.4.*

- **Problem.** On SM100 a UE5M3 encoding is built with bit operations;
  rounding to FP8/FP6/FP4 is to nearest only; −0 results stay −0.
- **Mechanism.**
  - `ue5m3x2` converts f32 to and from the UE5M3 scale type.
  - `.rz` rounds toward zero, so `|q| ≤ |x|`.
  - `.pzo` turns −0 results into +0.
- **Measured.**

  | Rubin | SM100 sequence | Latency Rubin / SM100 | Throughput Rubin / SM100 | SASS ops |
  |---|---|---|---|---|
  | `cvt.rz.satfinite.ue5m3x2.f32` | cvt f16x2 + shift/merge | 20.8 / 28.8 | 9.1 / 6.4 | 1 F2FP / 4 |
  | `cvt.{f16x2,bf16x2}.ue5m3x2` | integer expand | 8.4 / 20.3 | 32 (f16), 16 (bf16) / 21.3 | 1 / 4–5 |

  `.rz` and `.pzo` were not measured.
- **TIRx.**
  ```python
  T.ptx["cvt.rp.satfinite.ue5m3x2.f32"](sc16[0], hi, lo)
  T.ptx["cvt.rn.bf16x2.ue5m3x2"](dec[0], sc16[0])
  T.ptx["cvt.rz.satfinite.pzo.e2m1x2.f32"](nib, x1, x0)
  ```
- **Example.** [g3_softmax_quant.py](kernels/g3_softmax_quant.py)
  (`g3_quant_fp4_ue5m3`).

### `sin`/`cos .2pi`
*`sin/cos.approx.2pi.ftz.f32`, PTX 9.5.*

- **Problem.** `sin.approx` takes radians, so an angle kept in turns is
  multiplied by 2π first.
- **Mechanism.** The argument is in turns; no 2π multiply.
- **Measured.** Against FMUL + `sin.approx`:

  | | Rubin | SM100 |
  |---|---|---|
  | Latency | 18.1 | 26.1 |
  | Throughput | 16 | 16 |
  | SASS ops | 1 | 3 |
  | Pipe | MUFU (shared with `ex2`) | MUFU |
- **TIRx.**
  ```python
  T.ptx["sin.approx.2pi.ftz.f32"](sn[0], turns)
  T.ptx["cos.approx.2pi.ftz.f32"](cs[0], turns)
  ```
  NumSim matches the GPU within the PTX error bound, not bit for bit.
- **Example.** [g3_rope.py](kernels/g3_rope.py).

### `.noftz` f32 atomics and reductions
*`.noftz` on f32 `atom`, `red`, `cp.reduce.async.bulk`, PTX 9.4.*

- **Problem.** f32 atomic add and bulk reduce flush subnormal operands and
  results to zero.
- **Mechanism.** `.noftz` keeps subnormals.
- **Measured.** `red.global.add.f32` with and without `.noftz`, 26M reds over
  1, 64, 4096 or 4M addresses: the same throughput (±0.5%). Adding subnormal
  increments k·2⁻¹⁴⁰ from 0, the default form ends at exactly 0 and `.noftz`
  at the exact sum.
- **TIRx.**
  ```python
  T.ptx["red.global.add.noftz.f32"](acc.ptr_to([i]), v)
  T.ptx["atom.global.add.noftz.f32"](old[0], acc.ptr_to([i]), v)
  ```
  A subnormal literal such as `T.float32(1e-40)` generates a constant that
  NVRTC rejects with `floating constant is out of range`; pass it at run time.
- **Example.** None.

---

## G4 Data movement

### TMA instruction-level override
*`.override::global_address` and `.override::global_dim{_stride}` on
`cp.async.bulk.tensor`, `cp.reduce.async.bulk.tensor` and
`cp.async.bulk.prefetch.tensor`; sm_107f, PTX 9.4 (§9.7.10.28.5.2).*

- **Problem.** A tensormap fixes base address, dimensions and strides. To
  point a TMA at another tensor, SM100 uses another descriptor (one per
  group, prepared on the host) or rewrites one on the device
  (`tensormap.replace`, `cp_fenceproxy`, `fence.proxy.tensormap` acquire).
- **Mechanism.** The base address, and optionally the dimensions and strides,
  are instruction operands that override the descriptor's.
- **Measured.**

  | Way to retarget a TMA | Issue | Complete | Back-to-back, per load |
  |---|---|---|---|
  | `.override::global_address` | 50–60 | ~366 | 53; +20 latency with `.override::global_dim_stride` |
  | Device rewrite: replace + `cp_fenceproxy` + acquire | ~860 | ~1770 | ~900 (the acquire alone ~750) |
  | Per-group descriptor in global memory, warm | as a plain TMA | | |
  | Per-group descriptor, cold first use | +580 | | 135 |
- **TIRx.**
  ```python
  T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
        ".L2::cache_hint.override::global_address.override::global_dim_stride"](
      smem_dst, T.address_of(tmap), T.reinterpret(new_base_ptr, ty="uint64"),
      T.cast(dim0 - 1, "uint8"), T.cast(dim1 - 1, "uint8"), T.uint32(stride_bytes // 16), T.uint16(0),
      T.int32(0), T.int32(0), mbar, policy)
  ```
  Rules:
  - With a dimension/stride override, the tile mode is required, the start
    coordinates must be zero, and the address override is mandatory.
  - The override address must be 16-byte aligned and have
    `[addr, addr + 128KB)` accessible; NumSim reports
    `TMA override address requires 128 KiB of accessible memory`.
  - A TMA store or reduction with a dimension override is clipped at the
    overridden bounds.
- **Example.** [g4_ragged_gather.py](kernels/g4_ragged_gather.py): an MoE
  ragged gather with one descriptor; `g4_ragged_gather_packed_store_dim_override`
  relies on the store clipping.

### 32-bit multicast mask (`multicast::cluster::32b`)
*On `cp.async.bulk{.tensor}`, `mbarrier.{arrive,arrive_drop,expect_tx,complete_tx}`
and `tcgen05.commit`; sm_107f, PTX 9.4.*

- **Problem.** The SM100 multicast mask is 16 bits, so one TMA load or arrive
  reaches at most 16 CTAs.
- **Mechanism.** A 32-bit CTA mask, on the copy and on the mbarrier and commit
  forms that signal completion.
- **Measured.** Cluster of 8:

  | Rubin | SM100 sequence | Rubin | SM100 |
  |---|---|---|---|
  | TMA `.multicast::cluster::32b` | 16-bit mask multicast | issue 51; arrives ~10 cyc after a local load | identical |
  | `mbarrier.arrive.release.cluster...multicast::cluster::32b` | fence + 8 `mapa` remote arrives | issue 253, round trip 776 | 292 / 817 |
  | `.relaxed` multicast arrive | 8 relaxed `mapa` arrives | issue 12, round trip 535 | 48 / 573 |

  8 separate `.release` remote arrives cost 2514. Device cluster limit on
  this part: 8 portable, 28 with non-portable sizes allowed.
- **TIRx.**
  ```python
  T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
        ".multicast::cluster::32b.L2::cache_hint"](
      b_smem, T.address_of(b_map), c0, c1, full.ptr_to([s]), T.uint32(cta_mask), policy[0])
  T.ptx["mbarrier.arrive.release.cluster.shared::cluster.multicast::cluster::32b.b64"](
      empty.ptr_to([s]), T.uint32(1), T.uint32(cta_mask))
  ```
  Launch with `portable_cluster_size_mode="allow_non_portable"` for clusters
  above 8. CUDA also needs the function attribute
  `CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED`, which TIRx 0.1.0
  does not set, so such launches fail with
  `CUDA_ERROR_INVALID_CLUSTER_SIZE`. Fixed on tvm-tirx `main`
  (apache/tvm-tirx#258).
- **Example.** [g4_multicast32.py](kernels/g4_multicast32.py).

### im2col stores (`im2col_no_offs::w`)
*On `cp.async.bulk.tensor` (store) and `cp.reduce.async.bulk.tensor`,
sm_107f, PTX 9.4 (§5.5.5).*

- **Problem.** `im2col::w` exists only for loads; writing an im2col-shaped
  tile back to an NHWC tensor needs per-row tiled stores or computed
  addresses.
- **Mechanism.** The TMA store or reduction generates the im2col addresses.
  There are no negative offsets; an out-of-bounds coordinate is a runtime
  error.
- **Measured.** Not measured.
- **TIRx.** No checked spelling yet.
- **Example.** None.

### TensorMap allocation class (`alloc_class`)
*`tensormap.replace...alloc_class` and `tensormap.query.alloc_class_large`,
PTX 9.5, sm_90a+ (not SM107-only).*

- **Problem.** A tensormap records whether its tensor is a "large" allocation
  (at least 128KB accessible from the global address). Rewriting the base
  address on the device resets the class to small.
- **Mechanism.** `tensormap.replace` can set the class (`.alloc_small`,
  `.alloc_large`, `.alloc_same`), and `tensormap.query.alloc_class_large`
  reads it. `cuTensorMapEncode*` picks large exactly when the encoded span
  (outermost stride × outermost dimension, or dimension × element size at
  rank 1) is at least 128KB.
- **Measured.** `tensormap.replace .alloc_*` 1–35 cyc; `tensormap.query` 78
  cyc. A TMA through a large-class descriptor took 770 cyc against 609
  through a small one; not explained, re-check before relying on it.
- **TIRx.**
  ```python
  T.ptx["tensormap_replace.tile.global_address.alloc_large.shared::cta.b1024.b64"](   # or alloc_small / alloc_same
      image.ptr_to([0]), T.reinterpret(new_base_ptr, ty="uint64"))
  T.ptx["tensormap_query.alloc_class_large.global.b1024"](is_large[0], desc.ptr_to([0]))
  ```
  Rules, enforced by NumSim as measured on SM107:
  - An out-of-bounds TMA through a large-class descriptor needs 128KB
    accessible from the global address (PTX makes it undefined otherwise).
    NumSim reports
    `out-of-bounds TMA access through a large allocation-class TensorMap requires 128 KiB ...`.
  - `tensormap.query` accesses the descriptor address of every lane that
    reaches it, also lanes whose predicate is false, and an invalid address
    faults. Guard it with a branch, not a predicate.
- **Example.** [g4_tensormap_alloc_class.py](kernels/g4_tensormap_alloc_class.py).

### L2 priority controls (`eviction_priority` on bulk prefetch, `applypriority`)
*`cp.async.bulk.prefetch{.tensor}.L2.level::eviction_priority`,
`applypriority.async.bulk{.tensor}`; sm_107f, PTX 9.4.*

- **Problem.** On SM100, setting the L2 eviction priority of a range means
  touching it with cache-policy loads.
- **Mechanism.** A bulk prefetch pulls a range into L2 with a chosen eviction
  priority. `applypriority` changes the priority of a resident range without
  moving data.
- **Measured.** `.L2::cache_hint` evict_first/last adds 0 cyc to a load;
  `applypriority` costs 4 cyc per line; `createpolicy` 19 cyc.
- **TIRx.**
  ```python
  T.ptx["createpolicy.fractional.L2::evict_last.b64"](pol[0])
  T.ptx["ld.global.L2::cache_hint.f32"](v, ptr, pol[0])
  T.ptx["applypriority.async.bulk.global.bulk_group.L2::evict_normal"](ptr, T.uint32(nbytes))
  T.ptx.cp.async_.bulk.commit_group()
  ```
  `applypriority.async.bulk` needs a 128-byte aligned address.
- **Example.** [g4_ragged_gather.py](kernels/g4_ragged_gather.py).

### Safe L1 prefetch (`prefetch.valid_addr`, `.L1::32B`)
*PTX 9.4.*

- **Problem.** SM100 `prefetch.global.L1` gives no guarantee about the
  address.
- **Mechanism.** `.valid_addr` promises a valid address, `.L1::32B` at least
  32 valid bytes. An invalid address is undefined behavior.
- **Measured.** `prefetch.global.L1::32B.valid_addr` compiles to a 1-byte
  load (`LDG.E.U8`), issues in 5 cyc and fills L1: a load ≥ 400 cyc later (L2
  source) or ≥ 1200 cyc later (HBM source) hits L1. SM100
  `prefetch.global.L1` (`CCTL.E.PF1`) never produced an L1 hit, only an L2
  fill.
- **TIRx.**
  ```python
  T.ptx["prefetch.L1::32B.valid_addr"](ptr, pred=lane == 0)
  ```
- **Example.** [g4_ragged_gather.py](kernels/g4_ragged_gather.py).

### Read-only proxy loads (`ld.proxy::readonly`)
*PTX 9.4.*

- **Problem.** An ordinary load stays coherent with writes through other
  proxies and aliases.
- **Mechanism.** The qualifier declares the location read-only for the
  kernel's lifetime. A write to it during the kernel is undefined.
- **Measured.** Dependent-load latency:

  | Load | L1 | L2 | HBM | SASS |
  |---|---|---|---|---|
  | `ld.global.proxy::readonly`, warp-uniform address | 18 | 276 | 916 | `LDCU` |
  | `ld.global.proxy::readonly`, per-thread address | same as `ld.global` | | | `LDG` |
  | `ld.global` / `ld.global.nc` | 37–39 | 291 | 943 | `LDG` |
- **TIRx.** Measured through inline asm
  (`ld.global.u64.proxy::readonly`); no checked `T.ptx` spelling yet.
- **Example.** None.

---

## G5 Synchronization

### TMA validity report ("hardware Lamport")
*`.report_mechanism` (`mbarrier::report::validity::per_16bytes::*`,
`per_element::ff`) on `cp.async.bulk{.tensor}`, `mbarrier.init.layout::v1`,
`mbarrier.*wait.phase_type::{primary,conditional}`; sm_107f, PTX 9.4.*

- **Problem.** A producer-consumer hand-off through global memory uses a flag
  (producer writes data, fences, writes the flag; consumer polls the flag,
  then loads), or a software Lamport scheme (buffer pre-filled with a
  sentinel, consumer polls the data and checks it in registers).
- **Mechanism.** The TMA copy reports whether any 16-byte chunk (or element)
  still holds the sentinel; the mbarrier wait returns that report, and the
  consumer re-issues the copy until it is clean.
- **Measured.**

  | Step | Rubin | SM100 software Lamport |
  |---|---|---|
  | Bulk copy with report vs without | +0 | |
  | One poll | ~280 | ~555 (≤ 1KB, full warp `ld.relaxed.v4` + compare); 1023 at 4KB |
  | Reading the report | 46.5; 0 when folded into `try_wait` | |
- **TIRx.**
  ```python
  T.ptx["mbarrier.init.layout::v1.shared.b64"](bar.ptr_to([0]), 1)
  T.ptx.mbarrier.arrive.expect_tx.shared.b64(bar.ptr_to([0]), nbytes)
  T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
        ".mbarrier::report::validity::per_16bytes::80000000"](smem, gbuf, T.uint32(nbytes), bar.ptr_to([0]))
  T.cuda.mbarrier_wait(bar.ptr_to([0]), phase)
  T.ptx["mbarrier.test_wait.parity.phase_type::primary.shared.b64"](ready[0], report[0], bar.ptr_to([0]), phase)
  # report[0] == 0: no chunk held the sentinel; otherwise re-issue the copy
  ```
  Producer rules:
  - Never write the sentinel. With sentinel −0, canonicalize with
    `cvt ... .pzo` or `T.ptx["add.rn.f32"](v, x, T.float32(0))`. TVMScript
    0.1.0 folds `v + 0.0` away and keeps −0 (fixed on tvm-tirx `main`,
    apache/tvm-tirx#255).
  - Write each location once, each 16-byte chunk with one 16-byte store
    (`T.ptx["st.global.b128"]`).
  - Re-arm the buffer with sentinels between uses.

  Racecheck reports this pattern as an error: it orders by data values, which
  the checkers do not model.
- **Example.** [g5_lamport.py](kernels/g5_lamport.py).

### Read-only release to the async proxy
*`fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster`,
PTX 9.4.*

- **Problem.** Generic reads of a TMA-filled shared-memory stage must be
  ordered before the next TMA write into it, because they are different
  proxies. `fence.proxy.async` orders all prior generic accesses.
- **Mechanism.** A release fence covering only prior reads of
  `shared::cluster`. It is non-cumulative; a consumer that also wrote the
  stage needs the full fence.
- **Measured.**

  | Fence | Cost |
  |---|---|
  | `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` | ~0, no SASS; 56 with bulk stores in flight |
  | `fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster` | 7, same SASS as the CTA fence |
  | `fence.proxy.async.shared::cta` (SM100) | 7; 0 with bulk stores in flight |
  | `fence.proxy.async` (SM100, full) | 124 |
- **TIRx.** `T.ptx[...]` in 0.1.0 does not accept these fences. Emit them as
  inline asm:
  ```python
  src = '__device__ __forceinline__ void rd_release() { asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;" ::: "memory"); }'
  T.evaluate(T.cuda.func_call("rd_release", src))
  ```
  Racecheck requires a proxy fence at this point and reports its absence as
  `no generic->async proxy bridge from shared::cta to shared::cluster`.
  CUTLASS pipelines often omit it; the PTX proxy rules require it.
- **Example.** None.

### One-sided alias fences
*`fence.proxy.alias.{acquire,release}.sys` (PTX 9.4), and
`fence.alias.sync_restrict::read.release.sys` (PTX 9.5, sm_90+, not
SM107-only).*

- **Problem.** Accesses to one physical location through two virtual
  addresses (e.g. unicast and multicast mappings) are ordered by an alias
  fence. The SM100 form, `fence.proxy.alias`, is bidirectional.
- **Mechanism.** A release-only fence for the producer, an acquire-only fence
  for the consumer, and a release that covers only prior reads.
- **Measured.**

  | Fence | Rubin | SM100 `fence.proxy.alias` |
  |---|---|---|
  | `fence.proxy.alias.acquire.sys` | 4 | 1782 |
  | `fence.proxy.alias.release.sys` | 1723 (full system memory barrier) | 1782 |
  | `fence.alias.sync_restrict::read.release.sys` | ~1, no SASS | 1782 |
- **TIRx.**
  ```python
  T.ptx["fence.alias.sync_restrict::read.release.sys"]()
  ```
  `T.ptx[...]` in 0.1.0 does not accept
  `fence.proxy.alias.{acquire,release}.sys`; emit them as inline asm through
  `T.cuda.func_call`, as in the previous entry. Racecheck treats the
  read-only release as a full release and returns `incomplete`.
- **Example.** [g5_restricted_wait.py](kernels/g5_restricted_wait.py)
  (split-K cases).

### Restricted bulk wait (`wait_group.sync_restrict::proxy::async`)
*PTX 9.5, sm_100+ (not SM107-only).*

- **Problem.** The plain bulk wait orders a completed bulk store before all
  later accesses, generic and async.
- **Mechanism.** The wait orders only against later async-proxy accesses. If
  the next access to the buffer is generic, it is insufficient.
- **Measured.** Same SASS as `cp.async.bulk.wait_group.read`
  (`DEPBAR.LE SB0`) and the same time, for 128B–16KB stores, also before a
  following smem write or TMA. The plain `wait_group` is at most 1 cyc
  slower.
- **TIRx.**
  ```python
  T.ptx["cp.async.bulk.wait_group.sync_restrict::proxy::async"](1)
  ```
  Racecheck reports a generic access after this wait without a
  `fence.proxy.async` as a race.
- **Example.** [g5_restricted_wait.py](kernels/g5_restricted_wait.py)
  (epilogue cases).

---

## G6 Placement

### Locality domains
*`%locality_domain_id`, `%locality_domain_supplemental_sm` (PTX 9.5,
sm_100+). Host side: green contexts localized with
`cudaDevSmResourceGroupLocalityDomainId`, and memory allocated in a locality
domain (CUDA Programming Guide §4.8; apache/tvm-tirx#242).*

- **Problem.** By default CTAs and allocations are placed without regard to
  which part of the GPU the SM and the memory belong to.
- **Mechanism.** A locality domain is a portion of the GPU with its own SMs
  and device memory. Memory can be allocated in a domain, a green context
  can restrict a kernel to a domain's SMs, and a CTA can read its domain ID.
  Read-only data can be placed per domain as a replica (one copy per domain)
  or partitioned (each domain holds a part, e.g. half of the experts, and
  CTAs work on their own domain's part first).
- **Measured.**
  - Topology of this part: 2 domains of 94 SMs, plus 12 supplemental SMs
    split 6/6; domains alternate by SM pair. A supplemental SM may report a
    different domain ID from one launch to the next.
  - Dependent HBM load: 766 cyc from memory in the CTA's own domain, 947 from
    a default `cudaMalloc`, 1179 from the other domain. An L2 hit: 298 in all
    three cases.
  - Reading `%locality_domain_id`: ~62 cyc (`S2R SR_VIRTID`).
  - Streaming read of data split into two halves, cold L2, 400 CTAs that
    claim chunks through an atomic counter, own domain's half first, then
    the other half (best chunk size per placement):

    | Bytes read | Default `cudaMalloc` halves | Halves partitioned per domain | Partitioned, other domain's half first |
    |---|---|---|---|
    | 128 MiB | 28.4 µs | 25.0 µs | 34.2 µs |
    | 512 MiB | 69.2 µs | 74.0 µs | ~98 µs |
    | 1408 MiB | 159.0 µs | 163.2 µs | ~246 µs |

    Default placement depends on the chunk size (512 MiB: 69–80 µs for
    256 KiB–1 MiB chunks, 1408 MiB: 159–183 µs); partitioned placement
    varies by at most 5% over the same chunk sizes.
- **TIRx.**
  ```python
  domain = T.cuda.mov_sreg(32, "locality_domain_id")
  supplemental = T.cuda.mov_sreg(32, "locality_domain_supplemental_sm")
  ```
  The domain count and SMs per domain depend on the system; query them on
  the host (`CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT`,
  `CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT`). NumSim models
  two domains (`domain = cluster % 2`) and alternates the supplemental flag.

  Allocating memory in a domain from Python (cuda-python 13.5):
  ```python
  from cuda.bindings import driver as drv
  prop = drv.CUmemAllocationProp()
  prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
  prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
  prop.location.localized.deviceId = dev
  prop.location.localized.localityDomainId = domain
  _, gran = drv.cuMemGetAllocationGranularity(
      prop, drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
  size = (nbytes + gran - 1) // gran * gran
  _, handle = drv.cuMemCreate(size, prop, 0)
  _, ptr = drv.cuMemAddressReserve(size, 0, 0, 0)
  drv.cuMemMap(ptr, size, 0, handle, 0)
  access = drv.CUmemAccessDesc()
  access.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
  access.location.id = dev
  access.flags = drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
  drv.cuMemSetAccess(ptr, size, [access], 1)
  # CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL on ptr reports the domain.
  ```
  The pointer can be wrapped as a torch tensor through
  `__cuda_array_interface__` and passed to a TIRx kernel like any buffer.
- **Example.** [g6_locality.py](kernels/g6_locality.py): each CTA reads its
  own domain's replica.

### Per-CTA global memory
*`.minperctamemory` directive, `%perctamemoryoffset`, `%perctamemorysize`;
PTX 9.4, sm_80+ (not SM107-only).*

- **Problem.** Per-CTA global scratch is allocated on the host and indexed by
  CTA ID.
- **Mechanism.** The driver gives each CTA a slice; the kernel reads its
  offset and size from special registers.
- **Measured.** Not measured.
- **TIRx.** Not expressible: TIRx cannot emit `.minperctamemory`, and without
  it ptxas rejects the registers. NumSim does not model them.
- **Example.** None.
