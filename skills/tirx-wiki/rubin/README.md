# Rubin (SM107) features in TIRx

Rubin (VR200, compute capability 10.7, `sm_107a` / `sm_107f`) adds hardware
features beyond Blackwell (SM100). The PTX ISA lists the new instructions but
not what they are for. This section maps each feature, grouped by what it
optimizes, to:

- the bottleneck it relieves;
- when it pays off and when it does not;
- how to write it in TIRx;
- a runnable representative kernel in [kernels/](kernels/), checked by
  Synccheck, Racecheck and NumSim, and on a VR200 GPU.

The benefit claims follow from each mechanism. They have not been measured
yet, so mark them `[VERIFY]` until a VR200 microbenchmark backs them. The
per-group check results and open issues are in [findings/](findings/), and
the current status is in [STATUS.md](STATUS.md).

| Group | Optimizes | Features |
|---|---|---|
| [G1](#g1-larger-on-chip-working-set) | On-chip capacity | Oversized shared memory (up to 327KB), larger TMEM |
| [G2](#g2-tensor-core-effective-throughput) | Tensor core operand bandwidth and format | UE5M3 block scale, `collector::b`, `kind::ti16`, LUT-B, sparse/`spcompress`, `tcgen05.shift` |
| [G3](#g3-non-mma-compute-throughput) | Softmax, epilogue and quantization ALU work | Packed `f32x2`/int ops, new `cvt` forms, `sin/cos .2pi` |
| [G4](#g4-data-movement-efficiency) | Data-movement issue cost and L2 behavior | TMA instruction-level override, `multicast::cluster::32b`, `alloc_class`, L2 priority and prefetch |
| [G5](#g5-synchronization-latency-and-kernel-hand-off) | Synchronization latency | TMA validity report ("hardware Lamport"), PTX 9.5 fences/waits, PDL |
| [G6](#g6-topology-aware-placement) | Multi-die locality | Locality domains, per-CTA memory |

## Run the kernels

From a TIRx-harness checkout with `tirx-harness` installed:

```bash
PYTHONPATH=$PWD/tools python skills/tirx-wiki/rubin/run_checks.py            # all cases, no GPU
PYTHONPATH=$PWD/tools python skills/tirx-wiki/rubin/run_checks.py G2 --gpu   # one group, plus SM107 GPU
```

Each case is a `RubinCase` ([kernels/case.py](kernels/case.py)) with an
independent NumPy reference. Without `--gpu`, the runner reports the
Synccheck and Racecheck verdicts and compares NumSim against the reference.
With `--gpu`, it also runs the kernel on the device and compares the GPU
output with both the reference and NumSim. The GPU path imports
`tools/tests/numsim/microtests/harness.py`.

## G1 Larger on-chip working set

**Features.** Shared memory per block grows from 227KB to 327KB when the
kernel uses dynamic smem and opts in through the oversized mode. TMEM grows
from 512 to 576 columns; using all 576 requires `tcgen05.alloc.exclusive`.

**Bottleneck relieved.** Pipelines limited by on-chip capacity:
- not enough TMA stages in flight to hide HBM latency;
- tiles too small to reuse operands along K;
- accumulator width capped by 512 TMEM columns, e.g. N=576 on one CTA, or an
  accumulator plus a TMEM-resident scale or second accumulator.

**When it helps.** The kernel is latency- or occupancy-bound with 1 CTA/SM,
and the stage count or tile width is set by smem/TMEM capacity. Typical
cases: deep GEMV/GEMM rings, attention with large head dimension, or a
second accumulator for ping-pong epilogues.

**When it does not.** Kernels that run 2+ CTAs/SM (the oversized block takes
the whole SM), kernels that are already bandwidth-saturated with the current
stage count, and static smem (ptxas caps it at 227KB).

**TIRx.**
```python
T.device_entry(launch=T.cuda.LaunchConfig(grid=..., block=...,
    dynamic_smem_bytes=321 * 1024, shared_memory_mode="allow_oversized"))  # or "prefer_oversized"
buf = T.alloc_tensor(ty_args=[T.Tensor((n,), "float32", scope="shared.dyn")])
# TMEM: T.ptx.tcgen05.alloc ... .exclusive with 576 columns (see kernels/g1_tmem576.py)
```
- The runtime must be built against CUDA >= 13.4 headers; the PyPI 0.1.0
  wheel is built with 13.1 and silently drops the mode.
- Without a mode, TIRx accepts more than 227KB only with a cluster launch
  (`cluster=1` works).
- An MMA operand at or above 256KB in smem needs the SM107 15-bit descriptor
  start field. `T.cuda.tcgen05.encode_matrix_descriptor` writes only 14 bits.

**Kernels.** [g1_oversized_smem.py](kernels/g1_oversized_smem.py) is a
10-stage x 32KB TMA ring GEMV. [g1_tmem576.py](kernels/g1_tmem576.py) is a
128x576 wide-N GEMM with a 296KB smem arena.

## G2 Tensor core effective throughput

**Features.** Several new tensor core options:
- UE5M3 block-scale factors (`kind::mxf4nvf4.block_scale.block16`, set in idesc);
- `collector::b::{fill,use,lastuse}`;
- `kind::ti16` (int16 sparse);
- `decompress::lut::b` (codebook weights);
- `tcgen05.ld.spcompress`;
- `.ashift` / `tcgen05.shift`.

**Bottleneck relieved.** When the MMA is limited by operand delivery rather
than math:
- `collector::b` keeps B in the collector across consecutive MMAs, so the
  smem read port serves A only;
- LUT-B and sparse forms move fewer weight bytes per useful MAC;
- UE5M3 gives NVFP4 scales finer resolution than UE8M0 at the same storage,
  so it is an accuracy lever rather than a speed lever;
- `spcompress` produces 2:4-compressed outputs directly in the epilogue,
  feeding the next sparse layer without an extra pass;
- `.ashift` / `shift` advance accumulator or operand rows in TMEM. This gives
  convolution and sliding-window kernels their row offset without reloading
  operands.

**When it helps.**
- `collector::b`: several M sub-tiles or MMAs reuse one B.
- LUT-B / sparse / ti16: weights are low-bit or 2:4-sparse, and the kernel
  is weight-bandwidth bound, as in decode GEMMs.
- shift: implicit-GEMM convolution, or a banded/sliding-window computation.

**When it does not.** When the kernel is compute-bound with dense bf16/fp8,
when B is not reused, or when the accuracy budget rules out codebook or
sparse weights.

**TIRx.** These are `T.ptx.tcgen05.mma(...)` qualifier chains, plus idesc
bits for the scale format. See the kernels for exact spellings. `.ashift`
currently also requires a `collector::b` qualifier; `.collector::b::discard`
works as a workaround.

**Kernels.**
- [g2_blockscaled_ue5m3.py](kernels/g2_blockscaled_ue5m3.py): an NVFP4 GEMM
  with UE5M3 scales and collector::b, run with and without the collector.
- [g2_conv_ashift.py](kernels/g2_conv_ashift.py): a 1-D convolution with
  ashift and shift.
- [g2_lut_b_spcompress.py](kernels/g2_lut_b_spcompress.py): a codebook GEMM
  with a spcompress epilogue.
- [g2_sparse_ti16.py](kernels/g2_sparse_ti16.py): a sparse ti16 GEMM.

## G3 Non-MMA compute throughput

**Features.** New arithmetic and conversion instructions:
- packed `fma/add/mul .f32x2`, including mixed-precision forms
  (`fma.rn.f32x2.bf16x2.f32x2.f32x2`, `add.rz.bf16x2.f32x2.f32x2`, ...);
- sm_107f packed int8/int16 `add/sub/min/max(.relu)/neg`;
- `cvt` with `scaled::n1::ue8m0` (MX quantization in one instruction), and
  with `ue5m3x2`, `.rz`/`.rp` to FP8/FP4, and `.pzo`;
- `sin/cos.approx.2pi`.

**Bottleneck relieved.** Once the tensor core gets faster, the per-element
FP32 work becomes the critical path: softmax, the scale/shift epilogue,
quantize/dequantize, and RoPE. Specifically:
- packed f32x2 halves the instruction count of that work;
- the scaled `cvt` folds the scale multiply and the conversion into one
  instruction;
- `.2pi` removes the multiply by 2π, together with its rounding error, when
  angles are kept in turns;
- packed int8 ops vectorize int8 residual and clamp epilogues.

**When it helps.** When the issue slot or FP32 pipe is the limiter, as in
the attention softmax, fused quantization epilogues, and elementwise
kernels. It does not help memory-bound elementwise kernels.

**TIRx.** `T.ptx.fma/add/mul` with packed types, and the
`T.ptx.cvt` qualifier chains. Note that TIRx compiles with
`--use_fast_math` by default, so a plain f32 `/` is not IEEE `div.rn` on
the GPU.

**Kernels.**
- [g3_softmax_quant.py](kernels/g3_softmax_quant.py): an MXFP8 softmax
  epilogue and an NVFP4 quantizer with UE5M3 scales.
- [g3_rope.py](kernels/g3_rope.py): RoPE in turns.
- [g3_int8_epilogue.py](kernels/g3_int8_epilogue.py): an int8
  residual + ReLU6 epilogue.

## G4 Data-movement efficiency

**Features.**
- TMA instruction-level descriptor override (`.override::global_address`,
  `.override::global_dim_stride` on load, store and prefetch);
- `multicast::cluster::32b`, a 32-bit CTA mask that allows clusters of up to
  32 CTAs;
- the TensorMap `alloc_class` (`.alloc_large`), `tensormap.query`;
- L2 cache policies, `applypriority`, `prefetch .valid_addr`.

**Bottleneck relieved.**
- *Override.* Grouped GEMM and MoE no longer have to rewrite, fence and
  re-fetch a tensormap for every group/expert. One descriptor serves all
  groups.
- *Wide multicast.* One L2 read feeds up to 32 CTAs, which cuts L2→SM
  traffic for shared operands.
- *Cache policies.* They keep reused weights resident in L2 while streamed
  activations are evicted first.

**When it helps.**
- *Override:* many small ragged groups (MoE decode).
- *Multicast:* large clusters sharing a B/KV tile.
- *Cache hints:* L2-capacity-bound working sets.

**When it does not.** A single dense GEMM with a static tensormap, or a
kernel with no cross-CTA operand sharing.

**TIRx.** The override and multicast forms are `T.ptx.cp.async.bulk.tensor`
qualifiers; see the kernels. Caveats:
- On VR200, a TMA *store* with `.override::global_dim_stride` clips to the
  overridden bounds; NumSim does not.
- Clusters of 16 and 32 currently fail to launch through TIRx on VR200, even
  with `portable_cluster_size_mode="allow_non_portable"`.

**Kernels.**
- [g4_ragged_gather.py](kernels/g4_ragged_gather.py): an MoE ragged gather
  with overrides and cache hints.
- [g4_multicast32.py](kernels/g4_multicast32.py): a cluster GEMM broadcast
  over clusters of 8, 16 and 32.
- [g4_tensormap_alloc_class.py](kernels/g4_tensormap_alloc_class.py): a
  device-side descriptor rewrite with `alloc_class`.

## G5 Synchronization latency and kernel hand-off

**Features.**
- TMA data-validity report ("hardware Lamport": `mbarrier::report::validity`,
  `mbarrier.init.layout::v1`, `phase_type::primary`);
- PTX 9.5 restricted bulk wait
  (`cp.async.bulk.wait_group.sync_restrict::proxy::async`);
- the alias read-release fence (`fence.alias.sync_restrict::read.release`);
- PDL (`griddepcontrol`).

**Bottleneck relieved.** Fixed hand-off cost between producer and consumer
across CTAs or kernels:
- *Lamport.* The consumer polls data validity in the TMA itself, so the
  producer needs no flag write plus fence. That saves a round trip on every
  hand-off in a chain of short kernels (decode, MoE stages, all-reduce
  epilogues).
- *Restricted wait and alias fence.* They order only the proxy or alias that
  actually conflicts, so a staging buffer or workspace can be reused earlier
  than with a full wait or a `.sys` fence.

**When it helps.** Latency-bound pipelines of short kernels or persistent
megakernels with frequent fine-grained hand-offs, usually combined with PDL
so that producer and consumer overlap. Kernels whose hand-off cost is
already amortized gain nothing.

**TIRx.** Validity-report loads, `layout::v1` and `phase_type` are
qualifiers on `cp.async.bulk` and the `mbarrier` ops. Producer rules apply:
- each 16B chunk is written with one `st.global.b128`;
- the producer never writes the sentinel. Write `add.rn.f32` explicitly
  rather than `v + 0.0`, because TVMScript folds that addition away.

TIRx marks buffer parameters `__restrict__`, so a cross-CTA workspace read
through a plain tensor load can be hoisted out of a polling loop.

**Kernels.**
- [g5_lamport.py](kernels/g5_lamport.py): a hardware-Lamport hand-off.
- [g5_restricted_wait.py](kernels/g5_restricted_wait.py): a double-buffered
  epilogue using the restricted wait, and a split-K hand-off using the alias
  fence.

## G6 Topology-aware placement

**Features.**
- `%locality_domain_id` / `%locality_domain_supplemental_sm` in the kernel;
- on the host, green contexts per locality domain and
  `cudaMemLocationTypeDeviceLocalityDomain` allocations (tvm-tirx #242);
- per-CTA memory (`.minperctamemory`, `%perctamemoryoffset/size`).

**Bottleneck relieved.** On a multi-die GPU, a CTA reading HBM or L2 on the
other die pays cross-die bandwidth and latency. Replicating read-only data
per domain, and having each CTA read its own domain's replica, keeps that
traffic local. Persistent schedulers can also assign work by domain.

**When it helps.** Bandwidth-bound kernels with read-only operands that can
be replicated, such as decode weights and KV pages, and persistent kernels
with domain-aware queues. Compute-bound kernels gain nothing.

**TIRx.** Use `T.cuda.mov_sreg(32, "locality_domain_id")`. Per-CTA memory
is not expressible: there is no way to emit `.minperctamemory`, and without
it ptxas rejects `%perctamemoryoffset`.

**Kernels.** [g6_locality.py](kernels/g6_locality.py) shows per-domain
replica reads. [g6_percta_memory.py](kernels/g6_percta_memory.py) documents
the per-CTA memory gap.

