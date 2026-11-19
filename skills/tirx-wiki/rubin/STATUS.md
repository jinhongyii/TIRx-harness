# Rubin kernels: check status (2026-11-19)

Environment:
- **Local:** x86, `apache-tvm-tirx` 0.1.0, TIRx-harness origin/main `7ec7e40`.
- **GPU:** VR200 (sm_107a), CUDA 13.5 container, TIRx CUDA
  runtime rebuilt with 13.5.

Per-case detail and reproduction commands are in [findings/](findings/).

Verdict notation:
- `clean` means Synccheck, Racecheck and NumSim are all clean.
- "=ref" means bit-exact against the NumPy reference unless a tolerance is
  stated.
- A negative control counts as **flagged** when at least one checker
  reports `error`.

## Correct kernels

| Case | Checkers | NumSim vs ref | GPU vs ref | GPU vs NumSim |
|---|---|---|---|---|
| g1_smem_ring_321k_allow/prefer_oversized | **incomplete** (S1) | rejected | =ref | n/a |
| g1_smem_ring_321k_auto_mode_cluster1 | clean | =ref | =ref | =ref |
| g1_tmem576_wide_n_gemm | clean | =ref | =ref | =ref |
| g1_tmem576_wide_n_gemm_a_above_256k | **error** (S4) | rejected | =ref | n/a |
| g2_nvfp4_ue5m3_collector_b_gemm / _no_collector | clean | =ref | =ref | =ref |
| g2_conv1d_ashift_4tap / _dilated_shift | clean | =ref | =ref | =ref |
| g2_lut_b_codebook_gemm_spcompress | clean | =ref | =ref | =ref |
| g2_sparse_ti16_gemm | clean | =ref | =ref | =ref |
| g3_softmax_mxfp8 | clean | within tol | within tol | `q`, `q_scale` exact; `p` ~1 ulp (S7, S8) |
| g3_quant_fp4_ue5m3 | clean | =ref | =ref | =ref |
| g3_rope_trig_2pi | clean | within tol | within tol | ~1 ulp (S7) |
| g3_int8_residual_relu6 | clean | =ref | =ref | =ref |
| g4_ragged_gather_tma_override | clean | =ref | =ref | =ref |
| g4_multicast32_gemm_cluster8 | clean | =ref | =ref | =ref |
| g4_multicast32_gemm_cluster16/32 | clean | =ref | **launch fails** (S11) | n/a |
| g4_tensormap_rewrite_alloc_large | clean | =ref | =ref | =ref |
| g5_epilogue_restricted_wait / _plain_wait_read | clean | =ref | =ref | =ref |
| g5_splitk_alias_read_release | racecheck **incomplete** (documented for this fence) | =ref | =ref | =ref |
| g5_splitk_alias_restrict_hoist | clean | =ref | **wrong** (S10) | differs |
| g5_lamport_validity_report | racecheck error (known Lamport limitation) | =ref | =ref | =ref |
| g6_locality_replica_read | clean | =ref | =ref | =ref |
| g6_percta_memory_scratch | not expressible (S13) | n/a | ptxas rejects | n/a |

## Negative controls

| Case | Flagged by | GPU |
|---|---|---|
| g1_smem_ring_321k_no_empty_wait | synccheck + racecheck; NumSim deadlocks | fault |
| g1_tmem576_..._nonexclusive_alloc | checkers: invalid columns | illegal instruction |
| g1_tmem576_..._stock_encoder | racecheck | wrong output |
| g1_smem_ring_328k_over_limit(_cluster1) | **not flagged** (S2) | launch rejected |
| g1_smem_ring_321k_no_mode | not flagged (TIRx refuses to compile, S3) | n/a |
| g2_nvfp4_ue5m3_neg_missing_empty_wait | synccheck + racecheck (as mbarrier arrival overflow) | launch failure |
| g2_conv1d_neg_missing_acc_wait | racecheck (TMEM data race) | racy mismatch |
| g2_lut_b_neg_missing_st_wait | racecheck | race not visible |
| g3_softmax_mxfp8_nosync | racecheck | race not visible |
| g4_ragged_gather_neg_staging_reuse | racecheck | race not visible |
| g4_ragged_gather_neg_store_dim_override_packed | racecheck. On VR200 this is a false positive, because the hardware clips the store (S9) | =ref |
| g4_multicast32_neg_local_release | racecheck | race not visible |
| g5_epilogue_neg_no_wait / _neg_restricted_then_generic | racecheck | race not visible |
| g5_splitk_alias_neg_no_fence | racecheck (pair label looks off by one round) | race not visible |

## Issues (not fixed)

| # | Area | Issue | Where |
|---|---|---|---|
| S1 | harness, incomplete | The checkers and NumSim reject the launch field `shared_memory_mode` (`topology.rs` `SCALAR_LAUNCH_FIELDS`). | g1.md |
| S2 | harness, false negative | No limit check on per-block smem (227KB, or 327KB with the mode) or on the mode requirement. A 328KB launch passes every checker but the GPU rejects it. | g1.md |
| S3 | TIRx runtime | Without a mode, more than 227KB requires a cluster launch. CUDA has no such requirement. | g1.md |
| S4 | harness, false positive | NumSim decodes tcgen05 smem descriptors with the SM100 14-bit start field even on sm_107 (`tcgen_ops.rs:878`), so an operand at or above 256KB is read wrongly. | g1.md |
| S5 | TIRx | `T.cuda.tcgen05.encode_matrix_descriptor` writes only 14 start bits, so operands at or above 256KB get a silently wrong address. | g1.md |
| S6 | TIRx | `.ashift` is accepted only together with `collector::b`, although PTX makes the collector optional. | g2.md |
| S7 | NumSim, representative | `ex2.approx` and `sin/cos.approx(.2pi)` are within the PTX error bound but not bit-identical to the GPU. This is already documented as `deterministic_representative`. | g3.md |
| S8 | NumSim vs TIRx default | TIRx compiles with `--use_fast_math`, so a plain f32 `/` is approximate on the GPU, but NumSim models IEEE `div.rn` (42/256 differ by 1 ulp). This is not specific to Rubin. | g3.md |
| S9 | NumSim vs GPU | A TMA store with `.override::global_dim_stride` is clipped by the overridden bounds on VR200; NumSim writes the full box. Seen once, race-free; the reduce form is untested. | g4.md |
| S10 | TIRx codegen, harness blind spot | TIRx marks buffer params `__restrict__`, so the compiler hoists a cross-CTA polled workspace load out of the loop and the GPU result is wrong. Checkers and NumSim pass because they model memory, not the C++ aliasing contract. | g5.md |
| S11 | TIRx/runtime or device | Clusters of 16 and 32 fail with `CUDA_ERROR_INVALID_CLUSTER_SIZE`, even with `allow_non_portable`. Root cause not determined. | g4.md |
| S12 | harness, incomplete | NumSim rejects the launch field `portable_cluster_size_mode`. | g4.md |
| S13 | TIRx | `.minperctamemory` cannot be expressed, so `%perctamemoryoffset/size` cannot be used (ptxas rejects them). NumSim does not model these registers. | g6.md |
| S14 | TVMScript | `v + 0.0` is folded away, which is not IEEE-safe: -0.0 survives. This breaks the Lamport producer rule; write `add.rn.f32` explicitly. | g5.md |
| S15 | racecheck, possibly strict | It requires `fence.proxy.async` between generic reads of a TMA-filled stage and handing that stage back to TMA. CUTLASS omits this fence; the PTX text supports requiring it. | g1.md, g4.md |
| S16 | runner | A GPU fault poisons the CUDA context for every later case in the process. `run_checks.py --gpu` now runs each case in its own process. | — |

## Issues found by the microbenchmarks (not fixed)

| # | Area | Issue | Where |
|---|---|---|---|
| S17 | TIRx runtime | TIRx cannot set `CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED`. Clusters above 8 fail with `INVALID_CLUSTER_SIZE` through TIRx but launch through the driver once the attribute is set. The device maximum is 28 non-portable, so 32 is a device limit. This narrows S11. | bench/results_move.md |
| S18 | ptxas 13.5 | Internal compiler error C7907 on `cvt.scaled::n1::ue8m0` when the scale derives from `blockIdx`. With NVRTC the process can die silently. | bench/results_alu.md |
| S19 | TIR simplifier | `T.max(T.cast(<uint32 expr>, "int32"), 0)` is simplified to the bare cast, which is wrong when bit 31 is set. | bench/results_alu.md |
| S20 | TIRx codegen | A subnormal f32 constant (`T.float32(1e-40)`) emits source that NVRTC rejects as out of range. | bench/results_alu.md |
| S21 | TIRx | `T.ptx[...]` rejects `fence.proxy.async::generic.release.sync_restrict::shared::{cluster::read,cta}.cluster` and `fence.proxy.alias.{release,acquire}.sys`. The benchmarks emit them through `T.cuda.func_call` inline asm. | bench/results_sync.md |
| S22 | Note | `kind::i8` MMA is not available on sm_107; PTX lists i8 for sm_100a/110a only. `kind::ti16` is the SM107 integer MMA. | bench/results_mma.md |
| S23 | Note | Benchmarks 1, 3 and 4 in results_mma.md top out at 9.1–9.8 TB/s of total TMA ingest on the ES part, which may be a fabric limit rather than peak HBM bandwidth. | bench/results_mma.md |

Not covered by a kernel yet:
- `tcgen05.commit.sync_restrict::shared::read::mma::a`;
- `im2col_no_offs::w`;
- `ld.proxy::readonly`;
- `.noftz` reductions;
- the read-only `fence.proxy.async` release;
- the SM107 128-lane SFA layout (idesc bit 26);
- `cta_group::2` variants;
- PDL (the harness models it as ordering only) and multi-kernel concurrency.
