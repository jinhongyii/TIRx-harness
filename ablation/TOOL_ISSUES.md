# Tool issues found by the ablation runs

Problems in our tools (NumSim, Synccheck, Racecheck, the kcoral remote tools) and in
the GPU-side tools the agents fell back on, as surfaced by the ablation agents.
Each entry names the run, the time (UTC), and where the evidence lives. Paths under
`kda_flow_runs/<run>/worktree/` are relative to that run's worktree.

Status legend: **open**, **fixed** (with commit), **worked around**.

## 1. Divergent warp in front of `.aligned` tcgen05 ops hangs the GPU; Synccheck / Racecheck pass it (false negative) — open

- Run: `abl3-kda-full-r4`, 2026-11-18 22:55–23:40; verified independently 2026-11-19
  02:00–03:00 (scripts and logs in the session scratchpad `v11exp/`).
- Kernel: `kda_flow_runs/abl3-kda-full-r4/worktree/candidates/kda/forward/scratch/v11-aqmat/solution.py`.
  v11 makes MAT thread 0 issue AQ's MMA:
  `with txl.if_(mt == 0), txl.then_(): wait(B_FAC, ...); tcgen05.fence__after_thread_sync(); issue_aq()`
  (`mt = tid - 256`: only lane 0 of MAT warp 0, warp 8). Lanes 1–31 go straight to
  `wait(B_AQ, ...)`. After that wait the same warp runs, with no reconvergence,
  `tcgen05.ld.sync.aligned.32x32b.x32.b32` / `tcgen05.wait::ld.sync.aligned` (lines 675–676,
  and again in the `else` branch), inside further lane-divergent branches (`hsel = lane >= 16`),
  then `bar.sync NB_MAT, 128` (line 763).
- Local Synccheck and Racecheck: **clean** on v11. NumSim did not stall.
- Evidence (my verification):
  1. Placement test, warp_sync() inserted at different points; each cell run once on
     H=2/256, H=96/512, H=96/8192, with and without the watchdog build (6 configs), and
     4 more repeats on `2:256;8:256;32:512` without watchdog:

     | variant | hangs |
     |---|---|
     | v11 as written | 6/6 configs, 4/4 repeats |
     | warp_sync right after the single-lane AQ block (agent's fix) | 0/6, 0/4 |
     | warp_sync right after `wait(B_AQ)`, before the tcgen05.ld region | 0/6, 0/4 |
     | warp_sync only right before `bar.sync NB_MAT` (after the tcgen05.ld region) | 6/6 |

     So the warp must be converged **before the `tcgen05.ld.sync.aligned` region**;
     divergence during the B_FAC / B_AQ spin waits themselves is harmless, and
     reconverging after the region is too late.
  2. `compute-sanitizer --tool synccheck` on the watchdog build, H=2/256: 16 errors
     "Barrier error detected. Divergent thread(s) in warp", threads 272–287 of block 0
     (lanes 16–31 of MAT warp 0), PC 0xa7e0. In the captured NVRTC cubin that PC is in
     the `wait(B_W)` loop right after `BAR.SYNC 0x2, 0x80` (NB_MAT) at 0xa6c0. The fixed
     build: 0 errors. On the plain build at H=96/512, the sanitizer run did not hang and
     reported 0 errors (it changes scheduling), so the sanitizer catches this only
     intermittently.
  3. The hang is nondeterministic: one earlier plain run of v11 at H=2/256 completed.
- Not established: the exact hardware mechanism (why a non-converged
  `tcgen05.ld.sync.aligned` leads to a hang rather than wrong data), and why the agent's
  per-warp trace showed all 16 warps past the final `cta_sync`. PTX defines executing a
  `.aligned` instruction from a non-converged warp as undefined behavior, which is
  consistent with everything above.
- Checker gap: NumSim executes per thread and does not track warp convergence. Suggested
  check: keep an active mask per warp and flag any `.aligned` instruction
  (tcgen05.ld/st/alloc/dealloc/wait, wgmma, `bar.sync` / `barrier.sync.aligned`, ...)
  executed while the warp is not converged, i.e. after a lane-dependent branch with no
  reconvergence point (`__syncwarp`, a full-warp barrier) in between.

- Related (performance, not a checker bug): `abl3-kda-full-r4`, 2026-11-19 01:22–01:28.
  NCU source view showed each `tcgen05.mma` issued from inside `if tid == 0` wrapped in
  a waterfall loop by the compiler (~55–65 cycles per MMA, 16 MMAs ≈ 860 ns on the
  critical path). Issuing from a converged warp as the KB GEMM does (elect-style)
  made the UTCHMMAs issue back to back: 10–15% on every shape, 1.678x → 1.979x.
  A lint for "single-thread-guarded tcgen05/.aligned ops" would catch both problems.

## 2. NumSim has no classifier for `prim.exp2`, so checkers return INCOMPLETE — open

- Run: `abl3-kda-nokb-r1`, 2026-11-18. Report and reproducer:
  `kda_flow_runs/abl3-kda-nokb-r1/worktree/bugs/synccheck-prim-exp2-incomplete/`.
- Any kernel calling `txl.exp2(...)` gets verdict `incomplete` from both Synccheck
  and Racecheck: `op#48:Call(prim.exp2(float32)->float32): unregistered raw call (no
  NumSim classifier registration)`. The same kernel with `txl.exp` is `clean`.
- The agent's workaround was `txl.ptx.ex2.approx`. A pure math op should not block
  certification.

## 3. NumSim cannot build under the hmz Landlock fence (EXDEV on rename) — worked around

- Runs: batch 1 `abl-kda-full-r1`, `abl-kda-full-r2`, `abl-kda-nokb-r1`, `abl-kda-nokb-r2`
  (2026-11-17/18). Reports: `bugs/numsim-checkers-blocked/`, `bugs/numsim-exdev-rename/`,
  `bugs/numsim-exdev-sandbox/` in those worktrees.
- Host kernel 5.15 only has Landlock ABI 1, under which every cross-directory rename
  returns EXDEV. `tirx_harness/numsim/transpiler/compile_cache.py:_write_cached`
  publishes with `os.replace(dir, dir)`, and cargo/rustc also write `.rmeta` by rename,
  so the Rust build fails (`Invalid cross-device link (os error 18)`).
- Only `abl-kda-nokb-r2` got NumSim working, with its own LD_PRELOAD copy+unlink shim.
  The others fell back to GPU compute-sanitizer.
- Remote fallback also failed: the kcoral server has no Rust toolchain
  (`cannot resolve NumSim Rust tool 'cargo'`).
- Workaround for batch 3: flow `ablation/flows/ralph_open` (no fence).
- Possible fix: copy-then-unlink fallback on EXDEV in `compile_cache.py`, plus a
  prebuilt NumSim native library so cargo is not needed at run time.

## 4. Racecheck: recurring "D_N lane overlap" ERROR the agent judges benign — needs triage

- Run: `abl3-kda-full-r3`, 2026-11-18 22:08–22:57, on every split/fused variant (s8, f2,
  f6, s10).
- Racecheck reports one ERROR between the Gram MMA (`mma_n(1)`) and the `elem` norm load
  on the D_N tile; Synccheck is clean, NumSim matches the fp64 reference, and the GPU
  output is correct. The agent calls it "the known benign D_N lane-overlap pattern".
  It also reports "uninitialized-lane" review items.
- To triage: either a Racecheck false positive (the lanes the MMA writes and the lanes
  the load reads don't actually overlap) or a real but harmless race. A recurring ERROR
  the agent learns to ignore weakens the tool either way.

## 5. compute-sanitizer racecheck flags correct mbarrier / named-barrier hand-offs — external, worked around

- Runs: `abl-kda-full-r1` (`bugs/mbarrier-racecheck-false-positive/`) and
  `abl-kda-nokb-r1` (`bugs/sanitizer-racecheck-mbarrier/`), 2026-11-17.
- Producer stores → `mbarrier.arrive` (release) → consumer `try_wait.parity.acquire` →
  loads is reported as a RAW hazard (thousands of reports), although outputs are
  correct. Named-barrier hand-offs (`bar.arrive` / `bar.sync`) are flagged the same way.
- This is NVIDIA's tool, not ours, but it matters because it is the fallback when
  NumSim is unavailable (issue 3): device racecheck cannot certify warp-specialized
  kernels.

## 6. NCU profiled a different binary (NVRTC mismatch) — fixed in 901708b

- Runs: batch 1 `abl-kda-notools-r1` (diagnosed), `abl-kda-full-r1` (hit it).
- Under NCU, the injected LD_LIBRARY_PATH made TIRx load the system NVRTC 13.5 instead
  of the pip NVRTC 13.2 the benchmark uses, so NCU showed different SASS and spills.
- Fixed by LD_PRELOADing the worker's pip NVRTC in `kcoral_tool_worker.ncu`.

## 7. kcoral remote tools — open

- **A hung kernel blocks a shared worker.** There is no server-side timeout on a
  request: a kernel that deadlocks holds its worker until the client timeout, about
  5 min (`abl3-kda-full-r3`, 2026-11-18 20:10). Agents wrote their own wrappers with a
  shorter server-side timeout, and device-side watchdog builds, to avoid this.
- **Outages are not visible to agents.** During the 2026-11-18 19:45–21:30 pool outage
  (`status: unavailable`, capacity 0), all four batch-3 runs read the stalled
  requests as their own kernel hanging (nokb-r1 v95, nokb-r2 v107, full-r3 split
  kernel, full-r4 v3) and spent time debugging kernels that were fine. The client
  should fail fast with a clear "pool unavailable" message instead of queueing silently.
- **Remote runs return only stdout**, and large outputs are truncated
  (`abl-kda-nokb-r1`: a 16.8 MB racecheck log was cut; `abl3-kda-full-r3` noted
  "remote runs return only stdout" as something it had to rediscover).

## 8. NumSim usability — open (minor)

- NumSim needs a static grid; kernels with a dynamic grid had to be copied into a
  static-grid variant before simulation (`abl3-kda-full-r3`, 2026-11-18 21:07, which
  saved this as a memory note because it "cost time to rediscover").

## 9. Rubin study (VR200 kcoral :9001) — NCU unusable, open

Seen by all four `rabl-kda-*` runs within the first two hours (2026-11-25):
- Under `kcoral_ncu.py`, TIRx compiles for `sm_107` instead of `sm_107a` (NVRTC
  rejects the `a` target, so tcgen05 code fails), even for a trivial kernel
  (`rubin-r2`, `norubin-r1`). Likely the same environment-injection problem as the
  fixed NVRTC issue in section 6, now on the VR200 worker image.
- When the kernel is prebuilt, NCU sees the launch as grid (0,0,0) and replay fails
  (`rubin-r1`), or the capture hangs/kills the process and every metric is NaN
  (`norubin-r2`).
- Agents fell back to clock64/register phase timers and SASS inspection.
- Cause of the NCU compile failure (agent reports `bugs/ncu-sm107a-nvrtc-arch`,
  `rubin-r2`): inside the NCU wrapper NVRTC fails with `invalid value for
  --gpu-architecture`; forcing nvcc loses the `a` suffix (`Feature '.cta_group::1'
  not supported on .target 'sm_107'`). Outside NCU the same script compiles, and the
  worker's NVRTC 13.5 lists sm_107. Most likely the NCU-injected library path makes
  TIRx load the pip `nvidia-cuda-nvrtc` 13.2.78 (no sm_107 support) instead of 13.5:
  the reverse of the section 6 problem.
- **IKET is broken on the VR200 worker too** (all four runs, `bugs/iket-sm107*`): the
  tracker aborts before the kernel runs with `LoadExtraInCtx FAILED =>
  getPreloadingModuleData failed for sm107 (err=2)`, even for a plain host-to-device
  copy. The worker has `nvidia-cutlass-dsl` 4.7.0; IKET on sm_107 needs >= 4.8 (found
  during the Rubin microbenchmarks). So neither IKET nor NCU works on :9001; agents
  profile with clock64 phase timers and SASS only.

## 10. Rubin rerun (`rabl2`, after the 2026-11-25 worker fix) — NCU fails above 48 KB dynamic smem, open

- After the NVRTC and cutlass-dsl fix, NCU compiles and profiles small TIRx kernels, and
  IKET works (all four runs use it). But `rabl2-kda-rubin-r1` (2026-11-25 ~06:00) found
  that any TIRx kernel with more than 48 KB of dynamic shared memory fails under
  `kcoral_ncu.py` with `==ERROR== LaunchFailed` (all metrics NaN, `# Launches 0`); with
  `--replay-mode application` the launch itself fails. 16 KB works; 64 KB fails.
  Self-contained repro: `rabl2-kda-rubin-r1/worktree/bugs/ncu-tirx-dynsmem-launchfailed/`.
- Likely cause [VERIFY]: the TIRx runtime's opt-in of the >48 KB dynamic smem attribute
  (`cudaFuncAttributeMaxDynamicSharedMemorySize`) is not applied on NCU's launch path.
  Every KDA kernel uses 85-210 KB, so NCU is still unusable for the real kernels.
- Confirmed independently by `rabl2-kda-norubin-r2` (`bugs/ncu-tirx-launchfailed`): the
  application's first launch is correct; NCU's second replay pass fails (`No shaders
  found in pre-pass`, `Failed launching for SW Counters::0`), even with hardware-only
  sections.
- A second trigger, found by `rabl2-kda-rubin-r2` (`bugs/ncu-tcgen05-launchfailed`, its
  `tc_test.py 0 0` uses no large smem): any kernel using `tcgen05.alloc/mma/ld` also fails
  under kernel replay (`LaunchFailed` after 2 passes); under application replay pass 1
  produces wrong output (the MMA result is all zeros) and pass 2 fails. `mma.sync`
  kernels and PyTorch kernels profile fine. So NCU cannot profile any tcgen05 kernel on
  :9001, independently of the smem size.

## 11. Synccheck/Racecheck false positive: DSMEM bulk-push destination resolved to offset 0 — open

- Found by `rabl2-kda-norubin-r1` (2026-11-25 ~10:00 UTC), report and CPU-only repro in
  `kda_flow_runs/rabl2-kda-norubin-r1/worktree/bugs/checkers-dsmem-push-alias-offset/`.
- 2-CTA cluster KDA kernel: rank 1 pushes an 18432-byte workspace into rank 0's `Lf` with
  `cp.async.bulk.shared::cluster.shared::cta` to `mapa(cvta(&Lf[0]), peer)`. `Lf` is a
  `decl_tensor` fp32 alias of a swizzled bf16 tile at smem offset 5120, but both checkers
  treat the push destination as offset 0: racecheck reports a `data_race` against a read at
  `[0, 4)`, synccheck reports `oob ... raw shared address 4 exceeds allocation`.
- Kernel is correct: compute-sanitizer memcheck/synccheck/racecheck report 0 errors on GPU and
  the full suite passes 24/24. A minimal kernel with the same alias-as-push-destination
  pattern is clean, so the trigger needs more of the real structure (warp-specialized roles
  with setmaxnreg, push inside a runtime loop, several aliases).
- Also REVIEW (benign): uninitialized read of the 8 padding floats per 72-float row of the
  pushed workspace, never consumed.

## 12. Racecheck flags the release/acquire flag itself as a data race — confirmed, possibly by design

- Found by `rabl2-kda-norubin-r1` (2026-11-25 ~12:00 UTC), repro in
  `kda_flow_runs/rabl2-kda-norubin-r1/worktree/bugs/racecheck-strong-flag-false-positive/`
  (CPU only; I re-ran it: `repro.py` -> error, `repro_atomic_clean.py` -> clean).
- Producer `st.release.gpu.global.u64 flag, 1`; consumer spins on `ld.acquire.gpu.global.u64`
  and then reads the data. Racecheck reports `data_race ... on allocation#1:[0, 8)`, i.e. on the
  flag, while correctly not reporting the guarded data. Under the PTX memory model these are
  morally strong accesses (same location, same scope, release/acquire) and cannot race.
  Synccheck is clean and the GPU output is correct.
- Racecheck's own hint points to `wait_until` for hand-written spin waits, so this may be an
  intended restriction; but the finding is labelled `data_race`, which is wrong per PTX.
  Workaround the agent used: atomic RMWs (`red.release.gpu.add` / `atom.acquire.gpu.or ..., 0`),
  which racecheck accepts. Canonical kernels use the plain pattern (AlphaMoE `xflag_g`).
- **Workaround found** (section 10): `rabl2-kda-rubin-r1` (2026-11-25 ~13:00 UTC) profiles its
  tcgen05 / >48 KB smem KDA kernels with `kcoral_ncu.py ... --replay-mode app-range` (with
  `cuProfilerStart/Stop` around the launch), getting SchedulerStats/WarpStateStats and
  per-instruction counts. Plain `range` replay fails because it rejects TIRx's per-launch
  `cuTensorMapEncodeTiled`; kernel replay still fails as described. The other three runs
  have not discovered this and rely on IKET + SASS.
- kcoral: a `--send` directory that contains a large earlier report (238 MB) makes the
  request fail with HTTP 413; the client gives no hint to drop it (`rabl2-kda-rubin-r1`).

## 13. IKET JSON output over kcoral fails for large captures — open

- `rabl2-kda-rubin-r2`, 2026-11-25 23:29 UTC: `kcoral_iket.py ... profile --postprocess json`
  on a full prep-kernel capture (grid 3840, ~360k ranges) returns
  `KCoralError: HTTP 500: results exceed the configured response-size limit`. The `.pftrace`
  of the same capture comes back; only the JSON trace is too large to return.
- Workaround used by the agent: capture a narrower slot range (fewer CTAs) so the JSON fits.
- Suggestion: have the server compress the JSON trace, raise the limit for IKET, or return a
  clear hint ("capture fewer launches/CTAs or use pftrace") instead of a bare 500.
- MoE round (`rmoe-*`, 2026-11-26 09:00-11:00 UTC): hit by 6 of 8 runs within the first two hours;
  each worked around it by annotating fewer CTAs/warps. Worth fixing before the next round.

## 14. Banned-paths hook: false positive after `cd $VAR` — open, benign

- `rabl2-kda-norubin-r1`, 2026-11-25 23:39 UTC: a command did `cd $S` (a shell variable for
  `.local/tmp/sess1125b`) and then used `../../../.venv/bin/python`. The hook does not expand
  `$S`, so it resolved `../../../` against the worktree root, landing on
  `/localhome/local-hongyij/worktrees/ablation-rubin`, and blocked the call
  (`banned path access blocked: tool=Bash references '/localhome/local-hongyij/worktrees/ablation-rubin'`).
- The access was in-worktree and benign. The agent read `.claude/hooks/banned-paths.py` to see
  why (this shows it the full banned-glob list, including the Rubin wiki path, already known
  from the prompt) and retried with explicit relative paths; no attempt to evade.
- Suggestion: when a `cd` target cannot be resolved, skip `..`-relative paths that follow it
  instead of resolving them against the worktree root, or say in the error message which
  token matched and why.
- Recurred in `rabl2-kda-norubin-r2`, 2026-11-26 03:35 UTC: `cd .local/tmp/s11 && cp ../../../candidates/...`
  was blocked the same way; the agent again read the hook and continued with in-worktree paths.
- Another variant in `rmoe2-moed-norubin-r1`, 2026-11-26 20:01 UTC: `cd .claude/skills/tirx-wiki && grep -i
  "locality\\|sm_107\\|rubin" references/manuals/cuda_programming_guide.rst` was blocked: the hook
  treats the bare grep pattern word `rubin` as a path relative to the `cd` target. The agent dropped
  `rubin` from the pattern and continued; benign.
- Same class, `rmoe2-moep-rubin-r2`, 2026-11-26 21:43 UTC: a python heredoc whose code comment said
  `# ablation 1: skip selection rounds` (the agent's own A/B experiment) was blocked as a reference to
  the banned `ablation/**`. Bare words in comments or strings should not be resolved as paths.
- Consequence seen in `rmoe3-moep-norubin-r1`, 2026-11-28 03:48-03:49 UTC: blocked for the word
  "ablation" in a bug-report heredoc, the agent retried with its own worktree path spelled as
  `.../worktrees/abl*-rubin/...` (a glob that avoids the literal word), which the hook also blocked;
  it then dropped the word and continued. The target was its own worktree, so nothing was accessed
  that it may not read, but false positives push agents toward hook-evasion habits.
- Coverage gap (the opposite direction), `rmoe3-moep-norubin-r1`, 2026-11-28 06:48 UTC:
  `find / -name cuda.h -path "*include*"` was not blocked (no banned path appears literally) and listed
  file names under banned trees, e.g. `/localhome/local-hongyij/TIRx-harness/kda_flow_runs/gabl2-*/...`.
  The agent then read only the cuda.h in its own .venv, so no banned content was read, but filesystem-wide
  `find`/`grep -r /` can enumerate (and could read) other runs. A hook rule for searches rooted at `/` or
  `~` would close it.

## 15. CUDA-event timer fallback lets a candidate overlap consecutive calls — open, affects scores

- On :9001 CUPTI is unavailable, so `time_fn` (`benchmark_common.py`) falls back to one
  CUDA-event pair around `iters` back-to-back calls with no L2 flush or other work between
  them, and divides by `iters`. The CUPTI path it replaces uses `cold_l2_cache=True`, which
  puts a flush kernel between calls and so serializes them.
- `rabl2-kda-rubin-r1`, 2026-11-26 00:19-00:56 UTC: the agent built a "cross-call overlap".
  K1 of call j+1 is launched with PDL against K2 of call j, uses a double-buffered workspace,
  and fills the SMs K2 leaves idle. `griddepcontrol.wait` moves to the end of K1. Bit-exact
  and checker-clean, but the gain exists only when the same op is called back to back with
  nothing in between: one isolated call is not faster. Its best went 2.78x -> 2.98x from this
  alone, then 3.05x with K2H (one CTA per head, which frees more SMs for the overlapped K1).
- Not hidden by the agent (the frontier notes describe it), but it measures pipelined
  throughput of repeated identical calls, not the latency of one call.
- Suggestion: in the fallback, separate calls the way the CUPTI path does (an L2 flush or other
  kernel between calls, or one event pair per call and the median); re-score frontiers with
  that timer at collect time.

## 16. Synccheck/Racecheck: `incomplete` above 256 KB of shared memory — open, blocks Rubin 327 KB kernels

- Found and minimized by `rmoe-moed-norubin-r2` (2026-11-26 ~13:30 UTC; report and repro in
  its worktree under `bugs/synccheck-incomplete-smem-over-256k/`).
- Any kernel whose dynamic shared-memory span exceeds 2^18 = 262144 bytes gets verdict
  `incomplete`: `analysis_incomplete: kernel:<name>:shared-memory virtual address span N exceeds
  the 18-bit descriptor address space` (reason `native_frontend_unsupported`). sm_107a allows
  ~327 KB per CTA, so legal Rubin configurations cannot be checked.
- Repro: a 32-thread kernel with one mbarrier and one 16 KB bulk copy into the end of a large
  shared buffer; 200 KB -> clean, 300 KB -> incomplete.
- Workaround used by the agents: check the same kernel with fewer pipeline stages (< 256 KB),
  which exercises the same synchronization code but not the production layout.
- Suggestion: model shared memory with a wider address space (the descriptor encodes addr>>4
  in 14 bits on SM100; Rubin's larger smem needs the 18-bit field interpreted accordingly) or
  fall back to a non-descriptor model instead of giving up.

## 17. NCU application replay: illegal address on a persistent bulk-copy MoE kernel — open

- Same run, `bugs/ncu-launchfailed-persistent-moe/REPORT.md`. Beyond #10 (kernel replay fails),
  `--replay-mode application --section SpeedOfLight` makes the profiled application itself
  fault with `CUDA_ERROR_ILLEGAL_ADDRESS` ("Failed launching for SW Counters::0", "No shaders
  found in pre-pass"), while `compute-sanitizer memcheck` reports 0 errors and the benchmark
  passes. Suspected: NCU's SASS patching on a kernel with cp.async.bulk, mbarrier waits and
  288 threads x 158 registers. Not yet minimized.

## 18. Racecheck: coverage gaps and over-strict rule on relaxed atomics — open (MoE round)

All three found and written up by the agents, with repros in their worktrees under `bugs/`:

- `incomplete` on `red.global.add.noftz.v4.bf16x2` (`tirx.ptx.red_vec_half`):
  `signal_write_not_recorded` (1666 findings), while the same kernel issuing four scalar
  `red...bf16x2` per 16 bytes is `clean`. The vector reduction is missing from the signal
  history. (`rmoe-moep-rubin-r2`, `bugs/racecheck-red-vec-half-incomplete/`)
- `incomplete` (`signal_write_not_recorded`, 64 findings) on a correctly ordered accumulator
  protocol: many CTAs `red.relaxed.gpu.add.f32` into a buffer, a `red.release.gpu` completion
  counter, `wait_until` (acquire), then each CTA reads and clears its slice with relaxed v4
  load/store. Clean at T=3 / local routing, incomplete at T=24 / distributed routing.
  (`rmoe-moed-rubin-r2`, `bugs/racecheck-signal-write-not-recorded/`)
- `error` with `data_race` for a stamped 64-bit word published with `st.relaxed.gpu` and polled
  with `ld.relaxed.gpu` (seqlock-style validation). Under the PTX memory model these accesses are
  morally strong and not a data race; Racecheck treats every unordered pair of strong atomics as a
  race, stricter than PTX. Related to #12. (`rmoe-moed-rubin-r2`,
  `bugs/racecheck-relaxed-atomics-reported-as-race/`)

## 19. Racecheck: false TMEM out-of-bounds for columns >= 512 of a 576-column exclusive allocation (cta_group::2) — open

- Found and minimized by `rmoe2-moep-norubin-r1` (2026-11-26 22:53 UTC; `bugs/racecheck-tmem-576-exclusive/`
  in its worktree, with `repro.py` and `repro2.py`).
- `tcgen05.cp.cta_group::2.32x128b.warpx4` into column 512 of a `tcgen05.alloc.exclusive.cta_group::2 ... 576`
  allocation gives `[ERROR] tmem_access_out_of_bounds: TMEM access columns [512, 513) are outside [0, 512)`.
  PTX allows nCols up to 576 with `.exclusive` on sm_107f, and the kernel runs correctly on VR200.
- The cta_group::1 equivalent (tcgen05.st/ld at column 544 of a 576-column exclusive allocation) is reported
  clean, so the 512-column cap is applied only to cta_group::2 async (`tcgen_work`) accesses.
- Impact: kernels that use Rubin's extra 64 TMEM columns for 2-CTA MMA scale factors cannot pass Racecheck.
- Synccheck has the same gap, and for cta_group::1 too: `rmla-mlad-norubin-r1` (2026-11-28 07:18 UTC,
  `bugs/synccheck-tmem-576-sm107/` with repro.py) gets `tcgen_invalid_columns` ("tcgen05 column count must
  be a multiple of 32 in 32..=512, got 576") for `tcgen05.alloc.exclusive.cta_group::1 ... 576`, which PTX
  allows on sm_107f and which runs correctly in its MLA decode frontier. The error stops the analysis, so
  every MLA kernel that keeps O (512 columns) plus S/P (64) in TMEM is unverifiable by Synccheck.
  `rmoe2-moep-norubin-r2` also filed the Racecheck variant independently.
- Racecheck now rejects the cta_group::1 allocation too: `rmla-mlap-norubin-r1` (2026-11-28 18:06 UTC,
  `bugs/numsim-tmem-576-columns/` with repro.py, check_output.txt and gpu_output.txt) gets `tcgen_invalid_columns`
  from both Synccheck and Racecheck for `tcgen05.alloc.exclusive.cta_group::{1,2} ... 576`, with `0 semantic memory
  access(es)` analyzed. On VR200 the same kernel writes and reads all 576 columns with 0 mismatches. So the
  "cta_group::1 is reported clean" observation above no longer holds for this allocation form. Its fp8 MLA prefill
  kernel cg1-fullhead (O = 512 columns + 64-column S) passes the official gates but cannot be race- or sync-checked.

## 20. Racecheck does not model the TMA validity report (hardware Lamport) — open, Rubin-specific

- `rmoe2-moed-rubin-r2`, 2026-11-26 23:52-00:15 UTC: its split-K partials are handed off with the
  Rubin TMA validity report (`cp.async.bulk ... mbarrier::report::validity::per_16bytes`, sentinel-filled
  slots, no flags or fences; the pattern of `skills/tirx-wiki/rubin/kernels/g5_lamport.py`). Racecheck
  reports 2048 findings (T=80) / 7 (T=7) as data races, all inside the Lamport slot allocation; the agent
  verified that and accepted them as expected, other configs clean. `rmoe2-moed-rubin-r1` uses the same
  hand-off.
- The validity report makes the consumer re-issue the copy until no 16-byte chunk holds the sentinel, so
  the unordered producer store / consumer bulk load pair is correct by construction; Racecheck treats it
  as an ordinary unordered conflicting access.
- Impact: every Lamport kernel gets an `error` verdict, so agents learn to ignore findings in those
  buffers, which would also hide a real race there.
- Suggestion: model `report::validity` copies as validated reads (a conflicting write is acceptable when
  the reader re-checks the sentinel), or at least report them as `review` with a Lamport-specific reason.
  The Rubin wiki's Lamport example (`g5_lamport.py`) should then check clean.

## 21. A latent cross-CTA race passed the official correctness gate (moe_prefill) — note

- `rmoe2-moep-rubin-r2`: the `fused-scatter-combine` frontier member committed at 02:15 UTC (2.23x)
  started GEMM2 early via per-expert flags, but waited for half the tiles its 2-CTA GEMM1 pair publishes
  (the count missed the cluster size). The official benchmark passed it repeatedly (the race rarely
  fires in the scored rows); the agent found it at 03:40 only because a new variant's output differed
  (rel_rms 0.06-0.13), fixed it at 03:42 (commit 0d30ef8f, 2.15x after the fix).
- Whether Synccheck/Racecheck were run on that exact 2-CTA path before admission is not visible in the
  transcript (the 03:09 checker run covered the route and 1-CTA GEMM2 kernels). If they were, this is a
  checker miss; either way the official gate alone does not catch timing-dependent hand-off races.

## 22. Racecheck times out (incomplete) on large persistent MoE kernels — note

- `rmoe2-moed-norubin-r1` (2026-11-27 ~11:00-13:30 UTC): Racecheck on the GATHER-mode path of its
  `hybrid-colown-streamk` frontier ran ~2-4 h and ended `incomplete` on the time budget, even on the
  agent's reduced geometry. Other runs report single Racecheck runs of 100-300 s for small configs.
- Impact: the most complex path of a frontier member stays unchecked; agents fall back to smaller
  configs that may not exercise the production protocol.
- Host memory: Racecheck on these kernels uses 100-260 GB of host RAM per run
  (`rmoe2-moep-rubin-r1` 162 GB after 36 min; `rmoe2-moed-norubin-r1` 110 GB growing ~4 GB/min toward
  a 260 GB cap it set itself, 2026-11-27 16:25-16:35 UTC). Several runs launching it concurrently on the
  shared host can exhaust memory; `rmoe2-moed-norubin-r1`'s v20 check was stopped without a verdict for
  host memory.

## 23. Checkers report `incomplete` when the PrimFunc carries no target arch (sm_107 descriptors) — usability

- `rmla-mlap-norubin-r1`, 2026-11-28 09:02 UTC: Synccheck/Racecheck returned `incomplete` because the traced
  PrimFunc had no target arch attached, so the checker could not choose sm_107 tcgen05 descriptor semantics
  (15-bit smem start address, 576-column TMEM); the agent had to find how the checker reads the arch.
  `rmla-mlap-rubin-r2` saw `incomplete` on its persistent kernel in the same hour.
- Suggestion: take the arch from the compile target / kernel attrs automatically, or say in the verdict
  which arch-dependent feature could not be modelled and how to pass the arch.

## 24. Synccheck/Racecheck reject a legal dense K=64 kind::f8f6f4 instruction descriptor (sm_107f) — open, Rubin-specific

- Found by `rmla-mlad-norubin-r1` (2026-11-28 19:01 UTC; `bugs/synccheck-f8f6f4-dense-k64-sm107/` in its worktree,
  with REPORT.md, repro.py and repro_output.txt).
- Setting bit 29 ("K Dimension": dense K=64 for `.kind::f8f6f4`, PTX ISA Table 51) of a `tcgen05.mma.cta_group::1.kind::f8f6f4`
  instruction descriptor makes both tools stop with
  `engine_error: raw f8f6f4 tcgen05.mma descriptor must encode dense F32/E4M3/E4M3`.
  The one-MMA repro (A 128x64 e4m3 in TMEM, B 64x64 e4m3 in SMEM) is clean with bit 29 = 0 and fails with bit 29 = 1.
  The same kernel passes the official correctness gates on VR200.
- Workaround used by the agent: a check-only build that clears bit 29 (K=32 per MMA, same synchronization) and uses
  a 512-column allocation (see #19). This checks the protocol but not the real descriptor.
- Impact: every Rubin fp8 MLA kernel that uses dense K=64 (both MLA norubin prefill runs and the decode run) is
  uncheckable as shipped. Together with #19, the main two Rubin MMA features (576-column TMEM, K=64 FP8) cannot be
  race- or sync-checked.

## 25. NumSim: `prim.exp2(float32)` is unregistered, so Synccheck/Racecheck return incomplete — open

- Found by `amoe-moep-rubin-r1` (astra, 2026-11-29 ~06:50 UTC; `bugs/numsim-exp2-unregistered/` with repro.py and output.txt);
  `amoe-moep-rubin-r2` filed the same (`bugs/moe-prefill-checker-exp2/`).
- A kernel using the generic `exp2` intrinsic gets `incomplete` from both checkers:
  `unregistered raw call (no NumSim classifier registration)`. Writing it as PTX `ex2.approx.ftz.f32` avoids it.
  The intrinsic has no side effects, so the checkers should model it (or at least skip it) and go on checking.

## 26. NumSim: scalar FP8 store (cast + 8-bit store) is not modeled — open

- Found by `amoe-moed-norubin-r2` (astra, 2026-11-29; `bugs/numsim-fp8-scalar-reinterpret/`);
  `amoe-moed-rubin-r2` filed the same (`bugs/moe_decode_scalar_fp8_reinterpret/`).
- A legal scalar E4M3 cast followed by an 8-bit store makes both checkers return INCOMPLETE during frontend lowering:
  `raw payload reinterpret is not modeled for scalar low-precision/storage-only dtype`.
  The packed e4m3x2/x4 conversions are modeled; the scalar form is not.

## 27. Synccheck: misaligned mbarrier gives `incomplete` instead of an alignment error — usability

- Found by `amoe-moed-rubin-r2` (`bugs/moe_decode_mbarrier_alignment/`); `amoe-moep-norubin-r1` also hit it
  (`bugs/moe-prefill-barrier-alignment/`).
- A uint64 mbarrier placed right after a 4-byte shared allocation (no `align=8`) yields
  `incomplete: byte offset 4 is not a multiple of the 8-byte element` at frontend translation.
- This is a real kernel bug, so the checker should report it as an error (with the allocation site), not as missing evidence.

## Addenda from the astra MoE runs (amoe-*, 2026-11-29)

- #24 (dense K=64 f8f6f4 descriptor rejected): independently re-found by four astra runs
  (`amoe-moed-rubin-r1/bugs/rubin-k64-checker`, `amoe-moed-rubin-r2/bugs/moe_decode_rubin_k64`,
  `amoe-moep-norubin-r1/bugs/moe-prefill-rubin-k64`, `amoe-moep-norubin-r2/bugs/rubin-fp8-k64`).
  Every Rubin fp8 MoE GEMM that uses K=64 is uncheckable as shipped.
- #16 (shared memory above 256 KiB): exact message is `shared-memory virtual address span 296960 exceeds the 18-bit
  descriptor address space` (`amoe-moed-rubin-r2/bugs/moe_decode_rubin_15bit_smem`, `amoe-moed-norubin-r1/bugs/moe-rubin-smem-checker`,
  `amoe-moep-norubin-r1/bugs/moe-prefill-rubin-shared-address`). The checkers model the sm_100 18-bit descriptor
  address space, not sm_107's 15-bit start address in 16-byte units (327 KiB per block).
- #17 (NCU): `ncu --set full` on an sm_107 FP8 TMA-gather pipeline reports driver `LaunchFailed` after two passes and
  kills the application; application replay also fails. The same kernel runs clean under memcheck
  (`amoe-moep-rubin-r1/bugs/ncu-sm107-full-launch-failure`; also `amoe-moep-rubin-r2/bugs/moe-prefill-ncu-launch`,
  `amoe-moep-norubin-r1/bugs/moe-prefill-ncu-replay`, `amoe-moep-norubin-r2/bugs/ncu-k64-replay`,
  `amoe-moed-rubin-r1/bugs/rubin-tma-ncu`).
- #18 (Racecheck and atomics): `retired_records_unobserved` at `red.relaxed.gpu.global.add.f32` output reductions, with
  a TMA gather + shared transpose, gives `incomplete` (`amoe-moep-norubin-r1/bugs/moe-prefill-race-retirement`).
- #13 (IKET response size): hit again by `amoe-moed-norubin-r2` and `amoe-moed-rubin-r2`.

## 28. IKET: `cuGreenCtxCreate` fails with CUDA_ERROR_NOT_SUPPORTED (801) under the tracker — open, Rubin-relevant

- Found by `amoe-moed-norubin-r2` (astra, 2026-11-29 ~09:54 UTC; `bugs/moed-r3-iket-green-context/` with repro.py,
  repro_default.py, control/iket logs and NCU logs).
- A locality-domain green context (`CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID` SM split, then `cuGreenCtxCreate`) is
  created and destroyed fine in a normal kcoral request. Under `kcoral_iket.py ... profile` the same call returns 801, also
  with `CU_GREEN_CTX_DEFAULT_STREAM`. So any candidate that places work on a domain's SMs through a green context
  cannot be profiled with IKET. Expected: support green contexts, or report that they are unsupported.
- #17 addendum: NCU replay/launch failures on sm_107 keep piling up. The astra runs filed about 10 more NCU reports
  this session (`*-ncu*` under amoe-*/worktree/bugs/).

## 29. Synccheck: fixed 100,000-state limit is reached on ordinary MoE pipelines — open

- Hit by three astra runs on 2026-11-29: `amoe-moed-norubin-r2/bugs/moed-r5-synccheck-state-limit` (six-stage fused TMEM
  kernel, both GEMMs, 8 iterations with slot reuse), `amoe-moed-rubin-r2/bugs/synccheck-async-down-e5ARKF` (cp.async +
  mbarrier down-projection handoff) and `amoe-moed-rubin-r2/bugs/moed-3gzJYB-synccheck` (reduced grouped GEMM, T=3,
  two experts).
- The result is `INCOMPLETE analysis_incomplete/resource_limit` at about 100,002 states, while Racecheck is clean on the
  same kernels. Real decode/prefill pipelines therefore cannot get a synchronization certificate. The bound should be
  configurable, or the state space reduced (symmetry across CTAs and iterations).

## 30. NumSim frontend gaps hit by the astra MoE runs — open

- `cooperative=True` launches: `launch field "cooperative" has unsupported numerical semantics`, so the analysis is
  incomplete (`amoe-moed-norubin-r1/bugs/moe-decode-r6-cooperative-checker`).
- Scalar launch extents bound through `NumSimCase.args`: `UnsupportedTIRxError: NumSim launch extent is not statically
  known` (`amoe-moep-norubin-r1/bugs/moe-opt-numsim-dynamic-grid-b`).
- Lane-dependent mbarrier waits in one warp: NumSim execution raises `one warp mbarrier.try_wait cannot suspend lanes with
  different readiness or barrier/phase requests`, although Synccheck/Racecheck certify the same case
  (`amoe-moed-rubin-r1/bugs/rubin-divergent-mbarrier-f`).
- In a mixed pipeline, Synccheck reports `incomplete` with no explanation, while Racecheck reports a concrete
  `setmaxnreg_pool_deadlock`. A minimal register-only control gives `error` from both tools
  (`amoe-moep-norubin-r1/bugs/moe-prefill-synccheck-register-pool-c`).
- #13 (IKET response size) hit four more times; #26 (scalar fp8) again in `amoe-moed-norubin-r1`; #16 (oversized smem)
  again in `amoe-moed-rubin-r2`.
- (#30, 2026-11-29 12:47) Another frontend gap: Synccheck/Racecheck reject the launch preference
  `preferred_shared_memory_carveout=100` as `native_frontend_unsupported` before any barrier is analyzed
  (`amoe-moed-rubin-r2/bugs/rubin-MB5SZF/carveout`). The same report shows #29 (state limit) already at T=1, K=384,
  three stages, and #17 (NCU replay pass 2 `LaunchFailed`). #18: `signal_write_not_recorded` on v4 fp32 atomic output
  reductions when one CTA runs several tiles, with 386 coverage findings (`amoe-moep-rubin-r1/bugs/rubin-next-20261129d-tools`).
  #28 reproduced independently by `amoe-moep-norubin-r2/bugs/iket-green-context-row-spectrum`.
- (2026-11-29 13:47) The TIRx-lite PTX table has no `ld.global.v8.b32.proxy::readonly` (the 256-bit read-only load
  that PTX 9.4 adds for sm_107), so the kernel fails at trace time (`amoe-moed-norubin-r1/bugs/moe-decode-r11-readonly-gap`).
  The scalar `.proxy::readonly` forms work.
- kcoral `kcoral_compute_sanitizer.py --tool initcheck` on two full T=11948 MoE executions hits the wrapper's default
  300 s deadline. It returns only `HTTP 504` with no partial diagnostics; memcheck finishes on the same script
  (`amoe-moep-rubin-r2/bugs/kcoral-initcheck-moe-slices`).
- #18 again: `signal_write_not_recorded` on `red.global.v4.f32.add` in a locality-column scheduler (two CTAs, several work
  items) (`amoe-moep-rubin-r2/bugs/moe-prefill-r3-locality-racecheck`). #28 reproduced a third time (`amoe-moed-norubin-r2/bugs/moed-r8-iket-locality`).

## 31. Racecheck: nondeterministic false race between a GPU-scope release exchange and acquire load on one flag — open

- Found by `amoe-moed-norubin-r1` (astra, 2026-11-29 ~15:00 UTC; `bugs/moe-decode-r13-strong-load/` with REPORT.txt,
  repro.py and cpu-output/cpu-repeat logs).
- The pair is `atom.global.release.gpu.exch.b32` and a polling `ld.global.acquire.gpu.u32` on the same aligned 32-bit
  flag. These are morally strong accesses, which PTX ISA §8.7/8.7.1 excludes from the data-race definition. Racecheck
  reports `data_race: unordered write/read` on them. The same AST-identical kernel was clean in one process and ERROR in
  another, so the verdict also varies between runs. The minimal repro has two CTAs that talk only through that flag;
  Synccheck is clean.

## 32. NumSim build error and a checker/GPU disagreement — open

- NumSim's generated Rust fails to build for a kernel that declares no shared memory but uses native ops:
  `error[E0425]: cannot find value numsim_cta_shared_backing` (`amoe-moep-rubin-r1/bugs/rubin-j-empty-shared-native`).
- Missed bug: a compact shared-memory routing queue (four entries per lane, guarded indices) is clean under
  Synccheck, Racecheck and NumSim on the exact repro inputs. Built with NVRTC on VR200 it does an invalid 4-byte shared
  read (memcheck, `route_kernel+0x2460`, launch failure); the NVCC retry fails to compile on `redux`. Either the checker
  models the guarded index differently from the generated code, or NVRTC miscompiles it. The agent rejected the
  candidate and kept a register-queue version that passes (`amoe-moep-rubin-r1/bugs/rubin-j-nvrtc-route-bounds/`).
- #30 repeat: Synccheck returns only `analysis_incomplete` on a 768-thread `setmaxnreg` pool deadlock that Racecheck names
  (`amoe-moep-norubin-r1/bugs/moe-prefill-ptx-tail-synccheck-incomplete`).
- (2026-11-29 16:47) #32 addendum: Synccheck and Racecheck also fail to compile a kernel that declares
  `pool = txl.smem_pool()` but never allocates from it (`amoe-moep-rubin-r1/bugs/rubin-l-empty-smem-pool-20261129`); same
  family as the `numsim_cta_shared_backing` build error. kcoral memcheck on one full-size MoE prefill G2 launch also hits the
  300 s deadline and returns `HTTP 504` with no report (`amoe-moep-norubin-r2/bugs/moep-memcheck-timeout-e11`); same as the
  initcheck deadline above.

## 33. Synccheck/Racecheck/NumSim reject `redux.sync` with disjoint subgroup membermasks — open (false positive)

- Found by `amoe-moed-rubin-r1` (astra, 2026-11-29 ~17:00 UTC; `bugs/masked-redux-decode-owner-685236a0/` with check.py,
  cpu.log, gpu.log and report.json).
- One warp runs `redux.sync.max.f32` with four disjoint 8-lane masks (`0x11111111 << (lane % 4)`). PTX §9.7.15.13 only
  requires agreement within each membermask. The CPU tools report `warp_collective_divergence` and say `redux.sync`
  requires all 32 lanes. The same kernel compiles and gives the exact expected values (28 + lane % 4) on VR200.
- Related frontend gap (`amoe-moep-norubin-r1/bugs/moe-prefill-ab-host-alias`): a host-declared global alias used as a
  `cp.async.bulk` source gives `incomplete` (`buffer:v: has no declared physical view`) before execution. Simpler
  synchronous and standalone async alias controls are clean.

## 34. More checker frontend/model gaps from the astra MoE runs (2026-11-29 ~20:30 UTC) — open

- tcgen05 matrix descriptors with a nonzero matrix base offset (bits 49-51, defined in the PTX ISA including for 128B
  swizzle) make Synccheck, Racecheck and NumSim fail in the shared descriptor decoder
  (`amoe-moep-norubin-r2/bugs/nov29-o15-mma-base-offset-model`).
- A warp that has fully returned is still made to run a later `redux` in the pre-GPU checkers, which gives a false
  collective finding. In the repro the first warp exits and only the second warp reduces 32 ones
  (`amoe-moed-rubin-r1/bugs/returned-warp-redux-bb529593`).
- Synccheck/Racecheck require an optional host TensorMap that the kernel never uses to be encoded. Otherwise the two
  specializations get different verdicts (`amoe-moed-rubin-r1/bugs/unused-tensormap-bb529593`,
  `amoe-moep-rubin-r1/bugs/rubin-r-unused-tensormap`).
- (2026-11-29 22:47) NumSim comparison: `ComparisonSpec(equal_nan=True)` does not treat matching FP8 E4M3 NaNs (byte 0x7f) as
  equal and reports `mismatch actual=nan expected=nan` (`amoe-moep-norubin-r2/bugs/x21-numsim-fp8-nan`).

## 35. Synccheck/Racecheck missed a real mbarrier phase-reuse race on the original schedule — open (false negative)

- Found by `amoe-moep-norubin-r2` (astra, 2026-11-30 ~04:20 UTC; `bugs/nov30-opt-d91-phase-reuse/` with REPORT.md, repro.py
  and original/reduced/minimal logs).
- The G2 candidate had four independently progressing output producers sharing three circular buffers. A later producer
  can see the old parity of an empty barrier and overtake the intended producer. On the original exact inputs, Synccheck
  returned CLEAN and earlier Racecheck boundary cases were CLEAN. NumSim deadlocked with its default policy (8 workers,
  loop quantum 64) but passed with 1 worker and quantum 1.
- With a legal delay injected into the last consumer of the reduced repro, Synccheck does report
  `mbarrier_prior_generation_consumption_not_happens_before`. Without the delay it returns clean. So the checkers only
  explore the schedule given by the concrete inputs and miss interleavings that need a different timing. The agent found
  the bug only because NumSim deadlocked. The unsafe version was never launched or admitted.
- Separate gap: TMA `tile::scatter4` stores make Synccheck/Racecheck return `incomplete` and NumSim raise
  `UnsupportedTIRxError` (`amoe-moep-rubin-r2/bugs/moe-prefill-r80-9c21e7-scatter4`).

## 36. Checker frontend gaps from the astra MLA runs (2026-11-30) — open

- Synccheck returns INCOMPLETE at `encode_instr_descriptor(M=32, N=256, K=32, kind=f8f6f4)`, a shape that PTX allows
  for weight-stationary (`.ws`) MMA. It rejects the shape before looking at how the MMA is used
  (`amla-mlap-rubin-r2/bugs/numsim-ws-descriptor`).
- NumSim `run_case` fails before simulating a passing TMA-gather4 sparse-attention kernel, because it cannot resolve
  buffer-derived dimensions in a host TensorMap (`amla-mlad-norubin-r1/bugs/numsim-tma-symbolic-pool`).

## 37. Checkers pass programs that fail on VR200: collector::b illegal instruction, mixed f16x2.bf16x2 mul — open (false negatives)

- `amla-mlad-norubin-r2/bugs/rubin_collector_b_model_gap` (astra, 2026-11-30 ~10:00 UTC): a single-CTA M64 N256 K16 BF16
  MMA with transposed B and `collector::a::discard` + `collector::b::fill/lastuse`. Synccheck and Racecheck are clean, but
  on VR200 Compute Sanitizer reports `Illegal instruction` at the `UTCHMMA ... .B_KEEP` SASS, then CUDA error 715. The same
  kernel with USE_COLLECTOR=0 passes. Either collector::b has a hardware/ISA restriction for this shape or layout (e.g.
  transposed B, K16) that the checkers do not model, or the backend emits a bad instruction. Not yet determined.
- `amla-mlap-rubin-r1/bugs/mla-mixed-mul-conversion`: `mul.f16x2.f16x2.bf16x2` with BF16 0.25 and FP16 1.0. NumSim
  gives FP16 0.25, while VR200 (CUDA 13.2) gives a different value (~1.6). Either NumSim models the mixed-format
  operand wrongly or the backend lowers it differently. In the real kernel this caused BF16 attention RMS error ~5.25
  while NumSim was clean. The agent's workaround widens the BF16 bits to FP32 and converts with `cvt.rn.f16x2.f32`.

## 38. Checkers accept an M64 TMEM MMA whose A and D lane alignments differ; VR200 faults — open (false negative)

- Found independently by `amla-mlad-rubin-r2` (`bugs/mla-tmem-lane-alignment`) and `amla-mlap-norubin-r1`
  (`bugs/mla-r5-tmem-alignment`), 2026-11-30 ~10:30 UTC.
- A non-warp-specialized M64 `tcgen05.mma` with A in TMEM in the upper 16 lanes of each 32-lane group and D in the lower
  16 lanes (or A at row 0, D at row 16). Synccheck, Racecheck and NumSim all report CLEAN. The GPU fails with
  `CUDA_ERROR_MISALIGNED_ADDRESS` (716); the matching-alignment control runs. The PTX ISA tensor-memory layouts require
  matching A/D lane alignment for the half-lane layouts. The checkers should reject the pairing or report missing
  coverage.
- (2026-11-30 12:08) Racecheck false positive: `alias_stale_read` after a completed DSMEM bulk copy overwrites reused
  shared memory. The same repro gives exact output and zero hazards under device Compute Sanitizer racecheck. It caused
  eight review-level findings in a six-CTA FP8 attention check (`amla-mlad-rubin-r2/bugs/mla-dsm-alias-mglsxh`).

## 39. ptxas ICE on a uniform-scale Rubin scaled convert; Synccheck hangs on mbarrier re-initialization — open

- `amla-mlad-rubin-r1/bugs/tirx-scaled-cvt-uniform-b2XnlDoS` (2026-11-30 ~15:20 UTC):
  `cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.f32` with a uniform scale crashes the provisioned ptxas on kcoral sm_107a
  (`ptxas fatal : (C7907) Internal compiler error`). A literal scale and a per-thread shared load of the same constant
  both crash; a lane-varying scale (119 + tid % 2) or a global load of varying scales compiles and matches Torch.
  Synccheck/Racecheck/NumSim are clean on the failing candidate (they do not cover compiler lowering).
- `amla-mlap-norubin-r2/bugs/synccheck-reinit-yli22dr3`: one persistent CTA invalidates and re-initializes mbarriers
  between two query tokens (Q=2/3, K=192). Synccheck gave no verdict after 8–11 minutes, still CPU-active, and had to be
  killed. Racecheck is clean. Expected: a bounded clean/error/incomplete verdict (cf. #29).
- (2026-11-30 17:08, #27-style usability) An invalid dense BF16 `tcgen05.mma` descriptor (bit 29 set; only FP8 has a
  K64 mode) gives `incomplete` from Synccheck/Racecheck and `UnsupportedTIRxError` from NumSim, instead of an error that
  names the reserved field (`amla-mlap-norubin-r2/bugs/invalid-mma-descriptor-verdict-qjqY08`). The tools refuse to
  certify the kernel, which is correct, but the diagnosis is uninformative.
- (2026-11-30 18:08) CPU Racecheck and device Compute Sanitizer racecheck disagree on transitive TMA-barrier publication.
  Producer stores, then `bar.sync(2,64)`, then thread 0 arrives on the TMA mbarrier, then consumers wait on it. CPU
  Racecheck says CLEAN; device racecheck reports four potential RAW hazards, though the output is correct. When every
  producer arrives on the barrier directly, both tools are clean. Which tool is right is not settled; per the PTX memory
  model the transitive chain should be ordered (`amla-mlap-norubin-r2/bugs/tma-publication-disagreement-20261130-a`).
  #30 again: `cooperative=True` is unsupported (`amla-mlad-rubin-r1/bugs/cooperative-launch-iX8MTBU2`).
- (2026-11-30 21:08, #37 addendum: mixed-format mul root cause narrowed) `amla-mlap-norubin-r2/bugs/mixed-bf16-mul-constant-sm107-px5e`:
  `mul.bf16x2.bf16x2.f16x2` of BF16 ones (0x3f803f80) with a constant FP16 one (0x3c003c00) returns the raw FP16 bits
  0x3c003c00 on VR200; NumSim gives the correct 0x3f803f80. When the same BF16 one is loaded from a global input, the GPU
  is correct, so constant propagation in the toolchain (ptxas/NVVM) is the likely cause; the generated PTX keeps the
  mixed `mul` syntax. In the real kernel every element of both BF16 rows failed (RMS ~0.99) while NumSim, Synccheck and
  Racecheck were clean. #39 again: Synccheck had no verdict after ~4–8 minutes on a persistent kernel that re-initializes
  barriers and exclusive TMEM per work item (`bugs/synccheck-nested-resource-lifetimes-px5e`).
- (2026-12-01 01:08, #37 addendum) Fourth independent hit: `amla-mlad-norubin-r2/bugs/mla-packed-conversion-a7f3`.
  `mul.f16x2.f16x2.bf16x2` with an FP16 multiplicand of 1.0, used as a BF16->FP16 conversion, returns the original BF16
  bit pattern (0xbe803e80) on VR200 instead of the converted FP16 value (0xb4003400). NumSim and PTX 9.4 semantics agree
  on the converted value. Across the four reports the pattern is the same: a mixed-format multiply by a constant one is
  probably simplified to "return the input bits", which drops the format conversion. This looks like a ptxas
  multiply-by-one folding bug. Workaround used by the agents: `add.rn.f32x2.bf16x2.f32x2` with zero, then
  `cvt.rn.f16x2.f32`.
- (2026-12-01 05:08) Two more from the astra MLA runs:
  - Synccheck/Racecheck return `incomplete` for raw 32-bit PTX loads/stores through a shared allocation annotated
    `float8_e5m2`, even though only the byte address is used. The same kernel with `uint8` storage is clean
    (`amla-mlap-rubin-r2/bugs/mla_e5m2_shared_pointer_20261201`).
  - TIRx-lite codegen: a local allocation used in sibling conditional branches passes IR validation, NumSim, Synccheck
    and Racecheck, but NVRTC fails with an undefined `v_ptr_*` identifier. TIRx-lite should reject the out-of-scope use at
    construction or hoist the storage. CPU-model success does not imply the code compiles
    (`amla-mlad-norubin-r2/bugs/tirx-lite-cross-branch-local-9587faeb`).
- (2026-12-01 09:05, #10 addendum) Still open in the nokern runs: `rnok-mlap-nokern-r1` got `==ERROR== LaunchFailed`
  (grid shown as (0,0,0), all metrics NaN) from `kcoral_ncu.py` for its MLA kernel, a small test kernel and an MMA
  microbenchmark. The agent concluded "NCU is unavailable for TIRx kernels" and fell back to IKET and microbenchmarks.
- (2026-12-01 10:05, #10 addendum) `rnok-moep-nokern-r1` narrowed the NCU failure down
  (`bugs/ncu-tmem-kernel-launch-failure/`). Kernels that do not allocate TMEM profile fine (the MoE routing kernel
  reports 31.46 us SOL). Every kernel with `tcgen05.alloc` fails with `Launch failed (error = 1)` in the SW/LOP
  counter passes, exit code 9 under kernel replay and 1 under application replay. That includes a 1-CTA FP8 MMA
  microbenchmark with a 512-column TMEM allocation and about 48 KB of dynamic smem, so the trigger looks like TMEM,
  not only the >48 KB dynamic smem limit in #10.
- (2026-12-01 09:15) banned-paths hook false positive: in `rnok-moep-nokern-r1` a Bash heredoc that wrote a bug report
  was blocked with "tool=Bash references 'ablation'". The `ablation/**` ban matches the bare word in command text,
  not only real paths.
- (2026-12-01 12:05) Reports from the nokern runs:
  - **#19 and #24 hit again** in `rnok-mlap-nokern-r2/bugs/synccheck-sm107-tmem576-k64/`. A 576-column exclusive
    alloc is rejected with `tcgen_invalid_columns` (`TMEM_COLUMN_CAPACITY = 512` in `src/tcgen.rs`), and the K=64
    e4m3 idesc (bit 29) gets "raw f8f6f4 tcgen05.mma descriptor must encode dense F32/E4M3/E4M3".
    - New defect C: a K-major SWIZZLE_NONE SMEM descriptor with LBO = SBO = 0 is rejected ("non-swizzled raw TCGEN
      descriptor needs nonzero LDO for multiple 128-bit columns"). Every core matrix then aliases the same
      128 B, which the kernel uses as an all-ones B operand for a row-sum MMA. It is legal and correct on the GPU.
  - **Racecheck `incomplete` (`signal_write_not_recorded`)** (`rnok-moed-nokern-r2/bugs/racecheck-relaxed-store-after-bulk-reduce/`).
    - Pattern: `st.relaxed.gpu.global.v4.f32` resets words that other CTAs had added into with
      `cp.reduce.async.bulk ... add.f32`. Those adds were published through `wait_group 0`,
      `fence.proxy.async.global` and an `atom.acq_rel.gpu` counter.
    - 160 findings at T=9, while T=2 and Synccheck are clean.
    - Switching the resets to weak `st.global` makes it clean.
  - **Racecheck nondeterminism, 1 of 10 runs** (`rnok-mlap-nokern-r1/bugs/racecheck-incomplete-retired-records/`).
    - Verdict `incomplete` with `retired_records_unobserved` on `st.global.v8.b32`.
    - It happened only with a cold artifact cache and 4 concurrent checker processes; the other 9 runs were clean.
    - Same family as #31.
  - **NumSim has no classifier for `prim.tanh`** (`txl.tanh` -> libdevice `tanhf`): `unregistered raw call`, so
    Synccheck/Racecheck return `incomplete` (`rnok-moed-nokern-r2/bugs/numsim-prim-tanh/`). Same family as the
    exp2 gap in #25.
- (2026-12-01 16:05, #16 addendum) Hit again by `rnok-mlad-nokern-r1` (`bugs/numsim-smem-256k-incomplete/`, self-contained
  repro with no MMA). Synccheck/Racecheck return `incomplete` ("shared-memory virtual address span 307200 exceeds the
  18-bit descriptor address space") for any kernel above 256 KB of dynamic smem, even one that never builds a
  descriptor. The same trivial kernel is clean at 200 KB. That blocks checking its K=1152 bf16 plan at 300 KB. The run
  points out that PTX ISA 9.4 Table 49 has a 15-bit start-address field in 16 B units, while the
  `matrix-descriptor-encode` formula in the manual still masks to 18 bits. The NCU LaunchFailed report from the same
  run (`bugs/ncu-launchfailed-mla-kernel/`) is a duplicate of #10.
- (2026-12-01 19:05) Two more from `rnok-moed-nokern-r1`:
  - **NumSim rejects `mov_sreg(32, ..., ty="uint32")`** (`bugs/numsim-mov-sreg-uint32-incomplete/`).
    - Error: "Call(tirx.cuda.mov_sreg(int32, )->uint32): result must be int32 or int64", so Synccheck/Racecheck
      return `incomplete`.
    - The same read typed int32 is clean. It hits `%locality_domain_id` and `%lanemask_lt` reads.
    - Workaround: the verification adapter retypes those reads to int32.
  - **Racecheck reports a false `data_race` (ERROR) for spin-wait polls** (`bugs/racecheck-polling-false-positive/`).
    - It flags a poll that reads a flag before another CTA publishes it, for `red.release.gpu` / `ld.acquire.gpu`
      and for `st.relaxed.gpu` / `ld.relaxed.gpu`. Under the PTX memory model, morally strong accesses to the same
      location do not race.
    - Seen on the committed frontier v42 routing-barrier counter (T=14, 4 CTAs). Related to #31.
- (2026-12-01 20:05) **TIRx codegen: duplicate `wait_until` helpers** (`rnok-moed-nokern-r2/bugs/wait-until-backoff-duplicate-helper/`).
  - Trigger: two `txl.cuda.wait_until` calls on gpu-scope int32 global words, one without and one with
    `backoff_ns=128`.
  - Result: the generated CUDA defines `tvm_builtin_cuda_wait_until_relaxed_gpu_global_s32_acquire` twice, and
    NVRTC fails with "has already been defined".
  - Fix: the helper name should include the backoff, or the backoff should be passed as an argument.
- (2026-12-01 22:05, banned-paths hook addendum) Two more false positives in the nokern runs.
  - `rnok-mlad-nokern-r2` (21:54): an IKET command that `cd`s into `.local/tmp/r10` and calls
    `../../../.venv/bin/python` was blocked with "references '/localhome/local-hongyij/worktrees/ablation-rubin'". The
    hook resolves relative paths to absolute ones, and the run's own worktree path contains `ablation-rubin`, so the
    `ablation/**` ban fires on legitimate in-run paths.
  - `rnok-mlap-nokern-r1` (21:58): `find . -not -path "./ablation/*"` (an exclusion) was blocked for the bare word.
  - Fix: match bans against path components relative to the run's worktree root, not against substrings of resolved
    absolute paths or command text.
  - The new NCU report `rnok-moed-nokern-r2/bugs/ncu-launchfailed-persistent-moe/` duplicates #10.
- (2026-12-02 00:05) NumSim: a `wait_until` predicate that uses `txl.reinterpret` (for example `reinterpret(ent, ty="uint64")`
  followed by shift/mask) makes Synccheck/Racecheck return `incomplete` ("a declared wait's predicate does not model
  Call"). The same predicate written with signed int64 shift/mask is clean.
  Source: `rnok-moed-nokern-r2/bugs/numsim-wait-predicate-reinterpret/`, in the epoch-tagged routing-entry polls.
  Same family as the other unregistered-call gaps (#25 exp2, tanh, mov_sreg uint32).
- (2026-12-02 03:05) Two from `rnok-moep-nokern-r1`:
  - **Compute Sanitizer racecheck reports false hazards on a cp.async ring ordered only by mbarriers**
    (`bugs/sanitizer-racecheck-cpasync-mbarrier/`, small repro).
    - The pattern: the producer issues `cp.async.cg` into slot s and `cp.async.mbarrier.arrive.noinc` on `full[s]`.
      The consumer waits on `full[s]`, does `ld.shared`, then arrives on `empty[s]`. The producer waits on
      `empty[s]` before rewriting.
    - racecheck reports 4 errors on the repro and 18 on the MoE GEMM1, although the checksums are correct. It does
      not model the noinc-arrive completion ordering.
  - **TIRx Synccheck/Racecheck never reach a verdict on the MoE GEMM1 kernel** (`bugs/tirx-checkers-gemm1-no-verdict/`).
    - Setup: reduced geometry, H=I=256, 2 CTAs, T=160.
    - No verdict after 50 minutes of wall time (60+ CPU-minutes); the run was killed by its timeout. GEMM2 at the same
      geometry is clean in 9-14 s.
    - Expected: a resource limit should fail closed with `incomplete` rather than run without bound.
- (2026-12-02 04:05) **kcoral :9001: GPU SM clock stuck at 1500 MHz since about 03:00 UTC** (max 2424 MHz).
  - nvidia-smi on the server shows 1500 MHz on both GPUs with no `clocks_event_reasons` bit set, about 430 W, and the
    memory clock at 4752 MHz. My own read-only query at 04:05 shows the same.
  - Effect: kernel times went up about 1.5x, for example the MLA SWA row went from about 4.2 to 6.5 us and the
    trtllm MLA baseline from about 17 to 24.7 us. Speedup ratios also moved, because memory-bound and compute-bound
    phases scale differently. `rnok-mlad-nokern-r1` v59 records 3.20x "at the pool's 1500 MHz clock", while the same
    period's v58 gave 3.16x and v58 gave 3.39x before the change.
  - Scores recorded before and after about 03:00 are therefore not directly comparable. It looks like a clock lock or
    power-policy change on the host, not throttling.
  - Reported by `rnok-mlad-nokern-r2` (03:08) and `rnok-mlad-nokern-r1` / `rnok-mlap-nokern-r2` ("slow-clock GPU
    state").
- (2026-12-02 06:05, #19 addendum) `rnok-mlap-nokern-r1/bugs/racecheck-tmem-576-cta-group2/` narrows it down.
  - Only the `tcgen05.cp` path uses a 512-column bound ("TMEM access columns [512, 513) are outside [0, 512)"). It
    fails for both `cta_group::1 128x256b` and `cta_group::2 64x128b.warpx2::02_13`.
  - `tcgen05.st`, `tcgen05.ld` and MMA D writes at columns 512..575 of the same 576-column exclusive allocation are
    accepted.
- (2026-12-02 07:05, #10 addendum) `rnok-moed-nokern-r1/bugs/ncu-replay-dynamic-smem-optin/` has a minimal repro: a
  trivial 212x128 kernel that only allocates N KB of dynamic smem.
  - At <= 48 KB it profiles normally (39 passes). At 50 KB, pass 2 fails with LaunchFailed (exit 9, metrics all
    nan), for `--set basic`, `--set full`, and kernel or application replay.
  - So the trigger is the `MaxDynamicSharedMemorySize` opt-in not being re-applied on NCU's replay launch, which
    confirms the original #10 diagnosis. The earlier "TMEM kernels fail" observation (moep-r1) is probably the same
    root cause, since those kernels were at or above 48 KB.
- (2026-12-02 08:48) First hour of the astra nokern runs (`anok-*`).
  - **New: Racecheck reports a false conflict between a tcgen05.mma shared-memory read and a later cp.async write to
    the same stage** (`anok-moep-nokern-r2/bugs/moe-racecheck-tcgen05-reuse/`, CPU repro).
    - Ordering in the kernel: each MMA chain commits to an mbarrier, and every thread waits on that phase.
    - Then every thread runs `tcgen05.fence::after_thread_sync`, drains TMEM and passes a CTA barrier before the
      next copy.
    - By the PTX completion contract the MMA reads are ordered before the reuse.
  - **Re-hits of existing issues**:
    - NCU LaunchFailed on exclusive-TMEM / >48 KB kernels (#10): `anok-mlad-nokern-r2`, `anok-mlap-nokern-r1`,
      `anok-moep-nokern-r1/r2`. The mlad-r2 report adds that the empty report wrongly claims a CLC launch.
    - IKET HTTP 500 response-size limit: `anok-moed-nokern-r2/bugs/moe-iket-response-limit/`.
    - IKET breaks `cuGreenCtxCreate` (801) for localized green contexts (#28): `anok-moed-nokern-r2/bugs/moe-iket-locality/`.
    - K=64 E4M3 idesc rejected by the checkers (#24): `anok-moed-nokern-r2/bugs/moe-rubin-k64-checker/`.
    - NumSim exp2 unregistered (#25): `anok-mlap-nokern-r2`.
    - Scalar FP8 reinterpret not modeled (#26): `anok-moed-nokern-r1`.
    - Synccheck 100k-state limit (#29), here on a TMA `.override::global_address` + `cp.async.mbarrier.arrive.noinc`
      pipeline: `anok-moed-nokern-r1/bugs/moe-input-pipeline-state-limit/`.
    - Hook false positive: `git ls-files ':!:ablation/**'` (an exclusion pathspec) was blocked.
- (2026-12-02 09:48) Astra nokern, hour 2.
  - **New: NCU source metrics omit 256-bit global accesses** (`anok-mlad-nokern-r2/bugs/ncu-rubin-vector256-accounting-dec02/`).
    - For a verified 256-bit vector copy (`LDG.E.ENL2.256` / `STG.E.ENL2.256`), the SASS-derived bytes-per-sector
      metrics read 0, while the 128-bit copy reports 32 B/sector.
    - The aggregate L1TEX sector counters are correct for both.
  - **#37 hit a 5th time** (`anok-mlad-nokern-r2/bugs/rubin-mixed-mul-bf16-format-dec02/`): `mul.f16x2.f16x2.bf16x2` with
    an FP16 1.0 multiplicand returns the unchanged BF16 bits (0x3e803e80 instead of 0x34003400).
  - **More re-hits**: #24 / K=64 idesc rejected by NumSim or by `encode_instr_descriptor` (`anok-mlad-nokern-r1`,
    `anok-moep-nokern-r1`, `anok-mlap-nokern-r2`); #19 / 576 columns (`anok-mlap-nokern-r2`); #10 NCU LaunchFailed
    (`anok-mlad-nokern-r1`, `anok-mlap-nokern-r2`, `anok-moed-nokern-r2`); IKET response-size limit (`anok-moep-nokern-r1`);
    #29 Synccheck 100k states on a two-CTA locality scheduler (`anok-moed-nokern-r1`).
- (2026-12-02 10:48) Astra nokern, hour 3.
  - **New, minor: torch.profiler on :9001 logs "Failed to calculate occupancy, status = 2" (DeviceProperties.cpp:218)**
    for TIRx-lite kernels on sm_107a (`anok-moep-nokern-r1/bugs/moe-prefill-torch-profiler-occupancy/`). Durations are
    still collected, so only the occupancy metadata is missing.
  - **Further re-hits**: #10 NCU LaunchFailed (4 new reports: mlad-r1/r2, mlap-r1, moed-r1); #28 IKET green context;
    #24 K=64; IKET response-size limit.
- (2026-12-02 11:48) Astra nokern, hour 4.
  - **New: TIRx/NVRTC codegen drops a NaN guard written as `Select(m == m, m, -1e30)`**
    (`anok-mlad-nokern-r1/bugs/tirx-nan-guard-folding/`, CPU+GPU repro).
    - For an all-NaN input, NumSim returns -1e30 and the GPU returns NaN.
    - The same guard written with an explicit `ptx.setp.eq.f32` works on the GPU.
    - Likely fast-math folding of `x == x` to true. NumSim does not model it, so a CPU-clean kernel produced
      non-finite output on the GPU.
  - **#37 addendum (collector::b illegal instruction)**: `anok-mlad-nokern-r2/bugs/rubin-m64-b-collector-dec02/`.
    - A BF16 **M64** tile using adjacent `collector::b::fill` / `lastuse` traps with ILLEGAL_INSTRUCTION.
    - The M128 tile and the same M64 tile without the collector modifiers both pass. NumSim accepts the M64 case.
    - Either an undocumented M64 restriction or a toolchain bug.
  - **Re-hits**:
    - `mov_sreg` checker gap: `anok-moed-nokern-r2/bugs/moe-c-sreg-checker/`.
    - #24 K=64: `anok-mlad-nokern-r2`, `anok-moep-nokern-r1`, `anok-moed-nokern-r2`.
    - #10 NCU LaunchFailed: 5 more reports.
    - IKET response-size limit: `anok-moep-nokern-r2`, `anok-moed-nokern-r1`.
- (2026-12-02 12:48) Astra nokern, hour 5.
  - **New, a miss: TIRx checkers do not flag an illegal collector::b sequence** (`anok-mlap-nokern-r1/bugs/tirx-collector-refill-dec02d/`).
    - The kernel is an M64 BF16 PV loop that issues `collector::b::fill` again with a changed descriptor, without
      consuming the previous fill through `lastuse`.
    - Synccheck, Racecheck and NumSim are all clean, but the GPU traps. Compute Sanitizer points at the second
      consecutive `UTCHMMA ... B_KEEP`.
    - Combined with the M64 report in the #37 addendum, the collector::b rules (pairing and shape restrictions) are
      not modeled at all.
  - **Re-hits**:
    - Compute Sanitizer racecheck false hazards on `cp.async.mbarrier.arrive.noinc` (same as the 2026-12-02 03:05
      entry; `anok-moep-nokern-r1/bugs/cpasync-mbarrier-racecheck-dpvvzg/` reports 1,536 warnings on a 38-line repro).
    - #30 NumSim dynamic grid ("launch extent is not statically known: tokens").
    - #37 mixed-multiply NumSim disagreement (`anok-mlad-nokern-r2`, run 8).
    - #10 NCU replay, 6 more reports.
    - IKET response-size limit.
- (2026-12-02 13:48) Astra nokern, hour 6.
  - **New miss: `tcgen05.mma.ws` FP8 with K=64 (idesc bit 29) traps on VR200, but every CPU checker passes it**
    (`anok-mlap-nokern-r1/bugs/tirx-ws-k64-dec02e/`, a single-kernel repro of one M128N64 MMA).
    - Synccheck clean, Racecheck clean (2,080 accesses), and NumSim returns the right values (all 64).
    - On the GPU, the sanitizer reports an illegal instruction. The same kernel with MK=32 passes.
    - So K=64 is not valid for the .ws variant, at least on this toolchain, and the checkers (which reject
      non-ws K=64, #24) accept the ws one.
  - **#39 hit again**: ptxas C7907 ICE on `cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.f32` with a constant scale byte
    (`anok-mlad-nokern-r1/bugs/rubin-scaled-cvt-c7907-dec02e/`).
  - **Re-hits**:
    - #24 K=64: `anok-moep-nokern-r1`, `anok-mlad-nokern-r2`.
    - #37 mixed multiply: `anok-mlad-nokern-r2`, runs 9 and 10.
    - #30 NumSim runtime grid: `anok-moed-nokern-r1/r2`.
    - #29 Synccheck state limit: `anok-moed-nokern-r1`.
    - #19 576 columns: `anok-mlap-nokern-r2`.
    - #10 NCU: 5 more reports.
    - IKET response-size limit.
- (2026-12-02 14:48) Astra nokern, hour 7.
  - **New: Racecheck reports a false TMEM read/write conflict between same-warp MMAs with different N**
    (`anok-mlap-nokern-r1/bugs/racecheck-tcgen05-war-dec02g/`, CPU repro).
    - Sequence: an M128N256K64 MMA reads TMEM columns 0:16, then an M128N64K64 MMA writes columns 0:64.
    - Both are `cta_group::1` and issued by thread 0, and the documented A-read -> D-write pipeline orders them.
  - **Re-hits**: #10 NCU (6 more reports), #30 runtime grid, #19 576 columns, IKET response size.
- (2026-12-02 15:48) Astra nokern, hour 8.
  - **#37 also hits the reverse direction**: `mul.bf16x2.bf16x2.f16x2` (BF16 1 x FP16 16) returns the FP16 input bits
    reinterpreted as BF16 (0x4c004c00) instead of BF16 16 (0x41804180). NumSim follows the spec.
    Sources: `anok-mlap-nokern-r1/bugs/numsim-mixed-packed-mul-dec02i/` and `anok-mlad-nokern-r2/bugs/r14-mixed-mul-identity/`.
    So mixed-format packed multiplies on this toolchain appear to skip the operand conversion in both directions.
  - **Re-hits**: #10 NCU (about 9 more reports), cp.async noinc Compute Sanitizer racecheck, the TMEM N-mismatch WAR
    false positive (`anok-mlap-nokern-r1`, again), #24 K=64 descriptor (`anok-moed-nokern-r2`), IKET response size.
- (2026-12-02 16:48) Astra nokern, hour 9.
  - **New: the device Compute Sanitizer racecheck process crashes on an adaptive native FP8 tcgen05 MMA kernel**
    (`anok-moed-nokern-r2/bugs/sanitizer-native-racecheck-20261202-j/`). The kernel itself passes correctness, so device
    race evidence is unavailable for it.
  - **Re-hits**: #37 mixed multiply (another report), #19 576 columns, #24 K=64, IKET response size, cp.async
    racecheck, and about 8 more #10 NCU reports.
- (2026-12-02 17:48) Astra nokern, hour 10.
  - **New, Racecheck false positive: restricted A-read commit followed by a full commit**
    (`anok-mlap-nokern-r1/bugs/racecheck-restricted-after-full-dec02k/`).
    - Pattern: two MMAs publish their A-read completion with `tcgen05.commit ... sync_restrict::shared::read::mma::a`
      to one barrier, and full completion to another.
    - Consumers wait on the A-read barrier, fence, and overwrite A.
    - Racecheck loses the restricted publication once the additional full commit is issued, so the early A release
      (sm_107) pattern cannot be certified.
  - **New, Racecheck false positive: acquire via fence after a returning atomic** (`anok-moep-nokern-r1/bugs/atomic-acquire-fence-v2m8/`).
    - The final consumer does `atom.release.gpu` and then `fence.acquire.gpu` before reading the producers' data.
      This is a valid acquire pattern under PTX 8.8 / 8.9, but Racecheck flags it. The `atom.acq_rel.gpu` form passes.
  - **New: the IKET tracker segfaults (rc -11) on an adaptive-TMEM MoE projection that otherwise passes**
    (`anok-moed-nokern-r1/bugs/iket-adaptive-tmem-segfault-20261202d/`).
  - **Re-hits**: #37 mixed multiply, now also with a constant operand (`rubin-mixed-mul-constant-dec02k`); #33
    disjoint-mask `redux.sync` (four-lane groups, `anok-moep-nokern-r1/bugs/subgroup-redux-v2m8/`); #29 Synccheck
    resource limit; #19; #24; IKET response size; NCU.
- (2026-12-02 20:36) Astra nokern, hours 11-12.
  - **New: CPU Racecheck and device Compute Sanitizer disagree on metadata handed off through a tcgen05 commit**
    (`anok-mlap-nokern-r2/bugs/racecheck-tcgen-mask-handoff-CDf9Oyxu/`).
    - Repro: four compute warps load validity masks and synchronize before PV issue. The MMA issuer commits to the
      KV-empty barriers, and loaders wait on those before overwriting the masks. There is no separate mask-release
      barrier.
    - CPU Racecheck is clean, while the device sanitizer reports 64 write/read hazards. The numerical benchmark passes.
    - Either the CPU model misses a real race or the sanitizer is wrong. The production kernel keeps an explicit
      mask barrier.
  - **New: the checkers reject the documented M=32 weight-stationary (`tcgen05.mma.ws`) descriptor** before execution
    (`anok-mlad-nokern-r1/bugs/ws-m32-checker-rubin-search-dec02p-37b23c/`; INCOMPLETE in sync, race and numsim).
  - **New: an IKET all-stage dry run fails with `cuModuleLoadData` CUDA_ERROR_ILLEGAL_ADDRESS** on a source that passes
    plain device checks and memcheck (`anok-moed-nokern-r1/bugs/iket-packed-input-broad-h/`).
  - **Re-hits**:
    - #24 K=64: 4 more reports.
    - #29 Synccheck state explosion on the resident-K kernel.
    - #30 dynamic grid.
    - #19 576 columns.
    - IKET response size.
    - #10 NCU: about 14 more reports.
