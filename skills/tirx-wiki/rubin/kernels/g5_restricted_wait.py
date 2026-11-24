"""G5 sync latency: PTX 9.5 restricted bulk wait and alias read-release fence.

Case family 1 -- double-buffered in-place streaming epilogue
(``cp.async.bulk.wait_group.sync_restrict::proxy::async``).
Pattern: a streaming / elementwise-epilogue kernel keeps two smem tiles. Tile t
is bulk-loaded into buf[t%2], transformed in place by the threads, and
bulk-stored back to global. The next load into the same buffer (tile t+2) is
an async-proxy *write*, so the only thing it must wait for is that the async
store of tile t has finished reading the buffer. A plain
``cp.async.bulk.wait_group{.read}`` also orders the completed accesses before
later generic-proxy accesses; the PTX 9.5 restricted form only orders them
before later async-proxy accesses, which is exactly what the reload needs and
is allowed to be cheaper. Lane 0 issues: store t; restricted wait 1 (stores
<= t-1 complete); load t+1 into the other buffer.

Negative controls: ``..._neg_no_wait`` (reload issued without any wait:
store t-1 may still be reading buf) and ``..._neg_restricted_then_generic``
(the restricted wait followed by a *generic* clear of the buffer, which the
restricted wait does not order).

Case family 2 -- split-K workspace hand-off with
``fence.alias.sync_restrict::read.release.sys``.
Pattern: a producer CTA writes partial sums into a global workspace slot that
a consumer CTA reduces; after reading the slot the consumer only needs to
release its *reads* so the producer may overwrite the slot with the next
partial. The read-release alias fence is the cheap form of that release.
"""

import numpy as np

from kernels.case import RubinCase, from_source

TILE = 128  # fp32 elements (512 B)
TILES = 6
GRID = 2
RESTRICTED = "cp.async.bulk.wait_group.sync_restrict::proxy::async"


def _epilogue_kernel(mode: str = "restricted"):
    wait = {
        "restricted": f'T.ptx["{RESTRICTED}"](1)',
        "plain_read": "T.ptx.cp.async_.bulk.wait_group.read(1)",
        "no_wait": "T.evaluate(0)",
        "restricted_then_generic": f'T.ptx["{RESTRICTED}"](1)',
    }[mode]
    generic_clear = ""
    if mode == "restricted_then_generic":
        # Clear the buffer that the next load will fill (generic write after
        # the restricted wait: not ordered after store t-1's reads).
        generic_clear = f"""
                for j in T.serial({TILE}):
                    buf[1 - s, j] = T.float32(0)"""
    return from_source(f"""
@T.function
def stream_epilogue(x: T.Tensor(({GRID * TILES * TILE},), "float32"),
                    y: T.Tensor(({GRID * TILES * TILE},), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={GRID}, block=32))
    cta = T.cuda.block_idx("x")
    lane = T.cuda.lane_id()
    buf = T.alloc_shared((2, {TILE}), "float32", align=128)
    full = T.alloc_shared((2,), "uint64", align=8)
    base = cta * {TILES * TILE}
    if lane == 0:
        T.ptx.mbarrier.init.shared.b64(full.ptr_to([0]), 1)
        T.ptx.mbarrier.init.shared.b64(full.ptr_to([1]), 1)
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.warp_sync()
    if lane == 0:
        T.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([0]), {TILE * 4})
        T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
            buf.ptr_to([0, 0]), x.ptr_to([base]), T.uint32({TILE * 4}), full.ptr_to([0]))
    for t in T.serial({TILES}):
        s = t % 2
        T.cuda.mbarrier_wait(full.ptr_to([s]), (t // 2) % 2)
        for j in T.serial({TILE // 32}):
            buf[s, j * 32 + lane] = buf[s, j * 32 + lane] * T.float32(2) + T.float32(1)
        T.ptx.fence.proxy.async_.shared__cta()
        T.cuda.warp_sync()
        if lane == 0:
            T.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                y.ptr_to([base + t * {TILE}]), buf.ptr_to([s, 0]), T.uint32({TILE * 4}))
            T.ptx.cp.async_.bulk.commit_group()
            if t + 1 < {TILES}:
                {wait}{generic_clear}
                T.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([1 - s]), {TILE * 4})
                T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"](
                    buf.ptr_to([1 - s, 0]), x.ptr_to([base + (t + 1) * {TILE}]), T.uint32({TILE * 4}),
                    full.ptr_to([1 - s]))
        T.cuda.warp_sync()
    if lane == 0:
        T.ptx.cp.async_.bulk.wait_group(0)
""")


def _epilogue_inputs():
    rng = np.random.default_rng(5)
    return {
        "x": rng.standard_normal(GRID * TILES * TILE).astype(np.float32),
        "y": np.zeros(GRID * TILES * TILE, np.float32),
    }


def _epilogue_ref(inputs):
    x = inputs["x"]
    return {"y": (x * np.float32(2) + np.float32(1)).astype(np.float32)}


# --- split-K workspace hand-off with the alias read-release fence -----------

ROUNDS, WS = 3, 32
ALIAS = "fence.alias.sync_restrict::read.release.sys"


def _handoff_kernel(fence: bool = True, asm_load: bool = True):
    release = f'T.ptx["{ALIAS}"]()' if fence else "T.evaluate(0)"
    # TIRx declares every buffer parameter ``__restrict__``; a plain ``ws[lane]``
    # read is then hoisted out of the round loop by NVVM (PTX loads ws once,
    # ld.global.f32 is not re-issued). An explicit PTX load (asm volatile) is re-issued.
    if asm_load:
        read = 'T.ptx["ld.global.f32"](val[0], ws.ptr_to([lane]))\n            acc[0] = acc[0] + val[0]'
    else:
        read = "acc[0] = acc[0] + ws[lane]"
    return from_source(f"""
@T.function
def splitk_handoff(parts: T.Tensor(({ROUNDS}, {WS}), "float32"),
                   ws: T.Tensor(({WS},), "float32"),
                   full_flag: T.Tensor((1,), "int32"),
                   free_flag: T.Tensor((1,), "int32"),
                   out: T.Tensor(({WS},), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=2, block=32))
    cta = T.cuda.block_idx("x")
    lane = T.cuda.lane_id()
    seen = T.alloc_local((1,), "int32")
    acc = T.alloc_local((1,), "float32")
    val = T.alloc_local((1,), "float32")
    if cta == 0:
        for r in T.serial({ROUNDS}):
            if r > 0:
                if lane == 0:
                    seen[0] = T.int32(0)
                    T.cuda.wait_until(seen[0], free_flag.ptr_to([0]), seen[0] >= r, "sys", "global")
                T.cuda.warp_sync()
            ws[lane] = parts[r, lane] * T.float32(3)
            T.cuda.warp_sync()
            if lane == 0:
                T.ptx["fence.acq_rel.sys"]()
                T.ptx.st.release.gpu.global_.s32(full_flag.ptr_to([0]), r + 1)
    else:
        acc[0] = T.float32(0)
        for r in T.serial({ROUNDS}):
            if lane == 0:
                seen[0] = T.int32(0)
                T.cuda.wait_until(seen[0], full_flag.ptr_to([0]), seen[0] >= r + 1, "sys", "global")
            T.cuda.warp_sync()
            {read}
            T.cuda.warp_sync()
            if lane == 0:
                {release}
                T.ptx.st.relaxed.sys.global_.s32(free_flag.ptr_to([0]), r + 1)
        out[lane] = acc[0]
""")


def _handoff_inputs():
    rng = np.random.default_rng(55)
    return {
        "parts": rng.integers(-8, 8, (ROUNDS, WS)).astype(np.float32),
        "ws": np.zeros(WS, np.float32),
        "full_flag": np.zeros(1, np.int32),
        "free_flag": np.zeros(1, np.int32),
        "out": np.zeros(WS, np.float32),
    }


def _handoff_ref(inputs):
    return {"out": (inputs["parts"] * 3).sum(0).astype(np.float32)}


def _epi(name, mode, **kw):
    return RubinCase(
        name=f"g5_epilogue_{name}",
        group="G5",
        features=kw.pop("features", (f"cp.async.bulk.wait_group ({mode}) before smem reuse",)),
        kernel=lambda: _epilogue_kernel(mode),
        inputs=_epilogue_inputs,
        outputs=("y",),
        reference=_epilogue_ref,
        **kw,
    )


CASES = [
    _epi(
        "restricted_wait",
        "restricted",
        features=(
            "cp.async.bulk.wait_group.sync_restrict::proxy::async (store->reload WAR)",
            "double-buffered bulk load/store epilogue",
        ),
    ),
    _epi("plain_wait_read", "plain_read"),
    _epi("neg_no_wait", "no_wait", expect_verdict="error"),
    _epi("neg_restricted_then_generic", "restricted_then_generic", expect_verdict="error",
         notes="restricted wait does not order the store's smem reads before later generic writes"),
    RubinCase(
        name="g5_splitk_alias_read_release",
        group="G5",
        features=("fence.alias.sync_restrict::read.release.sys (consumer releases its reads)",),
        kernel=_handoff_kernel,
        inputs=_handoff_inputs,
        outputs=("out",),
        reference=_handoff_ref,
        notes="racecheck is documented to report 'incomplete' for this fence (read-only release "
        "is modelled as a full release + analysis gap)",
    ),
    RubinCase(
        name="g5_splitk_alias_restrict_hoist",
        group="G5",
        features=("same hand-off, consumer reads the workspace with a plain TIRx tensor load",),
        kernel=lambda: _handoff_kernel(asm_load=False),
        inputs=_handoff_inputs,
        outputs=("out",),
        reference=_handoff_ref,
        notes="expected to fail on GPU: __restrict__ parameters let NVVM hoist the ws load out of "
        "the loop; checkers/NumSim model the IR and pass",
    ),
    RubinCase(
        name="g5_splitk_alias_neg_no_fence",
        group="G5",
        features=("negative control: consumer signals free without releasing its reads",),
        kernel=lambda: _handoff_kernel(fence=False),
        inputs=_handoff_inputs,
        outputs=("out",),
        reference=_handoff_ref,
        expect_verdict="error",
    ),
]
