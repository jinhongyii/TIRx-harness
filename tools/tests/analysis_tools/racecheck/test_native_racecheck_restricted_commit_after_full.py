"""A restricted shared-A-read commit still tracks MMAs an earlier full commit drained.

PTX defines `tcgen05.commit` as tracking all prior MMAs of the thread; the
`.sync_restrict::shared::read::mma::a` form tracks only their shared A reads.
Issuing a full commit first must not make the later restricted commit publish
nothing: consumers that wait on its barrier may overwrite A. The restricted
commit must publish no more than the A reads, so a consumer of the D result
behind it stays unordered.
"""

import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tirx_harness import racecheck


def make(restricted, full_first, wait_early=True):
    @txl.kernel()
    def early_read(out: txl.Tensor((1,), "uint32")):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=1, block=256),
            backend_config={"cuda": {"arch": "sm_107a"}},
        )
        tid = txl.thread_id()
        warp = txl.warp_id()
        sm = txl.smem_pool()
        a = sm.alloc((2, 128, 16), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_32B_ATOM)
        b = sm.alloc((64, 16), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_32B_ATOM)
        mail = sm.alloc((1,), "uint32")
        early = txl.MBarrier(sm, 1)
        early.init(1)
        done = txl.MBarrier(sm, 1)
        done.init(1)
        overwritten = txl.MBarrier(sm, 1)
        overwritten.init(128)
        with txl.if_(tid < 128), txl.then_():
            for s in range(2):
                for i in range(16):
                    txl.ptx.st.shared.b16(a[s].ptr_to(tid, i), txl.uint16(0x3F80))
        with txl.if_(tid < 64), txl.then_():
            for i in range(16):
                txl.ptx.st.shared.b16(b.ptr_to(tid, i), txl.uint16(0x3F80))
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                mail.ptr_to([0]), txl.uint32(64)
            )
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.cuda.cta_sync()
        base = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(base, mail.ptr_to([0]))
        ad, _ = a[0].encode(major="k", mma_k=16)
        bd, _ = b.encode(major="k", mma_k=16)
        with txl.if_((warp == 4) & txl.cuda.elect_sync()), txl.then_():
            txl.ptx["tcgen05.mma.cta_group::1.kind::f16"](
                base,
                ad.value,
                bd.value,
                txl.uint32((8 << 24) | (8 << 17) | (1 << 4) | (1 << 7) | (1 << 10)),
                *[txl.uint32(0)] * 4,
                False,
            )
            txl.ptx["tcgen05.mma.cta_group::1.kind::f16"](
                base,
                ad + 256,
                bd.value,
                txl.uint32((8 << 24) | (8 << 17) | (1 << 4) | (1 << 7) | (1 << 10)),
                *[txl.uint32(0)] * 4,
                True,
            )
            modifier = ".sync_restrict::shared::read::mma::a" if restricted else ""
            if full_first:
                txl.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](
                    done.buf.ptr_to([0])
                )
            txl.ptx[
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one"
                + modifier
                + ".shared::cluster.b64"
            ](early.buf.ptr_to([0]))
            if not full_first:
                txl.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](
                    done.buf.ptr_to([0])
                )
            overwritten.wait(0, 0)
            done.wait(0, 0)
        with txl.if_(tid < 128), txl.then_():
            if wait_early:
                early.wait(0, 0)
            txl.ptx.tcgen05.fence__after_thread_sync()
            txl.ptx.fence.proxy.async_.shared__cta()
            for s in range(2):
                for i in range(16):
                    txl.ptx.st.shared.b16(a[s].ptr_to(tid, i), txl.uint16(0x4000))
            overwritten.arrive(0)
        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(64))
        with txl.if_(tid == 0), txl.then_():
            txl.ptx.st.global_.u32(out.ptr_to([0]), txl.uint32(1))

    return early_read


@pytest.mark.parametrize("full_first", [False, True])
def test_restricted_commit_publishes_a_reads_regardless_of_commit_order(full_first):
    report = racecheck(make(True, full_first).func, dict(out=np.zeros(1, np.uint32)))
    assert report.verdict == "clean"


@pytest.mark.parametrize("full_first", [False, True])
def test_overwriting_a_without_waiting_on_the_commit_still_races(full_first):
    report = racecheck(
        make(True, full_first, wait_early=False).func, dict(out=np.zeros(1, np.uint32))
    )
    assert report.verdict == "error"
