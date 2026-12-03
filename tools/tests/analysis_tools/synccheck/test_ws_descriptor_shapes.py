"""Weight-stationary (`tcgen05.mma.ws`) descriptor shapes: M=32 is encodable, FP8 K=64 is not."""

import ml_dtypes
import numpy as np
import pytest

import tirx_kernels.tirx_lite as txl
from tirx_harness import synccheck
from tirx_harness.numsim import Engine, transpile
from tirx_harness.numsim.errors import NumSimExecutionError

_SM107 = {"cuda": {"arch": "sm_107a"}}


@txl.kernel()
def encode_ws_m32_descriptor(out: txl.Tensor((1,), "uint32")):
    """PTX allows M=32, N=256 for the dense `.ws` f8f6f4 form."""
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32), backend_config=_SM107)
    desc = txl.alloc_local((1,), "uint32")
    txl.cuda.tcgen05.encode_instr_descriptor(
        txl.address_of(desc[0]),
        d_dtype="float32",
        a_dtype="float8_e4m3fn",
        b_dtype="float8_e4m3fn",
        M=32,
        N=256,
        K=32,
        trans_a=False,
        trans_b=False,
    )
    with txl.if_(txl.thread_id() == 0), txl.then_():
        txl.ptx.st.global_.u32(out.ptr_to([0]), desc[0])


def test_ws_m32_descriptor_encodes():
    report = synccheck(encode_ws_m32_descriptor.func, {"out": np.zeros(1, np.uint32)})
    assert report.verdict == "clean", report.to_dict()
    result = Engine(max_workers=1).run(
        transpile(encode_ws_m32_descriptor.func),
        {"out": np.zeros(1, np.uint32)},
        outputs=["out"],
    )
    assert result.verdict == "clean"
    descriptor = int(result.outputs["out"][0])
    assert (descriptor >> 24) & 0x1F == 2  # M = 32
    assert (descriptor >> 17) & 0x3F == 32  # N = 256


def _ws_fp8_kernel(mk: int):
    """One M128N64 `.ws` FP8 product issued as 64/mk MMAs of K=mk."""
    kind = "tcgen05.mma.ws.cta_group::1.kind::f8f6f4"
    desc = (8 << 24) | (8 << 17) | (1 << 4) | ((1 << 29) if mk == 64 else 0)

    @txl.kernel()
    def ws_fp8(
        a: txl.Tensor((128, 64), "float8_e4m3fn"),
        b: txl.Tensor((64, 64), "float8_e4m3fn"),
        out: txl.Tensor((128, 64), "float32"),
    ):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=128), backend_config=_SM107)
        tid = txl.thread_id()
        sm = txl.smem_pool()
        sa = sm.alloc((128, 64), "float8_e4m3fn", swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM)
        sb = sm.alloc((64, 64), "float8_e4m3fn", swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM)
        mail = sm.alloc((1,), "uint32")
        bar = txl.MBarrier(sm, 1)
        bar.init(1)
        with txl.if_(tid < 32), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                mail.ptr_to([0]), txl.uint32(64)
            )
        with txl.serial(4) as j:
            z = j * 128 + tid
            txl.ptx.cp.async_.ca.shared.global_(
                sa.ptr_to(z // 4, z % 4 * 16), a.ptr_to([z // 4, z % 4 * 16]), 16, 16
            )
        with txl.serial(2) as j:
            z = j * 128 + tid
            txl.ptx.cp.async_.ca.shared.global_(
                sb.ptr_to(z // 4, z % 4 * 16), b.ptr_to([z // 4, z % 4 * 16]), 16, 16
            )
        txl.ptx.cp.async_.commit_group()
        txl.ptx.cp.async_.wait_group(0)
        txl.cuda.cta_sync()
        txl.ptx.fence.proxy.async_.shared__cta()
        base = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(base, mail.ptr_to([0]))
        ad, ao = sa.encode(major="k", mma_k=mk)
        bd, bo = sb.encode(major="k", mma_k=mk)
        with txl.if_(tid == 0), txl.then_():
            for j in range(64 // mk):
                txl.ptx[kind](base, ad + ao(j), bd + bo(j), txl.uint32(desc), j != 0, txl.uint64(0))
            txl.ptx["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"](
                bar.buf.ptr_to([0])
            )
        bar.wait(0, 0)
        vals = txl.alloc_local((64,), "float32")
        txl.ptx["tcgen05.ld.sync.aligned.32x32b.x64.b32"](*(vals[j] for j in range(64)), base)
        txl.ptx.tcgen05.wait__ld.sync.aligned()
        for j in range(64):
            txl.ptx.st.global_.f32(out.ptr_to([tid, j]), vals[j])
        txl.cuda.cta_sync()
        with txl.if_(tid < 32), txl.then_():
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](base, txl.uint32(64))

    return ws_fp8


def _ws_fp8_inputs():
    return {
        "a": np.ones((128, 64), ml_dtypes.float8_e4m3fn),
        "b": np.ones((64, 64), ml_dtypes.float8_e4m3fn),
        "out": np.zeros((128, 64), np.float32),
    }


def test_ws_fp8_k32_control_is_clean_and_correct():
    kernel = _ws_fp8_kernel(32)
    assert synccheck(kernel.func, _ws_fp8_inputs()).verdict == "clean"
    result = Engine(max_workers=2).run(transpile(kernel.func), _ws_fp8_inputs(), outputs=["out"])
    assert result.verdict == "clean"
    assert np.all(result.outputs["out"] == 64)


def test_ws_fp8_k64_is_rejected_with_explanation():
    # VR200 raises an illegal instruction for this form (anok-mlap-nokern-r1).
    kernel = _ws_fp8_kernel(64)
    report = synccheck(kernel.func, _ws_fp8_inputs())
    assert report.verdict == "error", report.to_dict()
    messages = " ".join(f.message for f in report.findings)
    assert "tcgen05.mma.ws" in messages and "K=64" in messages, messages
    with pytest.raises(NumSimExecutionError, match=r"tcgen05\.mma\.ws.*K=64"):
        Engine(max_workers=2).run(transpile(kernel.func), _ws_fp8_inputs(), outputs=["out"])
