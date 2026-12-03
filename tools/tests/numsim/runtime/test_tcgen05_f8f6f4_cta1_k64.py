"""Dense K=64 `tcgen05.mma.cta_group::1.kind::f8f6f4` (instruction-descriptor bit 29).

PTX ISA Table 51 defines bit 29 ("K dimension") only for dense `.kind::f8f6f4`
and only on SM107 (`sm_107a`/`sm_107f`), where it selects K=64 with M=128. Every
other dense kind, and SM100/SM103, keep it reserved.
"""

import numpy as np
import pytest
from tests.numsim.runtime.test_raw_tcgen_codegen import _kmajor_swizzle_physical
from tests.numsim.support.execution import with_cuda_arch

from tirx_harness import numsim, racecheck, synccheck
from tvm_tirx.script import tirx as T

M, N, K = 128, 16, 64
# e4m3 codes for 1.0, 0.5, 2.0, -1.0, 1.5, -0.5: every product and every partial
# sum is exact in f32, so the reference does not depend on accumulation order.
E4M3_CODES = np.array([0x38, 0x30, 0x40, 0xB8, 0x3C, 0xB0], dtype=np.uint8)
E4M3_VALUES = np.array([1.0, 0.5, 2.0, -1.0, 1.5, -0.5], dtype=np.float32)
SDO = 1024
IDESC_K64 = (1 << 4) | ((N >> 3) << 17) | ((M >> 4) << 24) | (1 << 29)
D_COLUMN = 32


def _operands():
    row_a = np.arange(M)[:, None]
    row_b = np.arange(N)[:, None]
    k = np.arange(K)[None, :]
    a_idx = (row_a * 5 + k * 3 + (k // 32) * 2) % len(E4M3_CODES)
    b_idx = (row_b * 7 + k * 5 + 1) % len(E4M3_CODES)
    return E4M3_CODES[a_idx], E4M3_CODES[b_idx], E4M3_VALUES[a_idx], E4M3_VALUES[b_idx]


def _kernel(a_in_tmem):
    @T.function
    def kernel(
        a_physical: T.Tensor((16384,), "uint8"),
        a_words: T.Tensor((M, K // 4), "uint32"),
        b_physical: T.Tensor((2048,), "uint8"),
        idesc: T.uint32,
        output: T.Tensor((M, N), "float32"),
    ):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))
        warp = T.cuda.warp_id()
        lane = T.cuda.lane_id()
        barrier = T.alloc_shared((1,), "uint64")
        shared_a = T.alloc_shared((16384,), "uint8", align=1024)
        shared_b = T.alloc_shared((2048,), "uint8", align=1024)
        address = T.alloc_shared((1,), "uint32")
        word = T.alloc_local((1,), "uint32")
        da: T.uint64
        db: T.uint64
        if warp == 0:
            T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                T.address_of(address[0]), 64
            )
            if lane == 0:
                T.ptx.mbarrier.init.shared.b64(T.address_of(barrier[0]), 1)
        for i in T.serial(16384 // 128):
            shared_a[warp * 32 + lane + i * 128] = a_physical[warp * 32 + lane + i * 128]
        for i in T.serial(2048 // 128):
            shared_b[warp * 32 + lane + i * 128] = b_physical[warp * 32 + lane + i * 128]
        T.ptx.fence.proxy.async_.shared__cta()
        T.ptx.fence.mbarrier_init.release.cluster()
        T.ptx.tcgen05.fence__before_thread_sync()
        T.cuda.cta_sync()
        T.ptx.tcgen05.fence__after_thread_sync()
        if T.constexpr(a_in_tmem):
            # A row `warp * 32 + lane` occupies TMEM columns [0, 16) of its lane.
            for col in T.unroll(K // 4):
                word[0] = a_words[warp * 32 + lane, col]
                T.ptx["tcgen05.st.sync.aligned.32x32b.x1.b32"](address[0] + T.uint32(col), word[0])
            T.ptx.tcgen05.wait__st.sync.aligned()
            T.ptx.tcgen05.fence__before_thread_sync()
            T.cuda.cta_sync()
            T.ptx.tcgen05.fence__after_thread_sync()
        if warp == 0 and lane == 0:
            T.cuda.tcgen05.encode_matrix_descriptor(
                T.address_of(da), T.address_of(shared_a[0]), ldo=0, sdo=64, swizzle=3
            )
            T.cuda.tcgen05.encode_matrix_descriptor(
                T.address_of(db), T.address_of(shared_b[0]), ldo=0, sdo=64, swizzle=3
            )
            # SM107 widens the start-address field to 15 bits; set it explicitly.
            db = (db & T.bitwise_not(T.uint64(0x7FFF))) | T.cast(
                T.shift_right(T.cuda.cvta_generic_to_shared(shared_b.ptr_to([0])), T.uint32(4)),
                "uint64",
            )
            da = (da & T.bitwise_not(T.uint64(0x7FFF))) | T.cast(
                T.shift_right(T.cuda.cvta_generic_to_shared(shared_a.ptr_to([0])), T.uint32(4)),
                "uint64",
            )
            if T.constexpr(a_in_tmem):
                T.ptx["tcgen05.mma.cta_group::1.kind::f8f6f4"](
                    address[0] + T.uint32(D_COLUMN),
                    address[0],
                    db,
                    idesc,
                    0,
                    0,
                    0,
                    0,
                    T.ptx.pred(0),
                )
            else:
                T.ptx["tcgen05.mma.cta_group::1.kind::f8f6f4"](
                    address[0] + T.uint32(D_COLUMN),
                    da,
                    db,
                    idesc,
                    0,
                    0,
                    0,
                    0,
                    T.ptx.pred(0),
                )
            T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
                T.address_of(barrier[0])
            )
        T.cuda.mbarrier_wait(T.address_of(barrier[0]), 0)
        T.ptx.tcgen05.fence__after_thread_sync()
        for col in T.unroll(N):
            T.ptx["tcgen05.ld.sync.aligned.32x32b.x1.b32"](
                word[0], address[0] + T.uint32(D_COLUMN + col)
            )
            T.ptx.tcgen05.wait__ld.sync.aligned()
            output[warp * 32 + lane, col] = T.reinterpret(word[0], ty="float32")
        T.ptx.tcgen05.fence__before_thread_sync()
        T.cuda.cta_sync()
        if warp == 0:
            T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(address[0], 64)
            T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()

    return kernel


def _arguments(idesc=IDESC_K64):
    a_bits, b_bits, a_values, b_values = _operands()
    arguments = {
        "a_physical": _kmajor_swizzle_physical(a_bits, swizzle_len=3, sdo=SDO),
        "a_words": np.ascontiguousarray(a_bits).view("<u4").reshape(M, K // 4),
        "b_physical": _kmajor_swizzle_physical(b_bits, swizzle_len=3, sdo=SDO),
        "idesc": idesc,
        "output": np.zeros((M, N), dtype=np.float32),
    }
    return arguments, a_values @ b_values.T


@pytest.mark.parametrize("arch", ["sm_107a", "sm_107f"])
@pytest.mark.parametrize("a_in_tmem", [False, True], ids=["ss", "ts"])
def test_cta1_dense_k64_accumulates_all_64_k_elements(tmp_path, arch, a_in_tmem):
    kernel = with_cuda_arch(_kernel(a_in_tmem), arch)
    arguments, expected = _arguments()
    result = numsim.Engine(max_workers=1).run(numsim.transpile(kernel, cache_dir=tmp_path), arguments)
    np.testing.assert_array_equal(result.outputs["output"], expected)
    # The second half of K must matter: a K=32 reference would differ.
    a_bits, b_bits, a_values, b_values = _operands()
    assert not np.array_equal(expected, a_values[:, :32] @ b_values[:, :32].T)
    for checker in (synccheck, racecheck):
        checker(kernel, arguments).require_clean()


@pytest.mark.parametrize("arch", ["sm_100a", "sm_100f", "sm_103a", "sm_103f"])
@pytest.mark.parametrize("a_in_tmem", [False, True], ids=["ss", "ts"])
def test_cta1_dense_k64_stays_rejected_before_sm107(tmp_path, arch, a_in_tmem):
    kernel = with_cuda_arch(_kernel(a_in_tmem), arch)
    arguments, _ = _arguments()
    module = numsim.transpile(kernel, cache_dir=tmp_path)
    with pytest.raises(numsim.NumSimExecutionError, match=r"sets bit 29 \(K dimension: dense K=64\)"):
        numsim.Engine(max_workers=1).run(module, arguments)
    # The checkers report a kernel error that names the field, not `incomplete`.
    for checker in (synccheck, racecheck):
        report = checker(kernel, arguments)
        assert report.verdict == "error"
        assert "bit 29 (K dimension: dense K=64)" in str(report.findings[0])


def test_cta1_dense_k64_without_authored_arch_names_the_architecture(tmp_path):
    kernel = _kernel(False)
    arguments, _ = _arguments()
    with pytest.raises(numsim.NumSimExecutionError, match="no backend_config arch is modeled as sm_100a"):
        numsim.Engine(max_workers=1).run(numsim.transpile(kernel, cache_dir=tmp_path), arguments)


def _constant_descriptor_kernel(mnemonic, descriptor):
    @T.function
    def kernel():
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
        lane = T.cuda.lane_id()
        shared = T.alloc_shared((16384,), "uint8", align=1024)
        address = T.alloc_shared((1,), "uint32")
        da: T.uint64
        db: T.uint64
        T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(T.address_of(address[0]), 64)
        if lane == 0:
            T.cuda.tcgen05.encode_matrix_descriptor(
                T.address_of(da), T.address_of(shared[0]), ldo=0, sdo=64, swizzle=3
            )
            T.cuda.tcgen05.encode_matrix_descriptor(
                T.address_of(db), T.address_of(shared[0]), ldo=0, sdo=64, swizzle=3
            )
            T.ptx[mnemonic](
                address[0], da, db, T.uint32(descriptor), 0, 0, 0, 0, T.ptx.pred(0)
            )
        T.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(address[0], 64)
        T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()

    return with_cuda_arch(kernel, "sm_107a")


def _descriptor(d_format, a_format, b_format, n=64, m=128, k_bit=1 << 29):
    return (d_format << 4) | (a_format << 7) | (b_format << 10) | ((n >> 3) << 17) | ((m >> 4) << 24) | k_bit


@pytest.mark.parametrize(
    ("mnemonic", "descriptor"),
    [
        ("tcgen05.mma.cta_group::1.kind::f16", _descriptor(1, 1, 1)),
        ("tcgen05.mma.cta_group::1.kind::f16", _descriptor(0, 0, 0)),
        ("tcgen05.mma.cta_group::1.kind::tf32", _descriptor(1, 2, 2)),
        ("tcgen05.mma.cta_group::1.kind::i8", _descriptor(2, 0, 0)),
    ],
    ids=["bf16", "f16", "tf32", "i8"],
)
def test_other_dense_kinds_report_bit_29_as_a_reserved_error(mnemonic, descriptor):
    kernel = _constant_descriptor_kernel(mnemonic, descriptor)
    for checker in (synccheck, racecheck):
        report = checker(kernel, {})
        assert report.verdict == "error", report.verdict
        assert "bit 29 (K dimension), which is reserved for this kind" in str(report.findings[0])
    # The same descriptor without the bit is not an error.
    clean = _constant_descriptor_kernel(mnemonic, descriptor & ~(1 << 29))
    for checker in (synccheck, racecheck):
        assert checker(clean, {}).verdict != "error"
