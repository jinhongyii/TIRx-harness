"""Launch-model defaults, pointer observations, and CTA-local TMEM lifetimes."""

import numpy as np
import pytest

from tests.numsim.support.execution import specialize, with_cuda_arch
from tirx_harness import numsim, racecheck, synccheck
from tvm_tirx.script import tirx as T


@T.function
def read_sm_id(output: T.Tensor((3, 32), "uint32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=3, block=32))
    cta = T.cuda.block_idx("x")
    lane = T.cuda.linear_thread_id()
    output[cta, lane] = T.cuda.mov_sreg(32, "smid")


@T.function
def observe_pointer_address(source: T.Tensor((32,), "uint8"), output: T.Tensor((32,), "uint64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.linear_thread_id()
    address = T.reinterpret(source.ptr_to([lane]), ty="uint64")
    output[lane] = address & T.uint64(255)


@T.function
def exclusive_lifecycle(columns: T.uint32, output: T.Tensor((2,), "uint32")):
    T.func_attr({"backend_config": '{"cuda": {"arch": "sm_107a"}}'})
    T.device_entry(launch=T.cuda.LaunchConfig(grid=2, block=32))
    cta = T.cuda.block_idx("x")
    lane = T.cuda.linear_thread_id()
    address = T.alloc_shared((1,), "uint32")
    T.ptx.tcgen05.alloc.cta_group__1.exclusive.sync.aligned.shared__cta.b32(
        T.address_of(address[0]),
        columns,
    )
    if columns == 96:
        # The model deliberately permits ordinary allocation while exclusive is live.
        ordinary = T.alloc_shared((1,), "uint32")
        T.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
            T.address_of(ordinary[0]),
            32,
        )
        T.ptx.tcgen05.dealloc.cta_group__1.exclusive.sync.aligned.b32(ordinary[0], 32)
    value = T.alloc_local((1,), "uint32")
    value[0] = T.Cast("uint32", cta + 1)
    T.ptx["tcgen05.st.sync.aligned.32x32b.x1.b32"](address[0], value[0])
    T.ptx.tcgen05.wait__st.sync.aligned()
    T.ptx["tcgen05.ld.sync.aligned.32x32b.x1.b32"](value[0], address[0])
    T.ptx.tcgen05.wait__ld.sync.aligned()
    if lane == 0:
        output[cta] = value[0]
    T.ptx.tcgen05.dealloc.cta_group__1.exclusive.sync.aligned.b32(address[0], columns)
    T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()


@T.function
def exclusive_copy_past_512(
    source: T.Tensor((32, 4), "uint32"), output: T.Tensor((32, 4), "uint32")
):
    T.func_attr({"backend_config": '{"cuda": {"arch": "sm_107a"}}'})
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    address = T.alloc_shared((1,), "uint32")
    barrier = T.alloc_shared((1,), "uint64")
    shared = T.alloc_shared((32, 4), "uint32")
    registers = T.alloc_local((4,), "uint32")
    descriptor: T.uint64
    T.ptx.tcgen05.alloc.cta_group__1.exclusive.sync.aligned.shared__cta.b32(
        T.address_of(address[0]), 576
    )
    for column in T.unroll(4):
        shared[lane, column] = source[lane, column]
    if lane == 0:
        T.ptx.mbarrier.init.shared.b64(T.address_of(barrier[0]), 1)
    T.ptx.fence.proxy.async_.shared__cta()
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cta_sync()
    if lane == 0:
        T.cuda.tcgen05.encode_matrix_descriptor(
            T.address_of(descriptor), T.address_of(shared[0, 0]), ldo=0, sdo=8, swizzle=0
        )
        # Column 512 is the first column past the sm_100 capacity.
        T.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](address[0] + 512, descriptor)
        T.ptx.tcgen05.commit.cta_group__1.mbarrier__arrive__one.shared__cluster.b64(
            T.address_of(barrier[0])
        )
    T.cuda.mbarrier_wait(T.address_of(barrier[0]), 0)
    T.cuda.cta_sync()
    T.ptx["tcgen05.ld.sync.aligned.32x32b.x4.b32"](
        registers[0], registers[1], registers[2], registers[3], address[0] + 512
    )
    T.ptx.tcgen05.wait__ld.sync.aligned()
    for column in T.unroll(4):
        output[lane, column] = registers[column]
    T.cuda.cta_sync()
    T.ptx.tcgen05.dealloc.cta_group__1.exclusive.sync.aligned.b32(address[0], 576)
    T.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()


def test_smid_defaults_to_zero_in_execution_and_both_checkers(tmp_path):
    inputs = {"output": np.full((3, 32), 99, dtype=np.uint32)}
    for checker in (synccheck, racecheck):
        checker(read_sm_id, inputs).require_clean()
    module = numsim.transpile(read_sm_id, cache_dir=tmp_path)
    result = numsim.Engine().run(module, inputs)
    np.testing.assert_array_equal(result.outputs["output"], np.zeros((3, 32), dtype=np.uint32))


def test_pointer_bits_preserve_binding_address_and_subview_offset(tmp_path):
    module = numsim.transpile(observe_pointer_address, cache_dir=tmp_path)
    storage = np.zeros(320, dtype=np.uint8)
    aligned = (-storage.ctypes.data) % 256
    for offset in [aligned, aligned + 1, aligned + 31]:
        source = storage[offset : offset + 32]
        result = numsim.Engine().run(
            module,
            {
                "source": source,
                "output": np.zeros(32, dtype=np.uint64),
            },
        )
        expected = (np.uint64(source.ctypes.data) + np.arange(32, dtype=np.uint64)) & np.uint64(255)
        np.testing.assert_array_equal(result.outputs["output"], expected)


# PTX 9.4 9.7.18.7.1: exclusive nCols may reach 576 on sm_107f, and the
# architecture-specific sm_107a form carries the same SM107 TMEM capacity.
@pytest.mark.parametrize("arch", ("sm_107a", "sm_107f"))
def test_exclusive_tmem_uses_cta_local_lifecycle_without_placement(arch, tmp_path):
    engine = numsim.Engine(max_workers=2)
    for columns in (96, 576):
        kernel = with_cuda_arch(
            specialize(exclusive_lifecycle, {exclusive_lifecycle.params[0]: columns}), arch
        )
        modules = {
            name: numsim.transpile(kernel, cache_dir=tmp_path, _analysis_checker=name)
            for name in (None, "synccheck", "racecheck")
        }
        inputs = {"output": np.full(2, 99, dtype=np.uint32)}
        result = engine.run(modules[None], inputs)
        np.testing.assert_array_equal(result.outputs["output"], [1, 2])
        for name in ("synccheck", "racecheck"):
            result = getattr(engine, f"run_{name}_phase")(
                modules[name],
                inputs,
                phase_index=0,
            )
            payload = result.to_dict()
            assert result.verdict == "clean", (
                name,
                result.findings,
                payload["execution_error"],
                payload["incomplete"],
            )


@pytest.mark.parametrize("arch", ("sm_107a", "sm_107f"))
def test_tcgen05_cp_reaches_columns_past_512_of_a_576_column_allocation(arch, tmp_path):
    kernel = with_cuda_arch(exclusive_copy_past_512, arch)
    source = np.arange(128, dtype=np.uint32).reshape(32, 4) + 1
    inputs = {"source": source, "output": np.zeros((32, 4), dtype=np.uint32)}
    module = numsim.transpile(kernel, cache_dir=tmp_path)
    result = numsim.Engine().run(module, inputs)
    np.testing.assert_array_equal(result.outputs["output"], source)
    for checker in (synccheck, racecheck):
        report = checker(kernel, inputs)
        assert not [f for f in report.findings if "outside [0," in f.message], report.findings
        assert report.verdict != "error", report.findings


def test_sm100_still_rejects_the_576_column_allocation():
    kernel = with_cuda_arch(exclusive_copy_past_512, "sm_100a")
    inputs = {
        "source": np.zeros((32, 4), dtype=np.uint32),
        "output": np.zeros((32, 4), dtype=np.uint32),
    }
    for checker in (synccheck, racecheck):
        report = checker(kernel, inputs)
        assert report.verdict == "error"
        assert any("tcgen_invalid_columns" in f.message for f in report.findings), report.findings
