"""A shared view at a byte offset its element type cannot be addressed at.

A 64-bit mbarrier placed right after a 4-byte shared allocation lands at byte
offset 4. That is a kernel bug on every GPU, so every checker reports an
``error`` finding located at the declaration, not an ``incomplete`` coverage gap.
"""

import numpy as np
import pytest

import tvm_tirx
from tirx_harness import numsim, racecheck, synccheck
from tirx_harness.numsim import InvalidKernelError
from tvm_tirx.script import tirx as T


def _source(barrier_offset, scope="shared.dyn", dtype="uint64"):
    return f"""
@T.function
def kernel(output: T.Tensor((32,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32, dynamic_smem_bytes=64))
    pool = T.alloc_tensor(ty_args=[T.Tensor((0,), "uint8", scope="shared.dyn")])
    word = T.decl_tensor(
        T.ptr_byte_offset(pool.data, 0, ty=T.Ptr("int32", "shared.dyn")),
        ty_args=[T.Tensor((1,), "int32", scope="shared.dyn")],
    )
    barrier = T.decl_tensor(
        T.ptr_byte_offset(pool.data, {barrier_offset}, ty=T.Ptr("{dtype}", "shared.dyn")),
        ty_args=[T.Tensor((1,), "{dtype}", scope="shared.dyn")],
    )
    lane = T.cuda.lane_id()
    output[lane] = lane
"""


def _kernel(barrier_offset, **kwargs):
    return tvm_tirx.script.from_source(_source(barrier_offset, **kwargs), {"T": T})


def _line(barrier_offset):
    lines = _source(barrier_offset).splitlines()
    return next(index for index, line in enumerate(lines, 1) if "barrier = T.decl_tensor" in line)


@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_misaligned_shared_view_is_an_error_at_its_declaration(checker):
    report = checker(_kernel(4), {"output": np.zeros(32, np.int32)})

    assert report.verdict == "error", report.format()
    (finding,) = report.findings
    assert finding.kind == "invalid_kernel"
    assert "byte offset 4" in finding.message
    assert "8-byte element" in finding.message
    assert "barrier" in finding.message
    assert finding.details["source_anchor"]["source_span"]["line"] == _line(4)


def test_misaligned_shared_view_raises_from_transpile():
    with pytest.raises(InvalidKernelError, match="byte offset 4") as raised:
        numsim.transpile(_kernel(4))

    assert raised.value.source_span.line == _line(4)


@pytest.mark.parametrize("checker", [synccheck, racecheck])
def test_aligned_shared_view_is_clean(checker):
    report = checker(_kernel(8), {"output": np.zeros(32, np.int32)})

    assert report.verdict == "clean", report.format()
