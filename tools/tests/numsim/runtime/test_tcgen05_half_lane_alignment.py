"""M=64 non-.ws MMAs use half the TMEM lanes and need matching A/D lane alignment.

PTX ISA 9.7.18.10.5: Layout F (and Layout C) "must use the same Tensor Memory
lane alignment across matrices A, D and the sparsity metadata matrix".  VR200
faults with CUDA_ERROR_MISALIGNED_ADDRESS when A and D differ.
"""

import numpy as np
import pytest
from tvm_ffi import structural_map

from tests.numsim.runtime.test_tcgen05_ti16 import ti16_kernel
from tests.numsim.support.execution import assert_rejected, run_checked
from tirx_harness.numsim.transpiler.ptx_dialect import decode_ptx_call
from tvm_tirx.script import tirx as T

M = 64
HALF = 0x3C00  # fp16 1.0


def case(**kwargs):
    kernel = ti16_kernel(True, True, 1, M, kind="f16", **kwargs)
    args = {
        "a": np.full((4, M, 16), HALF, np.uint16),
        "b": np.full((16, 16), HALF, np.uint16),
        "zero_mask": np.zeros(1, np.uint64),
        "metadata": np.zeros((2, 128, 2), np.uint32),
        "seed": np.zeros((M, 16), np.int32),
        "out": np.zeros((M, 16), np.int32),
    }
    return kernel, args


def move_operand(kernel, index, lane_delta):
    """Shift one TMEM address operand of the MMA by `lane_delta` lanes."""

    def rewrite(node):
        if type(node).__name__ != "Call" or not str(node.op.name).startswith("tirx.ptx.tcgen05_mma"):
            return node
        operands = list(node.args)
        operands[index] = operands[index] + T.uint32(lane_delta << 16)
        return type(node)(
            node.op, operands, attrs=node.attrs, ty_args=node.ty_args, loc=node.loc, ty=node.ty
        )

    return kernel.with_body(structural_map(kernel.body, rewrite))


def test_matching_alignment_is_accepted(tmp_path):
    kernel, args = case()
    actual = run_checked(kernel, args, cache_dir=tmp_path).outputs["out"]
    np.testing.assert_array_equal(actual.view(np.float32), np.full((M, 16), 16, np.float32))


@pytest.mark.parametrize("operand,lane_delta", [(0, 16), (1, 16)])
def test_mismatched_a_d_alignment_is_an_error_naming_both_addresses(operand, lane_delta, tmp_path):
    # Operand 0 is D and operand 1 is TMEM A: moving either one breaks the pairing.
    kernel, args = case()
    changed = move_operand(kernel, operand, lane_delta)
    for report in assert_rejected(
        changed, args, "requires the same TMEM lane alignment", verdict="error", cache_dir=tmp_path
    ):
        text = report.format()
        assert "A at TMEM address" in text and "does not match D at" in text, text
        assert "alignment 16" in text and "alignment 0" in text, text


def test_a_and_d_at_the_same_shifted_alignment_are_not_rejected_for_alignment(tmp_path):
    # Both operands at lane 16 satisfy the pairing rule. Their (uninitialized)
    # contents may still be reported, but never as an alignment mismatch.
    kernel, args = case()
    changed = move_operand(move_operand(kernel, 0, 16), 1, 16)
    from tirx_harness import racecheck, synccheck

    for checker in (synccheck, racecheck):
        assert "lane alignment" not in checker(changed, args).format()
