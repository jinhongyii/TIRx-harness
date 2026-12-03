"""PTX ISA 8.7 / 8.7.1: morally strong pairs are not data races.

Two memory operations are morally strong when both are strong, each names a
scope that includes the other thread, they use one proxy, and they overlap
completely. Such a pair is excluded from the data-race definition whichever of
them reads or writes and however they are ordered, so a spin poll that runs
before the publisher (and reads the old value) is legal, and the verdict must
not depend on which side won the race.

The first group is the exemption; the second group are the positive controls:
each leaves out exactly one condition of the definition and must still report.
"""

from __future__ import annotations

import numpy as np
import pytest

import tvm_tirx
from tirx_harness.numsim.checkers import _run_racecheck as racecheck
from tvm_tirx.script import tirx as T


def _flag_kernel(*, publish: str, poll: str, dtype: str = "int32", poll_dtype=None, grid=2,
                 poll_cta_scope_only: bool = False, early_poller: bool = True):
    """CTA 0 publishes `flag` after ordinary work; CTA 1 polls it, then stores.

    CTA 1 is free to poll before CTA 0 publishes, the schedule that used to
    report. Nothing is read from a payload, so the only pair is the
    publish/poll pair on the flag.
    """
    poll_dtype = poll_dtype or dtype
    return tvm_tirx.script.from_source(
        f"""
@T.function
def flag_kernel(flag: T.Tensor((4,), "{dtype}"), work: T.Tensor((64,), "int32"),
                out: T.Tensor((4,), "{poll_dtype}")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={grid}, block=32))
    cta = T.cuda.block_idx("x")
    lane = T.cuda.lane_id()
    old = T.local_scalar("{dtype}")
    seen = T.local_scalar("{poll_dtype}")
    if lane == 0:
        if cta == 0:
            for i in range(64):
                work[i] = T.int32(i)
            {publish}
        else:
            seen = T.cast(0, "{poll_dtype}")
            while seen == T.cast(0, "{poll_dtype}"):
                {poll}
            out[0] = seen
""",
        {"T": T},
    )


def _inputs(dtype="int32", poll_dtype=None):
    return {
        "flag": np.zeros(4, dtype=dtype),
        "work": np.zeros(64, dtype=np.int32),
        "out": np.zeros(4, dtype=poll_dtype or dtype),
    }


def _kinds(report):
    native = report.to_dict().get("native", {})
    return sorted({finding["kind"] for finding in (native.get("findings") or [])})


STRONG_PAIRS = {
    "release_store_acquire_load": (
        "T.ptx.st.release.gpu.global_.s32(flag.ptr_to([0]), T.int32(1))",
        "T.ptx.ld.acquire.gpu.global_.s32(seen, flag.ptr_to([0]))",
    ),
    "release_exchange_acquire_load": (
        "T.ptx.atom.release.gpu.global_.exch.b32(old, flag.ptr_to([0]), T.int32(1))",
        "T.ptx.ld.acquire.gpu.global_.s32(seen, flag.ptr_to([0]))",
    ),
    "release_reduction_acquire_load": (
        "T.ptx.red.release.gpu.global_.add.s32(flag.ptr_to([0]), T.int32(1))",
        "T.ptx.ld.acquire.gpu.global_.s32(seen, flag.ptr_to([0]))",
    ),
    "relaxed_store_relaxed_load": (
        "T.ptx.st.relaxed.gpu.global_.s32(flag.ptr_to([0]), T.int32(1))",
        "T.ptx.ld.relaxed.gpu.global_.s32(seen, flag.ptr_to([0]))",
    ),
}


@pytest.mark.parametrize("name", sorted(STRONG_PAIRS))
@pytest.mark.parametrize("workers", [1, 2])
def test_a_strong_publish_and_a_strong_poll_on_one_word_are_not_a_race(name, workers):
    publish, poll = STRONG_PAIRS[name]
    report = racecheck(_flag_kernel(publish=publish, poll=poll), inputs=_inputs(),
                       max_workers=workers)
    report.require_clean()


def test_the_exemption_holds_on_a_64_bit_word():
    report = racecheck(
        _flag_kernel(
            dtype="int64",
            publish="T.ptx.st.relaxed.gpu.global_.b64(flag.ptr_to([0]), T.int64(1))",
            poll="T.ptx.ld.relaxed.gpu.global_.b64(seen, flag.ptr_to([0]))",
        ),
        inputs=_inputs("int64"),
        max_workers=2,
    )
    report.require_clean()


# Positive controls: one condition of "morally strong" removed at a time.

def test_a_weak_poll_of_a_strong_publication_is_still_a_race():
    """The poll is not strong, so the pair is not morally strong."""
    report = racecheck(
        _flag_kernel(
            publish="T.ptx.st.release.gpu.global_.s32(flag.ptr_to([0]), T.int32(1))",
            poll="seen = flag[0]",
        ),
        inputs=_inputs(),
        max_workers=2,
    )
    assert report.verdict == "error", report.format()
    assert "data_race" in _kinds(report)


def test_a_weak_publication_of_a_strong_poll_is_still_a_race():
    """The publication is not strong, so the pair is not morally strong."""
    report = racecheck(
        _flag_kernel(
            publish="flag[0] = T.int32(1)",
            poll="T.ptx.ld.acquire.gpu.global_.s32(seen, flag.ptr_to([0]))",
        ),
        inputs=_inputs(),
        max_workers=2,
    )
    assert report.verdict == "error", report.format()
    assert "data_race" in _kinds(report)


def test_a_partially_overlapping_strong_pair_is_still_a_race():
    """A 64-bit strong store against a 32-bit strong load of its low half.

    Both are strong and gpu scoped, but the accesses do not overlap completely,
    so the pair is not morally strong.
    """
    report = racecheck(
        _flag_kernel(
            dtype="int64",
            poll_dtype="int32",
            publish="T.ptx.st.relaxed.gpu.global_.b64(flag.ptr_to([0]), T.int64(1))",
            poll="T.ptx.ld.relaxed.gpu.global_.s32(seen, flag.ptr_to([0]))",
        ),
        inputs=_inputs("int64", "int32"),
        max_workers=2,
    )
    assert report.verdict == "error", report.format()
    assert "data_race" in _kinds(report)


def test_a_cta_scoped_strong_pair_across_ctas_is_not_exempt():
    """`.cta` does not include a thread of another CTA, so there is no exemption."""
    report = racecheck(
        _flag_kernel(
            publish="T.ptx.st.relaxed.cta.global_.s32(flag.ptr_to([0]), T.int32(1))",
            poll="T.ptx.ld.relaxed.cta.global_.s32(seen, flag.ptr_to([0]))",
        ),
        inputs=_inputs(),
        max_workers=2,
    )
    assert report.verdict == "error", report.format()
    assert set(_kinds(report)) & {"data_race", "scope_mismatch"}
