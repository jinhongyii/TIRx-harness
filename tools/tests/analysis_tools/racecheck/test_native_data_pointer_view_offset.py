"""A view's `.data` pointer starts at the view, not at its backing.

`T.ptr_byte_offset(arena.data, N)` declares a view whose data pointer already
carries N bytes. A pointer-derived view over `view.data` must therefore live at
byte N of the shared arena; resolving it to the arena start made it overlap
every earlier buffer in both checkers.
"""

from __future__ import annotations

import numpy as np
import pytest

from tirx_harness.numsim.checkers import _run_racecheck as racecheck
from tvm_tirx.script import tirx as T

OFFSET = 1024


def _kernel(alias_over_head: bool):
    """Warp 0 writes `head` at arena byte 0; warp 1 writes a float alias of `tile`.

    `tile` starts at byte OFFSET. With `alias_over_head` the same alias is built
    over `head` instead, which is a genuine overlap with warp 0's store.
    """

    @T.function
    def kernel(output: T.Tensor((1,), "uint32")):
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
        warp = T.cuda.warp_id()
        lane = T.cuda.lane_id()
        arena = T.alloc_shared((OFFSET + 256,), "uint8", align=1024)
        head = T.decl_tensor(
            T.ptr_byte_offset(arena.data, 0, ty=T.Ptr("uint32", "shared")),
            ty_args=[T.Tensor((4,), "uint32", scope="shared")],
        )
        tile = T.decl_tensor(
            T.ptr_byte_offset(arena.data, OFFSET, ty=T.Ptr("uint32", "shared")),
            ty_args=[T.Tensor((64,), "uint32", scope="shared")],
        )
        source = head if alias_over_head else tile
        alias = T.decl_tensor(
            T.reinterpret(source.data, ty=T.Ptr("float32", "shared")),
            ty_args=[T.Tensor((64,), "float32", scope="shared")],
        )
        if (warp == 0) and (lane == 0):
            head[0] = T.uint32(1)
            output[0] = T.uint32(0)
        if (warp == 1) and (lane == 0):
            alias[0] = T.float32(2.0)

    return kernel


def _inputs():
    return {"output": np.zeros(1, dtype=np.uint32)}


def test_pointer_alias_of_an_offset_view_does_not_overlap_the_arena_start(tmp_path):
    report = racecheck(_kernel(False), inputs=_inputs(), cache_dir=tmp_path)

    assert report.native_payload["incomplete"] == [], report.native_payload["incomplete"]
    assert report.native_payload["findings"] == [], report.native_payload["findings"]


def test_pointer_alias_over_the_arena_start_still_races(tmp_path):
    """Positive control: an alias that really overlaps `head` is still flagged."""

    report = racecheck(_kernel(True), inputs=_inputs(), cache_dir=tmp_path)

    kinds = {finding["kind"] for finding in report.native_payload["findings"]}
    assert "data_race" in kinds, report.native_payload["findings"]
