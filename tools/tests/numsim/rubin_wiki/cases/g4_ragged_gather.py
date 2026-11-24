"""Test cases for the Rubin wiki example ``kernels/g4_ragged_gather.py``."""

import numpy as np
from kernels.g4_ragged_gather import (
    BR,
    GROUP_ROWS,
    MAXT,
    ROW_OFF,
    TOTAL_ROWS,
    WROW,
    X_ELEMS,
    Y_ELEMS,
    G,
    K,
    _kernel,
)

from tests.numsim.rubin_wiki.case import RubinCase


def _inputs():
    from tests.numsim.microtests.harness import PairedTensorMap

    rng = np.random.default_rng(4)
    x = np.zeros(X_ELEMS, np.float32)
    x[: TOTAL_ROWS * K] = rng.standard_normal(TOTAL_ROWS * K).astype(np.float32)
    # Poison the pad so a missing zero-fill (reading the next rows) is visible.
    x[TOTAL_ROWS * K :] = np.float32(1000.0)
    return {
        # The descriptor's own base/dims are dummies: every access overrides them.
        "in_map": PairedTensorMap(
            array=np.full((BR, K), -1.0, np.float32),
            global_shape=(K, BR),
            global_strides=(K * 4,),
            box_shape=(K, BR),
            element_strides=(1, 1),
        ),
        "x_pool": x,
        "w": rng.standard_normal((G, WROW)).astype(np.float32),
        "group_rows": np.array(GROUP_ROWS, np.int32),
        "row_off": np.array(ROW_OFF, np.int32),
        "y_pool": np.full(Y_ELEMS, 7.0, np.float32),
    }


def _reference(inputs):
    x, w = inputs["x_pool"], inputs["w"]
    y = inputs["y_pool"].copy()
    for g, (rows, off) in enumerate(zip(GROUP_ROWS, ROW_OFF)):
        n_tiles = (rows + BR - 1) // BR
        slab = np.zeros((n_tiles * BR, K), np.float32)
        slab[:rows] = x[off * K : (off + rows) * K].reshape(rows, K)
        out = (slab * w[g, :K][None, :]).astype(np.float32)
        start = g * MAXT * BR * K
        y[start : start + out.size] = out.ravel()
    return {"y_pool": y}


def _reference_packed(inputs):
    """Packed output: each expert's rows land at its own row offset."""
    x, w = inputs["x_pool"], inputs["w"]
    y = inputs["y_pool"].copy()
    for g, (rows, off) in enumerate(zip(GROUP_ROWS, ROW_OFF)):
        rows_x = x[off * K : (off + rows) * K].reshape(rows, K)
        y[off * K : (off + rows) * K] = (rows_x * w[g, :K][None, :]).astype(np.float32).ravel()
    return {"y_pool": y}


CASES = [
    RubinCase(
        name="g4_ragged_gather_tma_override",
        group="G4",
        features=(
            "cp.async.bulk.tensor .override::global_address/.override::global_dim_stride (load)",
            "cp.async.bulk.tensor store .override::global_address",
            "cp.async.bulk.prefetch.tensor .override",
            "TMA load .L2::cache_hint + createpolicy evict_first",
            "cp.async.bulk.prefetch.L2 .L2::evict_last",
            "ld.global.L2::cache_hint",
            "prefetch.L1::32B.valid_addr",
            "applypriority.async.bulk .L2::evict_normal",
        ),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("y_pool",),
        reference=_reference,
        notes="ragged per-expert row counts 5/19/8; zero-fill of the ragged tail is checked "
        "against a 1000.0-poisoned pool",
    ),
    RubinCase(
        name="g4_ragged_gather_packed_store_dim_override",
        group="G4",
        features=(
            "TMA store .override::global_address.override::global_dim_stride into a packed ragged output",
        ),
        kernel=lambda: _kernel(store_dim_override=True),
        inputs=_inputs,
        outputs=("y_pool",),
        reference=_reference_packed,
        notes="SM107 clips each store at the overridden row count.",
    ),
]
