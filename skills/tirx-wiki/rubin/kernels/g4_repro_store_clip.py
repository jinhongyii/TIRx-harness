"""Diagnostic repro (G4): does a TMA *store* with ``.override::global_dim_stride``
clip the box at the overridden dimensions on SM107?

NumSim models "not clipped" (tensor_map.rs ``with_overrides``: "Stores and
reductions with dimension overrides are not clipped at all on SM107"). In
``g4_ragged_gather_neg_store_dim_override_packed`` the GPU nevertheless
matched the clipped result, but that case is racy (neighbouring CTAs write
the same rows), so it cannot decide. This kernel is race-free: one CTA stores
an (16 x 8) box of 1.0 with the row dimension overridden to ``ROWS`` into a
7.0-filled buffer; rows >= ROWS show whether the store was clipped.
Reference = NumSim's model (full box written).
"""

import numpy as np

from kernels.case import RubinCase, from_source

K, BR, ROWS = 16, 8, 5
PAD = 32768


def _kernel():
    return from_source(f"""
@T.function
def store_clip(in_map: T.Ptr(T.TensorMap), y: T.Tensor(({PAD + BR * K},), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    lane = T.cuda.lane_id()
    tile = T.alloc_shared(({BR * K},), "float32", align=128)
    for j in T.serial({BR * K // 32}):
        tile[j * 32 + lane] = T.float32(1)
    T.ptx.fence.proxy.async_.shared__cta()
    T.cuda.warp_sync()
    if lane == 0:
        T.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.override::global_address.override::global_dim_stride"](
            T.address_of(in_map), T.reinterpret(y.ptr_to([0]), ty="uint64"),
            T.cast({K - 1}, "uint8"), T.cast({ROWS - 1}, "uint8"), T.uint32({K * 4 // 16}), T.uint16(0),
            T.int32(0), T.int32(0), tile.ptr_to([0]))
        T.ptx.cp.async_.bulk.commit_group()
        T.ptx.cp.async_.bulk.wait_group(0)
""")


def _inputs():
    from tests.numsim.microtests.harness import PairedTensorMap

    return {
        "in_map": PairedTensorMap(
            array=np.full((BR, K), -1.0, np.float32), global_shape=(K, BR),
            global_strides=(K * 4,), box_shape=(K, BR), element_strides=(1, 1),
        ),
        "y": np.full(PAD + BR * K, 7.0, np.float32),
    }


def _reference(inputs):
    y = inputs["y"].copy()
    y[: BR * K] = 1.0  # NumSim model: whole box written (no clipping)
    return {"y": y}


CASES = [
    RubinCase(
        name="g4_repro_store_dim_override_clip",
        group="G4",
        features=("diagnostic: TMA store .override::global_dim_stride clipping",),
        kernel=_kernel,
        inputs=_inputs,
        outputs=("y",),
        reference=_reference,
        notes="rows 5..7 == 1.0 -> not clipped (NumSim model); == 7.0 -> clipped",
    )
]
