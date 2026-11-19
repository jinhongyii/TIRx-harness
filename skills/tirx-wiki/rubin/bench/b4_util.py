"""Helpers shared by the b4_* (G4 data movement) benchmarks.

- ``encode_tiled``: encode a CUtensorMap with the CUDA driver (libcuda) into
  host memory; returns the 128 raw bytes and a ctypes pointer that the TIRx
  executable accepts for a by-value ``T.Ptr(T.TensorMap)`` parameter (the same
  convention as tools/tests/numsim/microtests/harness.py).
- ``indent``: re-indent a generated TVMScript snippet.
"""

from __future__ import annotations

import ctypes
import textwrap

import numpy as np

CU_FLOAT32 = 7
CU_UINT8 = 0


class TensorMap:
    def __init__(self, storage, address: int):
        self._storage = storage  # keep alive
        self.address = address

    @property
    def descriptor(self):
        return ctypes.c_void_p(self.address)

    def raw(self) -> np.ndarray:
        return np.ctypeslib.as_array((ctypes.c_uint8 * 128).from_address(self.address)).copy()


def encode_tiled(ptr: int, global_shape, global_strides_bytes, box_shape, dtype: int = CU_FLOAT32,
                 l2_promotion: int = 0) -> TensorMap:
    """global_shape/box_shape innermost first; strides (bytes) for dims 1..rank-1."""
    storage = (ctypes.c_uint8 * (128 + 63))()
    addr = (ctypes.addressof(storage) + 63) & ~63
    rank = len(global_shape)
    status = ctypes.CDLL("libcuda.so.1").cuTensorMapEncodeTiled(
        ctypes.c_void_p(addr),
        ctypes.c_int(dtype),
        ctypes.c_uint(rank),
        ctypes.c_void_p(ptr),
        (ctypes.c_uint64 * rank)(*global_shape),
        (ctypes.c_uint64 * max(rank - 1, 1))(*global_strides_bytes),
        (ctypes.c_uint32 * rank)(*box_shape),
        (ctypes.c_uint32 * rank)(*([1] * rank)),
        ctypes.c_int(0),  # interleave none
        ctypes.c_int(0),  # swizzle none
        ctypes.c_int(l2_promotion),
        ctypes.c_int(0),  # oob fill zero
    )
    if status:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {status}")
    return TensorMap(storage, addr)


def indent(code: str, n: int) -> str:
    return textwrap.indent(textwrap.dedent(code).strip("\n"), " " * n)


def device_time(fn, args, tbuf, n: int = 30, warmup: int = 5, flush=None) -> dict:
    """In-kernel duration from %globaltimer stamps: each CTA writes
    tbuf[cta] = (start_ns, end_ns); duration = max(end) - min(start).
    Excludes launch overhead (the TIRx/torch launch path costs ~9 us)."""
    import statistics

    import torch

    for _ in range(warmup):
        fn(*args)
    samples = []
    for _ in range(n):
        if flush is not None:
            flush()
        fn(*args)
        torch.cuda.synchronize()
        t = tbuf.cpu().numpy().astype(np.int64)
        samples.append(float(t[:, 1].max() - t[:, 0].min()) / 1000.0)
    return {"dev_us": round(statistics.median(samples), 3), "dev_us_min": round(min(samples), 3),
            "dev_us_max": round(max(samples), 3)}


_FLUSH = None


def l2_flush():
    """Overwrite a 512 MB buffer (> 4x L2) so L2 holds no kernel data."""
    global _FLUSH
    import torch

    if _FLUSH is None:
        _FLUSH = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    _FLUSH.fill_(1)
