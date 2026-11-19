"""B4.1: TMA instruction-level override vs device-side tensormap rewrite vs
one host-prepared tensormap per group (MoE-style ragged gather).

Workload: G groups (experts), each owning ``rows`` token rows of K=32 fp32
(128 B) inside one packed pool. Every group is copied, tile by tile (16 rows x
32 cols = 2 KB boxes), into a tile-padded per-group output slab; rows past the
group's end must be zero-filled by TMA (the pool after the data is poisoned).

The kernel is identical across variants except for how the TMA load learns
the group's base address and row count:

- ``host``     (SM90/SM100): host encodes G descriptors (base=group rows,
  dim1=rows) into a global array; the load names ``&descs[g]`` and the tile
  coordinate (0, t*16).
- ``rewrite``  (SM90/SM100): one host descriptor; when the producer reaches a
  new group it copies the descriptor to smem, ``tensormap.replace``s the
  global_address (.alloc_large) and global_dim[1], publishes it with
  ``tensormap.cp_fenceproxy`` to a per-group global slot, acquires with
  ``fence.proxy.tensormap::generic.acquire.gpu``, then loads through the slot.
- ``override`` (SM107): one by-value descriptor; every load carries
  ``.override::global_address.override::global_dim_stride`` with the tile's
  address and the remaining row count (coordinates must be 0).

One warp per CTA, 2-stage pipeline over a flattened (group, tile) work list:
the load of item i+1 (including any per-group descriptor work) is issued
before waiting on item i, so descriptor work is partly overlapped, as in a
real producer. ``ncta=1`` = one CTA walks all groups (per-group latency);
``ncta=G`` = one group per CTA (all in parallel).
"""

from __future__ import annotations

import sys

import numpy as np

from common import compile_kernel, device_info, emit, from_source, time_launches
from b4_util import device_time, encode_tiled, indent, l2_flush

K, BR = 32, 16
TILE = K * BR
PAD = 32768 + TILE  # override needs 128 KiB accessible after the address


def kernel(variant: str, G: int, ncta: int, maxi: int, maxt: int, x_elems: int):
    if variant == "host":
        setup = ""
        load = f"""
            T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"](
                tile.ptr_to([s, 0]), descs.ptr_to([g, 0]), 0, t * {BR}, bar.ptr_to([s]))"""
    elif variant == "rewrite":
        setup = f"""
        if t == 0:
            if lane < 16:
                image[lane] = host_words[lane]
            T.cuda.warp_sync()
            if lane == 0:
                T.ptx["tensormap_replace.tile.global_address.alloc_large.shared::cta.b1024.b64"](
                    image.ptr_to([0]), T.reinterpret(x.ptr_to([row_off[g] * {K}]), ty="uint64"))
                T.ptx["tensormap_replace.tile.global_dim.shared::cta.b1024.b32"](
                    image.ptr_to([0]), 1, T.uint32(group_rows[g]))
            T.cuda.warp_sync()
            T.ptx["tensormap_cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned"](
                slots.ptr_to([g, 0]), image.ptr_to([0]))
            if lane == 0:
                T.ptx.fence.proxy.tensormap__generic.acquire.gpu(slots.ptr_to([g, 0]))"""
        load = f"""
            T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"](
                tile.ptr_to([s, 0]), slots.ptr_to([g, 0]), 0, t * {BR}, bar.ptr_to([s]))"""
    elif variant == "override":
        setup = ""
        load = f"""
            T.ptx["cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.override::global_address.override::global_dim_stride"](
                tile.ptr_to([s, 0]), T.address_of(in_map),
                T.reinterpret(x.ptr_to([(row_off[g] + t * {BR}) * {K}]), ty="uint64"),
                T.cast({K - 1}, "uint8"), T.cast(T.min(group_rows[g] - t * {BR}, {BR}) - 1, "uint8"),
                T.uint32({K * 4 // 16}), T.uint16(0), T.int32(0), T.int32(0), bar.ptr_to([s]))"""
    else:
        raise ValueError(variant)

    def issue(idx: str) -> str:
        return f"""
s = ({idx}) % 2
g = item_g[cta, {idx}]
t = item_t[cta, {idx}]
{textwrap_dedent(setup)}
if lane == 0:
    T.ptx.mbarrier.arrive.expect_tx.shared.b64(bar.ptr_to([s]), {TILE * 4})
{textwrap_dedent(load, 4)}
"""

    src = f"""
@T.function
def ragged(in_map: T.Ptr(T.TensorMap),
           descs: T.Tensor(({G}, 128), "uint8"),
           slots: T.Tensor(({G}, 128), "uint8"),
           x: T.Tensor(({x_elems},), "float32"),
           group_rows: T.Tensor(({G},), "int32"),
           row_off: T.Tensor(({G},), "int32"),
           item_g: T.Tensor(({ncta}, {maxi}), "int32"),
           item_t: T.Tensor(({ncta}, {maxi}), "int32"),
           n_items: T.Tensor(({ncta},), "int32"),
           y: T.Tensor(({G * maxt * TILE},), "float32"),
           tbuf: T.Tensor(({ncta}, 2), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={ncta}, block=32))
    cta = T.cuda.block_idx("x")
    lane = T.cuda.lane_id()
    if lane == 0:
        tbuf[cta, 0] = T.cast(T.cuda.mov_sreg(64, "globaltimer"), "int64")
    tile = T.alloc_shared((2, {TILE}), "float32", align=128)
    bar = T.alloc_shared((2,), "uint64", align=8)
    image = T.alloc_shared((16,), "uint64", align=128)
    host_words = T.decl_tensor(
        T.reinterpret(T.address_of(in_map), ty=PtrType(PrimType("uint64"), "global")),
        ty_args=[T.Tensor((16,), "uint64", scope="global")],
    )
    n = n_items[cta]
    if lane == 0:
        T.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), 1)
        T.ptx.mbarrier.init.shared.b64(bar.ptr_to([1]), 1)
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.warp_sync()
    if n > 0:
{indent(issue("0"), 8)}
    for i in T.serial({maxi}):
        if i < n:
            if i + 1 < n:
{indent(issue("i + 1"), 16)}
            sc = i % 2
            T.cuda.mbarrier_wait(bar.ptr_to([sc]), (i // 2) % 2)
            gc = item_g[cta, i]
            tc = item_t[cta, i]
            for j in T.serial({TILE // 32}):
                e = j * 32 + lane
                y[(gc * {maxt} + tc) * {TILE} + e] = tile[sc, e]
            T.ptx.fence.proxy.async_.shared__cta()
            T.cuda.warp_sync()
    if lane == 0:
        tbuf[cta, 1] = T.cast(T.cuda.mov_sreg(64, "globaltimer"), "int64")
"""
    from tvm_tirx.ir import PtrType
    from tvm_tirx.ir.type import PrimType
    import tvm_tirx
    from tvm_tirx.script import tirx as T

    return tvm_tirx.script.from_source(src, extra_vars={"T": T, "PtrType": PtrType, "PrimType": PrimType})


def textwrap_dedent(code: str, extra: int = 0) -> str:
    import textwrap

    return textwrap.indent(textwrap.dedent(code).strip("\n"), " " * extra)


def make_case(G: int, rows: int, ncta: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    # Ragged: rows per group vary in [max(1, rows/2), rows] so tails differ.
    group_rows = rng.integers(max(1, rows // 2), rows + 1, G).astype(np.int32)
    row_off = np.concatenate([[0], np.cumsum(group_rows)[:-1]]).astype(np.int32)
    total = int(group_rows.sum())
    maxt = int(max((r + BR - 1) // BR for r in group_rows))
    x_elems = total * K + PAD
    x = np.full(x_elems, 1000.0, np.float32)
    x[: total * K] = rng.standard_normal(total * K).astype(np.float32)
    items = [[] for _ in range(ncta)]
    for g in range(G):
        for t in range((int(group_rows[g]) + BR - 1) // BR):
            items[g % ncta].append((g, t))
    maxi = max(len(it) for it in items)
    item_g = np.zeros((ncta, maxi), np.int32)
    item_t = np.zeros((ncta, maxi), np.int32)
    for c, it in enumerate(items):
        for i, (g, t) in enumerate(it):
            item_g[c, i], item_t[c, i] = g, t
    n_items = np.array([len(it) for it in items], np.int32)
    ref = np.full(G * maxt * TILE, -7.0, np.float32)
    for g in range(G):
        r = int(group_rows[g])
        nt = (r + BR - 1) // BR
        slab = np.zeros((nt * BR, K), np.float32)
        slab[:r] = x[row_off[g] * K : (row_off[g] + r) * K].reshape(r, K)
        ref[g * maxt * TILE : g * maxt * TILE + slab.size] = slab.ravel()
    return dict(group_rows=group_rows, row_off=row_off, x=x, item_g=item_g, item_t=item_t,
                n_items=n_items, maxi=maxi, maxt=maxt, x_elems=x_elems, ref=ref, total=total)


def run(G: int, rows: int, ncta: int, variants, reps: int, cold: bool = False):
    import torch

    c = make_case(G, rows, ncta)
    dev = lambda a: torch.from_numpy(a).cuda()  # noqa: E731
    x = dev(c["x"])
    ptr = x.data_ptr()
    in_map = encode_tiled(ptr, (K, BR), (K * 4,), (K, BR))
    import time

    t0 = time.perf_counter()
    host_maps = [
        encode_tiled(ptr + int(c["row_off"][g]) * K * 4, (K, int(c["group_rows"][g])), (K * 4,), (K, BR))
        for g in range(G)
    ]
    descs_np = np.stack([m.raw() for m in host_maps])
    descs = dev(descs_np)
    torch.cuda.synchronize()
    host_setup_us = (time.perf_counter() - t0) * 1e6
    slots = torch.zeros((G, 128), dtype=torch.uint8, device="cuda")
    args_tail = [x, dev(c["group_rows"]), dev(c["row_off"]), dev(c["item_g"]), dev(c["item_t"]),
                 dev(c["n_items"])]
    out = {}
    for v in variants:
        try:
            fn = compile_kernel(kernel(v, G, ncta, c["maxi"], c["maxt"], c["x_elems"]))
        except Exception as e:  # noqa: BLE001
            emit({"feature": "tma_override", "variant": v, "G": G, "rows": rows, "ncta": ncta,
                  "error": f"{type(e).__name__}: {str(e)[-400:]}"})
            continue
        y = torch.full((G * c["maxt"] * TILE,), -7.0, device="cuda")
        tbuf = torch.zeros((ncta, 2), dtype=torch.int64, device="cuda")
        args = [in_map.descriptor, descs, slots, *args_tail, y, tbuf]
        fn(*args)
        torch.cuda.synchronize()
        ok = bool(np.array_equal(y.cpu().numpy(), c["ref"]))
        tm = [device_time(fn, args, tbuf, flush=l2_flush if cold else None) for _ in range(reps)]
        med = sorted(t["dev_us"] for t in tm)[len(tm) // 2]
        launch = time_launches(fn, *args)["us_median"]
        out[v] = med
        rec = {"feature": "tma_override", "variant": v, "l2_cold": cold, "G": G, "rows_max": rows, "ncta": ncta,
               "tiles": int(c["n_items"].sum()), "rows_total": c["total"], "correct": ok,
               "dev_us": med, "dev_us_runs": [t["dev_us"] for t in tm],
               "dev_ns_per_group": round(med * 1000 / G, 1), "launch_us": launch}
        if v == "host":
            rec["host_encode_upload_us"] = round(host_setup_us, 1)
        emit(rec)
    return out


def main():
    emit({"device_info": device_info()})
    quick = "--quick" in sys.argv
    if "--cold" in sys.argv:
        # L2 flushed before every launch: descriptors (host array / by-value
        # param) and data are all cold, as in the first use in a real step.
        for G in (32, 256):
            for rows in (1, 16, 128):
                for ncta in (1, G):
                    run(G, rows, ncta, ["host", "rewrite", "override"], reps=2, cold=True)
        return
    Gs = [8, 32] if quick else [8, 32, 128, 256]
    rowss = [1, 16] if quick else [1, 4, 16, 64, 128]
    for G in Gs:
        for rows in rowss:
            for ncta in sorted({1, G}):
                run(G, rows, ncta, ["host", "rewrite", "override"], reps=2 if quick else 3)


if __name__ == "__main__":
    main()
