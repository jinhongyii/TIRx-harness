"""B4.2: TMA multicast of a shared B tile stream inside a cluster.

Every CTA of a cluster of NC CTAs consumes the same stream of B tiles
(KT steps x 8 KB = 32 rows x 64 fp32). Variants (same kernel otherwise):

- ``local``: each CTA TMA-loads the whole 8 KB tile itself (NC L2 reads of it
  per cluster); stage release is a local arrive (empty count 1).
- ``mc16``:  CTA r loads rows [r*32/NC, (r+1)*32/NC) and multicasts them to all
  NC CTAs with the SM90/SM100 16-bit mask form ``.multicast::cluster``.
- ``mc32``:  same with SM107's ``.multicast::cluster::32b`` (32-bit mask).
  Both multicast forms release a stage to all NC producers with the SM107
  ``mbarrier.arrive...multicast::cluster::32b`` (empty count NC).

Warp 0 = producer, warp 1 = consumer (reads a 32-element checksum column per
tile, so the data is used and checked), 4-stage ring. The grid has ``ncl``
clusters, all reading the same B (L2-resident), so with many clusters the
non-multicast variant is bound by L2->SM bandwidth.

Also: cluster-size probe (16 and 32) through TIRx and directly through the
CUDA driver (cuda.bindings) with cuOccupancyMaxPotentialClusterSize.
"""

from __future__ import annotations

import sys
import traceback

import numpy as np

from common import compile_kernel, device_info, emit, from_source
from b4_util import device_time, encode_tiled

N = 64  # fp32 columns -> 256-byte rows
KB = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--kb=")), 32))  # rows per tile (32 -> 8 KB)
STAGES = 4
TILE = N * KB


def kernel(variant: str, nc: int, ncl: int, kt_steps: int, nonportable: bool = False, STAGES: int = STAGES):
    mask = (1 << nc) - 1
    slice_rows = KB // nc if variant.startswith("mc") else KB
    if variant in ("local", "local_mcarrive", "local_mcarrive_relaxed"):
        load = f"""T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"](
                    b_st.ptr_to([s, 0]), T.address_of(full_map), 0, kt * {KB}, full.ptr_to([s]))"""
        release = "T.ptx.mbarrier.arrive.shared.b64(empty.ptr_to([s]))"
        if variant == "local_mcarrive":
            # diagnostic: local loads, but the release uses the SM107 multicast
            # arrive (.release.cluster) aimed at this CTA only.
            release = ('T.ptx["mbarrier.arrive.release.cluster.shared::cluster.multicast::cluster::32b.b64"]'
                       "(empty.ptr_to([s]), T.uint32(1), T.uint32(1) << T.cast(r, 'uint32'))")
        if variant == "local_mcarrive_relaxed":
            release = ('T.ptx["mbarrier.arrive.relaxed.cluster.shared::cluster.multicast::cluster::32b.b64"]'
                       "(empty.ptr_to([s]), T.uint32(1), T.uint32(1) << T.cast(r, 'uint32'))")
        empty_count = 1
    else:
        mc = "multicast::cluster::32b" if variant.startswith("mc32") else "multicast::cluster"
        mask_ty = "uint32" if variant.startswith("mc32") else "uint16"
        load = f"""T.ptx["cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.{mc}"](
                    b_st.ptr_to([s, r * {slice_rows * N}]), T.address_of(slice_map), 0, kt * {KB} + r * {slice_rows},
                    full.ptr_to([s]), T.{mask_ty}({mask}))"""
        sem = "relaxed" if variant.endswith("_relaxed") else "release"
        release = (f'T.ptx["mbarrier.arrive.{sem}.cluster.shared::cluster.multicast::cluster::32b.b64"]'
                   f"(empty.ptr_to([s]), T.uint32(1), T.uint32({mask}))")
        if variant.endswith("_remote"):
            # SM90/SM100 way: lane j < NC arrives on CTA j's empty barrier (mapa + remote arrive).
            release = None
        empty_count = nc
    extra = ', portable_cluster_size_mode="allow_non_portable"' if nonportable else ""
    if release is None:
        release_block = f"""if lane < {nc}:
                T.ptx.mapa.shared__cluster.u32(rb[0], T.cast(T.cuda.cvta_generic_to_shared(empty.ptr_to([s])), "uint32"), T.cast(lane, "uint32"))
                T.ptx["mbarrier.arrive.release.cluster.shared::cluster.b64"](rb[0], T.uint32(1))"""
    else:
        release_block = f"""if lane == 0:
                {release}"""
    return from_source(f"""
@T.function
def mc_stream(full_map: T.Ptr(T.TensorMap), slice_map: T.Ptr(T.TensorMap),
              chk: T.Tensor(({ncl * nc}, 32), "float32"),
              tbuf: T.Tensor(({ncl * nc}, 2), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={ncl * nc}, block=64, cluster={nc}{extra}))
    cta = T.cuda.block_idx("x")
    r = T.cuda.cluster_cta_id("x")
    warp = T.cuda.warp_id()
    lane = T.cuda.lane_id()
    if warp == 0 and lane == 0:
        tbuf[cta, 0] = T.cast(T.cuda.mov_sreg(64, "globaltimer"), "int64")
    b_st = T.alloc_shared(({STAGES}, {TILE}), "float32", align=128)
    full = T.alloc_shared(({STAGES},), "uint64", align=8)
    empty = T.alloc_shared(({STAGES},), "uint64", align=8)
    acc = T.alloc_local((1,), "float32")
    rb = T.alloc_local((1,), "uint32")
    if warp == 0 and lane == 0:
        for s in T.serial({STAGES}):
            T.ptx.mbarrier.init.shared.b64(full.ptr_to([s]), 1)
            T.ptx.mbarrier.init.shared.b64(empty.ptr_to([s]), {empty_count})
    T.ptx.fence.mbarrier_init.release.cluster()
    T.cuda.cluster_sync()
    if warp == 0:
        if lane == 0:
            for kt in T.serial({kt_steps}):
                s = kt % {STAGES}
                if kt >= {STAGES}:
                    T.cuda.mbarrier_wait(empty.ptr_to([s]), ((kt // {STAGES}) - 1) % 2)
                T.ptx.mbarrier.arrive.expect_tx.shared.b64(full.ptr_to([s]), {TILE * 4})
                {load}
    else:
        acc[0] = T.float32(0)
        for kt in T.serial({kt_steps}):
            s = kt % {STAGES}
            T.cuda.mbarrier_wait(full.ptr_to([s]), (kt // {STAGES}) % 2)
            acc[0] = acc[0] + b_st[s, lane * {(KB // 32) * N} + kt % {N}]
            T.ptx.fence.proxy.async_.shared__cta()
            T.cuda.warp_sync()
            {release_block}
        chk[cta, lane] = acc[0]
    T.cuda.cluster_sync()
    if warp == 0 and lane == 0:
        tbuf[cta, 1] = T.cast(T.cuda.mov_sreg(64, "globaltimer"), "int64")
""")


def run_variant(variant, nc, ncl, kt_steps, b, maps, nonportable=False, timed=True, stages=STAGES):
    import torch

    fn = compile_kernel(kernel(variant, nc, ncl, kt_steps, nonportable, stages))
    chk = torch.zeros((ncl * nc, 32), dtype=torch.float32, device="cuda")
    tbuf = torch.zeros((ncl * nc, 2), dtype=torch.int64, device="cuda")
    full_map, slice_maps = maps
    args = [full_map.descriptor, slice_maps[nc].descriptor, chk, tbuf]
    fn(*args)
    torch.cuda.synchronize()
    bn = b.cpu().numpy().reshape(-1, KB, N)[:kt_steps]
    kt = np.arange(kt_steps)
    ref = bn[kt, :: KB // 32, kt % N].astype(np.float64).sum(0).astype(np.float32)  # (32,)
    ok = bool(np.allclose(chk.cpu().numpy(), ref[None, :], rtol=1e-5, atol=1e-3))
    if not timed:
        return ok, None
    return ok, device_time(fn, args, tbuf, n=20)


def cluster_probe(b, maps):
    # 1) TIRx launch at cluster 16 / 32.
    for nc in (16, 32):
        for nonportable in (False, True):
            rec = {"feature": "multicast32", "probe": "tirx_launch", "cluster": nc, "nonportable": nonportable}
            try:
                ok, _ = run_variant("mc32", nc, 1, 64, b, maps, nonportable=nonportable, timed=False)
                rec.update(launched=True, correct=ok)
            except Exception as e:  # noqa: BLE001
                msg = [ln for ln in str(e).splitlines() if "rror" in ln or "CUDA" in ln]
                rec.update(launched=False, error=f"{type(e).__name__}: {' | '.join(msg)[:600]}")
            emit(rec)
    # 2) Driver-level probe with a trivial kernel (independent of TIRx).
    try:
        from cuda.bindings import driver as cu, nvrtc

        def chk(res):
            err = res[0]
            if int(err) != 0:
                raise RuntimeError(str(err))
            return res[1:] if len(res) > 2 else (res[1] if len(res) == 2 else None)

        cu.cuInit(0)
        dev = chk(cu.cuDeviceGet(0))
        ctx = chk(cu.cuDevicePrimaryCtxRetain(dev))
        cu.cuCtxSetCurrent(ctx)
        src = b'extern "C" __global__ void k(int *p){ if (threadIdx.x==0) atomicAdd(p, 1); }'
        prog = chk(nvrtc.nvrtcCreateProgram(src, b"k.cu", 0, [], []))
        major, minor = chk(cu.cuDeviceComputeCapability(dev)) if hasattr(cu, "cuDeviceComputeCapability") else (10, 7)
        opts = [b"--gpu-architecture=sm_107a"]
        r = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        size = chk(nvrtc.nvrtcGetCUBINSize(prog))
        cubin = b" " * size
        nvrtc.nvrtcGetCUBIN(prog, cubin)
        mod = chk(cu.cuModuleLoadData(cubin))
        fn = chk(cu.cuModuleGetFunction(mod, b"k"))
        for allow in (0, 1):
            res = cu.cuFuncSetAttribute(
                fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, allow)
            for blk in (64, 1024):
                cfg = cu.CUlaunchConfig()
                cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = 64, 1, 1
                cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = blk, 1, 1
                cfg.sharedMemBytes = 0
                cfg.numAttrs = 0
                mx = cu.cuOccupancyMaxPotentialClusterSize(fn, cfg)
                emit({"feature": "multicast32", "probe": "cuOccupancyMaxPotentialClusterSize",
                      "non_portable_allowed": allow, "set_attr": str(res[0]), "block": blk,
                      "result": str(mx[0]), "max_cluster": mx[1] if len(mx) > 1 else None})
            # try actual launches at 8/16/32
            for nc in (8, 16, 24, 28, 32):
                attr = cu.CUlaunchAttribute()
                attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
                attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z = nc, 1, 1
                cfg = cu.CUlaunchConfig()
                cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = 64, 1, 1
                cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 64, 1, 1
                cfg.sharedMemBytes = 0
                cfg.numAttrs = 1
                cfg.attrs = [attr]
                buf = chk(cu.cuMemAlloc(4))
                cu.cuMemsetD32(buf, 0, 1)
                pbuf = np.array([int(buf)], dtype=np.uint64)
                params = np.array([pbuf.ctypes.data], dtype=np.uint64)
                lr = cu.cuLaunchKernelEx(cfg, fn, params.ctypes.data, 0)
                sr = cu.cuCtxSynchronize()
                out = np.zeros(1, np.int32)
                cu.cuMemcpyDtoH(out.ctypes.data, buf, 4)
                cu.cuMemFree(buf)
                emit({"feature": "multicast32", "probe": "driver_launch", "non_portable_allowed": allow,
                      "cluster": nc, "launch": str(lr[0]), "sync": str(sr[0]), "blocks_ran": int(out[0])})
    except Exception:  # noqa: BLE001
        emit({"feature": "multicast32", "probe": "driver", "error": traceback.format_exc()[-1500:]})


def main():
    import torch

    info = device_info()
    emit({"device_info": info})
    kt_steps = 256
    torch.manual_seed(0)
    b = torch.randint(-4, 5, (kt_steps * KB, N), device="cuda").float()
    ptr = b.data_ptr()
    full_map = encode_tiled(ptr, (N, kt_steps * KB), (N * 4,), (N, KB))
    slice_maps = {nc: encode_tiled(ptr, (N, kt_steps * KB), (N * 4,), (N, KB // nc)) for nc in (8, 16, 32)}
    slice_maps[1] = full_map
    maps = (full_map, slice_maps)
    if "--noprobe" in sys.argv:
        pass
    if "--probe" in sys.argv:
        cluster_probe(b, maps)
        return
    nc = 8
    max_ncl = info["sms"] // nc
    stage_list = [int(a.split("=")[1]) for a in sys.argv if a.startswith("--stages=")] or [4, 8, 16]
    for stages in stage_list:
      for ncl in (1, max_ncl):
        for variant in [a.split("=")[1] for a in sys.argv if a.startswith("--variants=")] and [a.split("=")[1] for a in sys.argv if a.startswith("--variants=")][0].split(",") or ("local", "mc16", "mc32"):
            try:
                ok, t = run_variant(variant, nc, ncl, kt_steps, b, maps, stages=stages)
            except Exception as e:  # noqa: BLE001
                emit({"feature": "multicast32", "variant": variant, "ncl": ncl, "error": str(e)[-400:]})
                continue
            ctas = ncl * nc
            smem_bytes = ctas * kt_steps * TILE * 4
            l2_bytes = smem_bytes if variant.startswith("local") else smem_bytes // nc
            emit({"feature": "multicast32", "variant": variant, "kb_rows": KB, "stages": stages, "cluster": nc, "clusters": ncl, "ctas": ctas,
                  "kt_steps": kt_steps, "tile_bytes": TILE * 4, "correct": ok, **t,
                  "smem_fill_GBps": round(smem_bytes / (t["dev_us"] * 1e3), 1),
                  "l2_read_GBps": round(l2_bytes / (t["dev_us"] * 1e3), 1),
                  "l2_read_MB": round(l2_bytes / 1e6, 2)})
    if "--noprobe" not in sys.argv:
        cluster_probe(b, maps)


if __name__ == "__main__":
    main()
