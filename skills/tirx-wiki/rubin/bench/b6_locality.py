"""B6: locality domains — read bandwidth from own-domain vs other-domain memory.

Host: queries CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT and allocates one buffer per domain with
cuMemCreate(location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN, localized = {dev, domain})
(cuda-python ``cuda.bindings.driver``), verified with CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL.
Buffer d is filled with the int32 value d+1.

Kernel: G CTAs x 512 threads, each CTA streams its own contiguous S/G slice with unrolled
``ld.global.v4.u32`` and sums the words. Which buffer a CTA reads is picked in-kernel from
``%locality_domain_id`` (mode local: own domain; remote: the other domain; buf0/buf1: everyone the
same buffer). ``active`` restricts the work to CTAs of one domain (others exit) to isolate one
domain's path. The per-thread sums prove which buffer each CTA actually read (correct flag).
A baseline uses two ordinary (non-localized) torch allocations.
Usage: python b6_locality.py
"""

import numpy as np

from common import compile_kernel, device_info, emit, from_source, time_launches

BLOCK = 512
U = 4  # v4 loads in flight per thread per step


def _kernel(G: int, per_cta_words: int):
    NW = G * per_cta_words
    steps = per_cta_words // (BLOCK * 4 * U)
    assert steps * BLOCK * 4 * U == per_cta_words

    def loop(buf):
        loads = "\n".join(
            f"                T.ptx[\"ld.global.v4.u32\"](v[{4*u}], v[{4*u+1}], v[{4*u+2}], v[{4*u+3}], "
            f"{buf}.ptr_to([base + (it * {U} + {u}) * {BLOCK * 4} + tid * 4]))" for u in range(U))
        return f"""
            for it in T.serial({steps}):
{loads}
                for j in T.serial({4 * U}):
                    acc[0] = acc[0] + v[j]"""

    return from_source(f"""
@T.function
def ldom_read(b0: T.Tensor(({NW},), "int32"), b1: T.Tensor(({NW},), "int32"),
              cfg: T.Tensor((2,), "int32"), out: T.Tensor(({G}, {BLOCK}), "int32"),
              dom: T.Tensor(({G}, 2), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={G}, block={BLOCK}))
    cta = T.cuda.block_idx("x")
    tid = T.cuda.thread_idx("x")
    v = T.alloc_local(({4 * U},), "uint32")
    acc = T.alloc_local((1,), "uint32")
    d = T.cuda.mov_sreg(32, "locality_domain_id")
    mode = cfg[0]
    act = cfg[1]
    sel = T.if_then_else(mode == 0, d, T.if_then_else(mode == 1, 1 - d, mode - 2))
    base = cta * {per_cta_words}
    acc[0] = T.uint32(0)
    if act < 0 or act == d:
        if sel == 0:{loop("b0")}
        else:{loop("b1")}
    out[cta, tid] = T.cast(acc[0], "int32")
    if tid == 0:
        dom[cta, 0] = d
        dom[cta, 1] = T.cuda.mov_sreg(32, "smid")
""")


class _Dev:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {"shape": (nbytes // 4,), "typestr": "<i4", "data": (ptr, False),
                                         "version": 3, "strides": None}


def _check(err, what):
    if int(err) != 0:
        raise RuntimeError(f"{what}: {err}")


def alloc_domain(nbytes, domain, dev=0):
    from cuda.bindings import driver as drv

    prop = drv.CUmemAllocationProp()
    prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
    prop.location.localized.deviceId = dev
    prop.location.localized.localityDomainId = domain
    err, gran = drv.cuMemGetAllocationGranularity(
        prop, drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
    _check(err, "granularity")
    size = (nbytes + gran - 1) // gran * gran
    err, handle = drv.cuMemCreate(size, prop, 0)
    _check(err, "cuMemCreate(locality domain)")
    err, ptr = drv.cuMemAddressReserve(size, 0, 0, 0)
    _check(err, "reserve")
    _check(drv.cuMemMap(ptr, size, 0, handle, 0)[0], "map")
    acc = drv.CUmemAccessDesc()
    acc.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    acc.location.id = dev
    acc.flags = drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    _check(drv.cuMemSetAccess(ptr, size, [acc], 1)[0], "setaccess")
    err, ordinal = drv.cuPointerGetAttribute(
        drv.CUpointer_attribute.CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL, ptr)
    return int(ptr), size, (str(err), ordinal)


def main():
    import torch
    from cuda.bindings import driver as drv

    torch.cuda.init()
    torch.zeros(1, device="cuda")
    info = device_info()
    err, n_dom = drv.cuDeviceGetAttribute(drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT, 0)
    err2, n_sm = drv.cuDeviceGetAttribute(
        drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT, 0)
    emit({"bench": "b6_locality", **info, "locality_domains": n_dom, "sms_per_domain": n_sm})
    sms = info["sms"]
    G = 2 * sms
    per_cta_words = 80 * BLOCK * 4 * U  # 2.5 MiB per CTA -> 1000 MiB per buffer at G=400
    nbytes = G * per_cta_words * 4
    ex = compile_kernel(_kernel(G, per_cta_words))

    bufs = {}
    try:
        for d in range(n_dom):
            ptr, size, ordinal = alloc_domain(nbytes, d)
            t = torch.as_tensor(_Dev(ptr, nbytes), device="cuda")
            t.fill_(d + 1)
            bufs[d] = t
            emit({"bench": "b6_locality", "alloc": "cuMemCreate DEVICE_LOCALITY_DOMAIN", "domain": d,
                  "bytes": size, "pointer_locality_ordinal": ordinal})
    except Exception as e:  # noqa: BLE001
        emit({"bench": "b6_locality", "alloc_error": repr(e)[:400]})
    plain = [torch.full((nbytes // 4,), d + 1, dtype=torch.int32, device="cuda") for d in range(2)]
    sets = [("plain_cudaMalloc", plain)]
    if len(bufs) == 2:
        sets.insert(0, ("localized", [bufs[0], bufs[1]]))
    torch.cuda.synchronize()
    for alloc_name, (b0, b1) in sets:
        for mode_name, mode in (("local", 0), ("remote", 1), ("all_buf0", 2), ("all_buf1", 3)):
            for active in (-1, 0, 1):
                cfg = torch.tensor([mode, active], dtype=torch.int32, device="cuda")
                out = torch.zeros(G, BLOCK, dtype=torch.int32, device="cuda")
                dom = torch.zeros(G, 2, dtype=torch.int32, device="cuda")
                ex(b0, b1, cfg, out, dom)
                torch.cuda.synchronize()
                t = time_launches(ex, b0, b1, cfg, out, dom, warmup=3, iters=10, repeats=5)
                ex(b0, b1, cfg, out, dom)
                torch.cuda.synchronize()
                dd = dom.cpu().numpy()
                o = out.cpu().numpy()
                d_of = dd[:, 0]
                is_act = (d_of == active) if active >= 0 else np.ones(G, bool)
                sel = {0: d_of, 1: 1 - d_of, 2: np.zeros(G, int), 3: np.ones(G, int)}[mode]
                words_per_thread = per_cta_words // BLOCK
                exp = np.where(is_act, words_per_thread * (sel + 1), 0)[:, None]
                ok = bool((o == exp).all())
                read_bytes = int(is_act.sum()) * per_cta_words * 4
                emit({"bench": "b6_locality", "feature": "locality_domain", "alloc": alloc_name,
                      "variant": mode_name, "active_domain": active, "grid": G, "block": BLOCK,
                      "ctas_active": int(is_act.sum()),
                      "ctas_per_domain": [int((d_of == k).sum()) for k in range(n_dom)],
                      "bytes": read_bytes, **t,
                      "GBps": round(read_bytes / (t["us_median"] * 1e-6) / 1e9, 1), "correct": ok})


if __name__ == "__main__":
    main()
