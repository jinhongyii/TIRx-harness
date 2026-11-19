"""Probe for b6: locality-domain host APIs reachable from Python + per-SM domain ids."""
import importlib, json
from common import from_source, compile_kernel, emit, device_info
import torch

info = {"bench": "b6_probe", **device_info()}
for m in ["cuda.bindings.runtime", "cuda.bindings.driver", "cuda.cudart", "cuda"]:
    try:
        mod = importlib.import_module(m)
        info[m] = getattr(mod, "__version__", "ok")
    except Exception as e:
        info[m] = f"ERR {e!r}"[:200]
try:
    from cuda.bindings import runtime as rt
    names = [n for n in dir(rt.cudaDeviceAttr) if "ocality" in n or "Domain" in n]
    info["rt_attr_names"] = names
    info["rt_memloc_names"] = [n for n in dir(rt.cudaMemLocationType) if not n.startswith("_")]
    for n in names:
        err, v = rt.cudaDeviceGetAttribute(getattr(rt.cudaDeviceAttr, n), 0)
        info[f"attr_{n}"] = [str(err), v]
    import cuda.bindings
    info["bindings_version"] = cuda.bindings.__version__
    err, ver = rt.cudaDriverGetVersion(); info["driver"] = ver
    err, ver = rt.cudaRuntimeGetVersion(); info["runtime"] = ver
except Exception as e:
    info["rt_err"] = repr(e)[:300]
try:
    from cuda.bindings import driver as drv
    info["drv_attr_names"] = [n for n in dir(drv.CUdevice_attribute) if "OCALITY" in n or "DOMAIN" in n]
    info["drv_memloc_names"] = [n for n in dir(drv.CUmemLocationType) if not n.startswith("_")]
except Exception as e:
    info["drv_err"] = repr(e)[:300]
emit(info)

f = from_source('''
@T.function
def k(out: T.Tensor((1024, 4), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1024, block=32))
    b = T.cuda.block_idx("x")
    if T.cuda.lane_id() == 0:
        out[b, 0] = T.cast(T.cuda.mov_sreg(32, "smid"), "int64")
        out[b, 1] = T.cast(T.cuda.mov_sreg(32, "locality_domain_id"), "int64")
        out[b, 2] = T.cast(T.cuda.mov_sreg(32, "locality_domain_supplemental_sm"), "int64")
        out[b, 3] = T.cuda.mov_sreg(64, "globaltimer")
''')
try:
    ex = compile_kernel(f)
    out = torch.zeros(1024, 4, dtype=torch.int64, device="cuda")
    ex(out); torch.cuda.synchronize()
    o = out.cpu().numpy()
    sm2dom = {}
    for s, d, sup in o[:, :3]:
        sm2dom[int(s)] = (int(d), int(sup))
    doms = {}
    for s, (d, sup) in sorted(sm2dom.items()):
        doms.setdefault(d, []).append(s)
    emit({"bench": "b6_probe", "sms_seen": len(sm2dom),
          "domains": {d: {"n_sms": len(v), "sms": v} for d, v in doms.items()},
          "supplemental": sorted({s for s, (d, sup) in sm2dom.items() if sup})})
except Exception as e:
    emit({"bench": "b6_probe", "kernel_err": repr(e)[:500]})
