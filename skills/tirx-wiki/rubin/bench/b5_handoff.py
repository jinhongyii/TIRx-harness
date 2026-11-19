"""B5a: cross-CTA hand-off latency, flag protocol vs hardware Lamport (TMA validity report).

Ping-pong between CTA 0 and CTA `peer` (one warp each, on different SMs) over a ring of N
one-shot slots per direction (no slot is reused inside a launch). Each round CTA 0 sends a
P-byte payload in slot r of `ping`; the peer receives it and forwards the same bytes in slot r
of `pong`; CTA 0 receives it and checks it bit-exactly. CTA 0 times N round trips with
%globaltimer and %clock64.

Variants (everything else identical; payload stores are single 16-byte `st.global.b128`):
- flag:     send = b128 stores; bar.warp.sync; lane0 `st.release.gpu` flag[r]=1.
            recv = lane0 spins `ld.acquire.gpu` on flag[r]; bar.warp.sync; `ld.relaxed.gpu.v4` data.
- swlamport: no flag; slots pre-filled with -0.0. recv = each lane spins `ld.relaxed.gpu.v4` on its
            own 16-byte chunks until no word is the sentinel (the software Lamport check in registers).
- hwlamport: no flag; slots pre-filled with -0.0. recv = lane0 issues
            `cp.async.bulk ... .mbarrier::report::validity::per_16bytes::80000000` into smem on a
            `mbarrier.init.layout::v1` barrier, waits the phase, reads the report with
            `mbarrier.test_wait.parity.phase_type::primary`, and re-issues the copy until valid.
            Lanes then read smem (`ld.shared.v4`) and `fence.proxy.async.shared::cta` before the next copy.
Both Lamport variants re-arm a consumed slot with -0.0 (and the flag variant resets the consumed flag)
right after their own next send, i.e. off the critical path, so the next launch starts clean.

Usage: python b5_handoff.py [quick]
"""

import sys

import numpy as np

from common import compile_kernel, device_info, emit, from_source

SENT = 0x80000000
LIMIT = 1 << 22
_DUMP = False  # spin guard: a broken protocol reports errors instead of hanging


def _kernel(mode: str, P: int, N: int, G: int):
    E = P // 4
    C = P // 16
    KPL = (C + 31) // 32
    lam = mode == "hwlamport"

    def send(buf, slot, src):
        # src: "gen" (CTA0 generates) or "reg" (forward v[]) or "smem"
        if src == "gen":
            vals = "".join(
                "\n" + 
                f"                    v[{e}] = T.reinterpret(T.cast({slot} * {E} + c * 4 + {e} + 1, \"float32\"), ty=\"uint32\")"
                for e in range(4))
        elif src == "smem":
            vals = "\n                    T.ptx[\"ld.shared.v4.u32\"](v[0], v[1], v[2], v[3], sm.ptr_to([c * 4]))"
        else:
            vals = ""
        return vals + f"""
                    T.ptx.mov.b128(pk[0], v[0], v[1], v[2], v[3])
                    T.ptx["st.global.b128"]({buf}.ptr_to([({slot}) * {E} + c * 4]), pk[0])"""

    def rearm(buf, slot, flag_idx):
        if mode == "flag":
            return f"""
            if lane == 0:
                T.ptx["st.relaxed.gpu.global.s32"](flags.ptr_to([{flag_idx}]), T.int32(0))"""
        return f"""
            for k in T.serial({KPL}):
                c = k * 32 + lane
                if c < {C}:
                    T.ptx.mov.b128(pk[0], T.uint32({SENT}), T.uint32({SENT}), T.uint32({SENT}), T.uint32({SENT}))
                    T.ptx["st.global.b128"]({buf}.ptr_to([({slot}) * {E} + c * 4]), pk[0])"""

    def wait_flag(flag_idx):
        return f"""
            if lane == 0:
                s[0] = T.int32(0)
                spins[0] = T.int32(0)
                while s[0] == T.int32(0) and spins[0] < {LIMIT}:
                    T.ptx["ld.acquire.gpu.global.s32"](s[0], flags.ptr_to([{flag_idx}]))
                    spins[0] = spins[0] + 1
                if s[0] == T.int32(0):
                    err[0] = err[0] + 1000000
            T.cuda.warp_sync()"""

    def hw_recv(buf, slot):
        return f"""
            if lane == 0:
                done[0] = T.uint32(0)
                spins[0] = T.int32(0)
                while done[0] == T.uint32(0) and spins[0] < {LIMIT}:
                    T.ptx.mbarrier.arrive.expect_tx.shared.b64(bar.ptr_to([0]), {P})
                    T.ptx["cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.mbarrier::report::validity::per_16bytes::80000000"](
                        sm.ptr_to([0]), {buf}.ptr_to([{slot} * {E}]), T.uint32({P}), bar.ptr_to([0]))
                    T.cuda.mbarrier_wait(bar.ptr_to([0]), phase[0])
                    T.ptx["mbarrier.test_wait.parity.phase_type::primary.shared.b64"](
                        ready[0], report[0], bar.ptr_to([0]), phase[0])
                    if report[0] == T.uint32(0):
                        done[0] = T.uint32(1)
                    phase[0] = phase[0] ^ T.uint32(1)
                    spins[0] = spins[0] + 1
                tries[0] = tries[0] + T.int64(spins[0])
                if done[0] == T.uint32(0):
                    err[0] = err[0] + 1000000
            T.cuda.warp_sync()"""

    def load_chunk(buf, slot):
        # loads chunk c of buf[slot] into v[0..3]
        if mode == "flag":
            return f"""
                    T.ptx["ld.relaxed.gpu.global.v4.u32"](v[0], v[1], v[2], v[3], {buf}.ptr_to([({slot}) * {E} + c * 4]))"""
        if mode == "swlamport":
            return f"""
                    ok[0] = T.int32(0)
                    spins[0] = T.int32(0)
                    while ok[0] == T.int32(0) and spins[0] < {LIMIT}:
                        T.ptx["ld.relaxed.gpu.global.v4.u32"](v[0], v[1], v[2], v[3], {buf}.ptr_to([({slot}) * {E} + c * 4]))
                        if v[0] != T.uint32({SENT}) and v[1] != T.uint32({SENT}) and v[2] != T.uint32({SENT}) and v[3] != T.uint32({SENT}):
                            ok[0] = T.int32(1)
                        spins[0] = spins[0] + 1
                    tries[0] = tries[0] + T.int64(spins[0])"""
        return """
                    T.ptx["ld.shared.v4.u32"](v[0], v[1], v[2], v[3], sm.ptr_to([c * 4]))"""

    # ---- CTA 0 ---------------------------------------------------------
    send_ping = f"""
            for k in T.serial({KPL}):
                c = k * 32 + lane
                if c < {C}:{send("ping", "r", "gen")}"""
    if mode == "flag":
        send_ping += """
            T.cuda.warp_sync()
            if lane == 0:
                T.ptx["st.release.gpu.global.s32"](flags.ptr_to([r]), T.int32(1))"""
    recv_pong = (wait_flag(f"{N} + r") if mode == "flag" else "") + (hw_recv("pong", "r") if lam else "")
    recv_pong += f"""
            for k in T.serial({KPL}):
                c = k * 32 + lane
                if c < {C}:{load_chunk("pong", "r")}
                    for e in T.serial(4):
                        if v[e] != T.reinterpret(T.cast(r * {E} + c * 4 + e + 1, "float32"), ty="uint32"):
                            err[0] = err[0] + 1"""
    if lam:
        recv_pong += """
            T.ptx.fence.proxy.async_.shared__cta()
            T.cuda.warp_sync()"""
    cta0_loop = f"""
        for r in T.serial({N}):{send_ping}
            if r > 0:{rearm("pong", "r - 1", f"{N} + r - 1").replace(chr(10), chr(10) + "    ")}{recv_pong}
        {rearm("pong", N - 1, 2 * N - 1).replace(chr(10) + "            ", chr(10) + "        ")}"""

    # ---- peer ----------------------------------------------------------
    recv_ping = (wait_flag("r") if mode == "flag" else "") + (hw_recv("ping", "r") if lam else "")
    fwd_src = "smem" if lam else "reg"
    fwd = f"""
            for k in T.serial({KPL}):
                c = k * 32 + lane
                if c < {C}:{"" if lam else load_chunk("ping", "r")}{send("pong", "r", fwd_src)}"""
    if lam:
        fwd += """
            T.ptx.fence.proxy.async_.shared__cta()"""
    if mode == "flag":
        fwd += f"""
            T.cuda.warp_sync()
            if lane == 0:
                T.ptx["st.release.gpu.global.s32"](flags.ptr_to([{N} + r]), T.int32(1))"""
    peer_loop = f"""
        for r in T.serial({N}):{recv_ping}{fwd}{rearm("ping", "r", "r")}
            T.cuda.warp_sync()"""

    src = f"""
@T.function
def handoff(ping: T.Tensor(({N * E},), "int32"), pong: T.Tensor(({N * E},), "int32"),
            flags: T.Tensor(({2 * N},), "int32"), cfg: T.Tensor((1,), "int32"),
            res: T.Tensor(({G}, 8), "int64")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid={G}, block=32))
    b = T.cuda.block_idx("x")
    lane = T.cuda.lane_id()
    sm = T.alloc_shared(({max(E, 4)},), "uint32", align=128)
    bar = T.alloc_shared((1,), "uint64", align=8)
    v = T.alloc_local((4,), "uint32")
    pk = T.alloc_local((1,), "uint128")
    s = T.alloc_local((1,), "int32")
    ok = T.alloc_local((1,), "int32")
    spins = T.alloc_local((1,), "int32")
    err = T.alloc_local((1,), "int64")
    tries = T.alloc_local((1,), "int64")
    ready = T.alloc_local((1,), "uint32")
    report = T.alloc_local((1,), "uint32")
    phase = T.alloc_local((1,), "uint32")
    done = T.alloc_local((1,), "uint32")
    t0 = T.alloc_local((1,), "int64")
    k0 = T.alloc_local((1,), "int64")
    peer = cfg[0]
    if b == 0 or b == peer:
        if lane == 0:
            T.ptx["mbarrier.init.layout::v1.shared.b64"](bar.ptr_to([0]), 1)
        T.ptx.fence.mbarrier_init.release.cluster()
        T.cuda.warp_sync()
        err[0] = T.int64(0)
        tries[0] = T.int64(0)
        phase[0] = T.uint32(0)
        t0[0] = T.cuda.mov_sreg(64, "globaltimer")
        k0[0] = T.cuda.mov_sreg(64, "clock64")
    if b == 0:{cta0_loop}
    if b == peer:{peer_loop}
    if b == 0 or b == peer:
        T.cuda.warp_sync()
        err[0] = T.cuda.warp_reduce(err[0], "sum")
        if lane == 0:
            res[b, 0] = T.cuda.mov_sreg(64, "globaltimer") - t0[0]
            res[b, 1] = T.cuda.mov_sreg(64, "clock64") - k0[0]
            res[b, 2] = err[0]
            res[b, 3] = tries[0]
            res[b, 4] = T.cast(T.cuda.mov_sreg(32, "smid"), "int64")
            res[b, 5] = T.cast(T.cuda.mov_sreg(32, "locality_domain_id"), "int64")
"""
    if _DUMP:
        print(src)
    return from_source(src)


def run(mode, P, N, G, peers, reps=5):
    ex = compile_kernel(_kernel(mode, P, N, G))
    E = P // 4
    import torch

    ping = torch.from_numpy(np.full(N * E, SENT, np.uint32).view(np.int32)).cuda()
    pong = ping.clone()
    flags = torch.zeros(2 * N, dtype=torch.int32, device="cuda")
    out = []
    for peer in peers:
        cfg = torch.tensor([peer], dtype=torch.int32, device="cuda")
        samples = []
        for it in range(reps + 1):
            res = torch.zeros(G, 8, dtype=torch.int64, device="cuda")
            ex(ping, pong, flags, cfg, res)
            torch.cuda.synchronize()
            r = res.cpu().numpy()
            if it == 0:
                continue  # warm-up (first-touch, JIT)
            samples.append(r)
        ns = np.array([s[0, 0] for s in samples]) / N
        cyc = np.array([s[0, 1] for s in samples]) / N
        errs = int(sum(s[0, 2] + s[peer, 2] for s in samples))
        tries0 = np.array([s[0, 3] for s in samples]) / N
        triesp = np.array([s[peer, 3] for s in samples]) / N
        rec = {
            "bench": "b5_handoff", "feature": "hw_lamport_validity_report", "variant": mode,
            "payload_B": P, "rounds": N, "peer": peer,
            "sm0": int(samples[0][0, 4]), "dom0": int(samples[0][0, 5]),
            "smp": int(samples[0][peer, 4]), "domp": int(samples[0][peer, 5]),
            "rtt_ns_median": round(float(np.median(ns)), 1), "rtt_ns_min": round(float(ns.min()), 1),
            "rtt_ns_max": round(float(ns.max()), 1), "rtt_cycles_median": round(float(np.median(cyc)), 1),
            "tries_per_round_cta0": round(float(np.median(tries0)), 2),
            "tries_per_round_peer": round(float(np.median(triesp)), 2),
            "correct": errs == 0, "errors": errs,
        }
        emit(rec)
        out.append(rec)
    return out


if __name__ == "__main__":
    import torch

    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
    emit({"bench": "b5_handoff", **device_info()})
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    G = sms
    N = 200 if quick else 1000
    sizes = [64, 4096] if quick else [64, 256, 1024, 4096]
    peers = [1, 2] if quick else [1, 2, 3, 4, 100, 101]
    for P in sizes:
        for mode in ("flag", "swlamport", "hwlamport"):
            run(mode, P, N, G, peers)
