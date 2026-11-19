"""Run the Rubin representative kernels through the TIRx-harness checkers.

Usage (from a TIRx-harness checkout with ``tirx-harness`` installed)::

    PYTHONPATH=<repo>/tools:<repo>/skills/tirx-wiki/rubin \
        python skills/tirx-wiki/rubin/run_checks.py [--gpu] [--json out.json] [pattern ...]

For every case it runs Synccheck, Racecheck and NumSim and compares NumSim's
outputs with the case's NumPy reference. ``--gpu`` additionally compiles and
launches the kernel on the active CUDA device (an SM107 GPU for these cases),
compares the GPU outputs with the reference, and compares GPU with NumSim
byte for byte. The GPU path reuses ``tests/numsim/microtests/harness.py``
from the TIRx-harness source tree, so ``<repo>/tools`` must be importable.
"""

from __future__ import annotations

import argparse
import importlib
import json
import pkgutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from kernels.case import RubinCase  # noqa: E402


def _load_cases(patterns: list[str]) -> list[RubinCase]:
    import kernels

    cases: list[RubinCase] = []
    for info in sorted(pkgutil.iter_modules(kernels.__path__), key=lambda i: i.name):
        if not info.name.startswith("g"):
            continue
        module = importlib.import_module(f"kernels.{info.name}")
        cases.extend(getattr(module, "CASES", ()))
    if patterns:
        cases = [c for c in cases if any(p in c.name or p == c.group for p in patterns)]
    return cases


def _with_arch(kernel, arch: str):
    return kernel.with_attr("backend_config", json.dumps({"cuda": {"arch": arch}}))


def _numsim_bindings(inputs):
    from tests.numsim.microtests.harness import (
        PairedBuffer,
        PairedTensorMap,
        _numsim_tensor_map,
    )

    out = {}
    for name, value in inputs.items():
        if isinstance(value, PairedTensorMap):
            out[name] = _numsim_tensor_map(value)
        elif isinstance(value, PairedBuffer):
            out[name] = value.array
        else:
            out[name] = value
    return out


def _compare(actual: np.ndarray, expected: np.ndarray, tol) -> tuple[bool, str]:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        return False, f"shape {actual.shape} != {expected.shape}"
    atol, rtol = tol
    if atol == 0 and rtol == 0:
        if actual.dtype == expected.dtype:
            same = np.ascontiguousarray(actual).view(np.uint8) == np.ascontiguousarray(
                expected
            ).view(np.uint8)
            ok = bool(same.all())
        else:
            ok = bool(np.array_equal(actual, expected))
        if ok:
            return True, "bit-exact"
        bad = np.argwhere(actual != expected)
        return False, f"{len(bad)} mismatches, first at {bad[0].tolist()}: {actual[tuple(bad[0])]} vs {expected[tuple(bad[0])]}"
    a = actual.astype(np.float64)
    e = expected.astype(np.float64)
    ok = bool(np.allclose(a, e, atol=atol, rtol=rtol, equal_nan=True))
    err = float(np.nanmax(np.abs(a - e))) if a.size else 0.0
    return ok, f"max|err|={err:.3g} (atol={atol}, rtol={rtol})"


def _run_case(case: RubinCase, *, gpu: bool, cache_dir: Path) -> dict:
    from tirx_harness import numsim, racecheck, synccheck

    record: dict = {"case": case.name, "group": case.group, "features": list(case.features)}
    try:
        kernel = _with_arch(case.kernel(), case.arch)
    except Exception as error:  # noqa: BLE001
        record["express"] = f"FAIL: {type(error).__name__}: {str(error).strip().splitlines()[-1][:300]}"
        return record
    record["express"] = "ok"
    initial = case.inputs()
    expected = case.reference(initial)
    bindings = _numsim_bindings(initial)

    for name, checker in (("synccheck", synccheck), ("racecheck", racecheck)):
        start = time.time()
        try:
            report = checker(kernel, {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in bindings.items()})
            record[name] = report.verdict
            if report.verdict != "clean":
                record[f"{name}_detail"] = report.format()[:3000]
        except Exception as error:  # noqa: BLE001
            record[name] = f"EXC: {type(error).__name__}: {str(error).strip()[:600]}"
        record[f"{name}_s"] = round(time.time() - start, 1)

    start = time.time()
    numsim_outputs = None
    try:
        module = numsim.transpile(kernel, cache_dir=cache_dir)
        result = numsim.Engine().run(
            module,
            {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in bindings.items()},
            outputs=case.outputs,
        )
        numsim_outputs = {n: np.asarray(result.outputs[n]).copy() for n in case.outputs}
        record["numsim"] = result.verdict
        checks = {
            n: _compare(numsim_outputs[n], expected[n], case.tolerance.get(n, (0, 0)))
            for n in case.outputs
            if n in expected
        }
        record["numsim_vs_ref"] = {n: msg for n, (_, msg) in checks.items()}
        record["numsim_ref_ok"] = all(ok for ok, _ in checks.values())
    except Exception as error:  # noqa: BLE001
        record["numsim"] = f"EXC: {type(error).__name__}: {str(error).strip()[:1500]}"
    record["numsim_s"] = round(time.time() - start, 1)

    if gpu:
        from tests.numsim.microtests.harness import _clone_host_arguments, run_gpu_primfunc

        start = time.time()
        try:
            gpu_outputs = run_gpu_primfunc(
                case.kernel(), _clone_host_arguments(initial), outputs=case.outputs, arch=case.arch
            )
            checks = {
                n: _compare(gpu_outputs[n], expected[n], case.tolerance.get(n, (0, 0)))
                for n in case.outputs
                if n in expected
            }
            record["gpu_vs_ref"] = {n: msg for n, (_, msg) in checks.items()}
            record["gpu_ref_ok"] = all(ok for ok, _ in checks.values())
            if numsim_outputs is not None:
                record["gpu_vs_numsim"] = {
                    n: _compare(numsim_outputs[n], gpu_outputs[n], (0, 0))[1] for n in case.outputs
                }
                record["gpu_numsim_bitexact"] = all(
                    _compare(numsim_outputs[n], gpu_outputs[n], (0, 0))[0] for n in case.outputs
                )
        except BaseException as error:  # noqa: BLE001  (pytest.skip raises BaseException)
            record["gpu"] = f"EXC: {type(error).__name__}: {str(error).strip()[-1500:]}"
        record["gpu_s"] = round(time.time() - start, 1)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("patterns", nargs="*", help="case-name substrings or group ids (G1..G6)")
    parser.add_argument("--gpu", action="store_true", help="also run on the active CUDA device")
    parser.add_argument("--json", type=Path, help="write the records as JSON")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--exact", action="store_true", help="patterns are exact case names")
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="with --gpu, run all cases in this process (a device fault then poisons later cases)",
    )
    args = parser.parse_args()

    cases = _load_cases([] if args.exact else args.patterns)
    if args.exact:
        cases = [c for c in cases if c.name in args.patterns]
    if args.list:
        for case in cases:
            print(f"{case.group} {case.name}: {', '.join(case.features)}")
        return 0
    records = []
    if args.gpu and not args.in_process and len(cases) > 1:
        # A faulting kernel leaves the CUDA context unusable; isolate each case.
        import subprocess

        for case in cases:
            with tempfile.NamedTemporaryFile(suffix=".json") as out:
                proc = subprocess.run(
                    [sys.executable, __file__, "--gpu", "--exact", "--json", out.name, case.name],
                    capture_output=True,
                    text=True,
                )
                try:
                    record = json.loads(Path(out.name).read_text())[0]
                except Exception:  # noqa: BLE001
                    record = {
                        "case": case.name,
                        "group": case.group,
                        "crash": f"exit {proc.returncode}: {(proc.stdout + proc.stderr)[-1500:]}",
                    }
            records.append(record)
            brief = {k: v for k, v in record.items() if not k.endswith("_detail")}
            print(json.dumps(brief, default=str), flush=True)
        if args.json:
            args.json.write_text(json.dumps(records, indent=1, default=str))
        return 0
    with tempfile.TemporaryDirectory(prefix="rubin-cases-") as tmp:
        for case in cases:
            try:
                record = _run_case(case, gpu=args.gpu, cache_dir=Path(tmp))
            except Exception:  # noqa: BLE001
                record = {"case": case.name, "group": case.group, "crash": traceback.format_exc()[-2000:]}
            records.append(record)
            brief = {k: v for k, v in record.items() if not k.endswith("_detail")}
            print(json.dumps(brief, default=str), flush=True)
    if args.json:
        args.json.write_text(json.dumps(records, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
