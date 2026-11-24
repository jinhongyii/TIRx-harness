"""Check the example kernels of the Rubin wiki (``skills/tirx-wiki/rubin/kernels``).

Every case must get its expected Synccheck/Racecheck verdict ("clean" unless
the case documents a checker limitation) and NumSim must match the case's
independent NumPy reference. On an SM107 GPU the device result must match the
reference too, and outputs compared bit exact must match NumSim bit for bit.
"""

import importlib
import pkgutil
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.numsim.microtests.harness import (
    PairedBuffer,
    PairedTensorMap,
    _clone_host_arguments,
    _numsim_tensor_map,
    require_numsim_gpu,
    run_gpu_primfunc,
)
from tests.numsim.support.execution import with_cuda_arch
from tirx_harness import numsim, racecheck, synccheck

_RUBIN_WIKI = Path(__file__).resolve().parents[4] / "skills" / "tirx-wiki" / "rubin"
if str(_RUBIN_WIKI) not in sys.path:
    sys.path.insert(0, str(_RUBIN_WIKI))

import kernels  # noqa: E402

# The examples use PTX ISA 9.4/9.5 instructions.
_MIN_NVRTC = (13, 5)


def _load_cases():
    cases = []
    for info in sorted(pkgutil.iter_modules(kernels.__path__), key=lambda i: i.name):
        if info.name.startswith("g"):
            cases.extend(importlib.import_module(f"kernels.{info.name}").CASES)
    return cases


CASES = _load_cases()


def _params(*, gpu):
    return [
        pytest.param(
            case,
            id=case.name,
            marks=pytest.mark.xfail(reason=case.gpu_xfail) if gpu and case.gpu_xfail else (),
        )
        for case in CASES
    ]


def _numsim_bindings(inputs):
    bindings = {}
    for name, value in inputs.items():
        if isinstance(value, PairedTensorMap):
            bindings[name] = _numsim_tensor_map(value)
        elif isinstance(value, PairedBuffer):
            bindings[name] = value.array
        else:
            bindings[name] = value
    return bindings


def _copied(bindings):
    return {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in bindings.items()}


def _assert_matches(actual, expected, tolerance, what):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape, f"{what}: shape {actual.shape} != {expected.shape}"
    atol, rtol = tolerance
    if atol == 0 and rtol == 0:
        mismatch = np.argwhere(
            np.ascontiguousarray(actual).view(np.uint8).reshape(*actual.shape, -1)
            != np.ascontiguousarray(expected).view(np.uint8).reshape(*expected.shape, -1)
        )
        assert mismatch.size == 0, (
            f"{what}: {len({tuple(m[:-1]) for m in mismatch})} elements differ, first at "
            f"{mismatch[0][:-1].tolist()}: {actual[tuple(mismatch[0][:-1])]} vs "
            f"{expected[tuple(mismatch[0][:-1])]}"
        )
    else:
        np.testing.assert_allclose(
            actual.astype(np.float64),
            expected.astype(np.float64),
            atol=atol,
            rtol=rtol,
            equal_nan=True,
            err_msg=what,
        )


def _assert_matches_reference(case, outputs, expected, source):
    for name in case.outputs:
        if name in case.skip_reference or name not in expected:
            continue
        _assert_matches(
            outputs[name], expected[name], case.tolerance.get(name, (0, 0)), f"{source} {name}"
        )


def _run_numsim(case, kernel, bindings, cache_dir):
    result = numsim.Engine().run(
        numsim.transpile(kernel, cache_dir=cache_dir), _copied(bindings), outputs=case.outputs
    )
    return {name: np.asarray(result.outputs[name]).copy() for name in case.outputs}


@pytest.mark.parametrize("case", _params(gpu=False))
def test_example_passes_checkers_and_matches_reference(case, tmp_path):
    kernel = with_cuda_arch(case.kernel(), case.arch)
    initial = case.inputs()
    expected = case.reference(initial)
    bindings = _numsim_bindings(initial)
    for name, checker in (("synccheck", synccheck), ("racecheck", racecheck)):
        report = checker(kernel, _copied(bindings))
        assert report.verdict == case.verdicts.get(name, "clean"), report.format()
    _assert_matches_reference(
        case, _run_numsim(case, kernel, bindings, tmp_path), expected, "NumSim"
    )


@pytest.mark.numsim_gpu
@pytest.mark.parametrize("case", _params(gpu=True))
def test_example_matches_gpu(pytestconfig, case, tmp_path):
    require_numsim_gpu(pytestconfig, min_nvrtc=_MIN_NVRTC)
    initial = case.inputs()
    expected = case.reference(initial)
    gpu = run_gpu_primfunc(
        case.kernel(), _clone_host_arguments(initial), outputs=case.outputs, arch=case.arch
    )
    _assert_matches_reference(case, gpu, expected, "GPU")
    simulated = _run_numsim(
        case, with_cuda_arch(case.kernel(), case.arch), _numsim_bindings(initial), tmp_path
    )
    for name in case.outputs:
        if name not in case.tolerance and name not in case.skip_reference:
            _assert_matches(gpu[name], simulated[name], (0, 0), f"GPU vs NumSim {name}")
