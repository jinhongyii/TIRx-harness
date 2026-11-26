"""Check on CPU the static-weight mode: static inputs may be re-placed in setup, within a budget."""

import pytest
import torch

from evolution.benchmark import adapter

adapter._bench_repo_on_path()
from flashinfer_bench_evolve import benchmark_common  # noqa: E402
from flashinfer_bench_evolve.benchmark_common import (  # noqa: E402
    KernelRun,
    SetupMemoryError,
    clone_args,
    input_dependence_check,
    prepare_within_budget,
    static_weight_budget,
)


def setup(a, b):
    """A GEMM whose setup re-places the weight B (a transposed private copy)."""

    d, b_placed = torch.empty(a.shape[0], b.shape[0]), b.T.contiguous().clone()

    def run():
        torch.matmul(a, b_placed, out=d)

    return run, {"A": a, "B": b, "D": d}


def check(static_inputs):
    torch.manual_seed(0)
    bound = clone_args((torch.randn(32, 16), torch.randn(24, 16)))
    candidate = KernelRun(lambda run, data: (run(), data["D"])[1], tuple(setup(*bound)))
    candidate.run()
    return input_dependence_check(
        candidate_runner=candidate,
        bound_args=bound,
        correctness_fn=lambda a, b: a @ b.T,
        correctness_prepare=None,
        device=torch.device("cpu"),
        atol=1e-4,
        rtol=1e-4,
        required_matched_ratio=1.0,
        required_rms_error_ratios=None,
        phase="input-dependence trial 1",
        seed=1,
        static_inputs=static_inputs,
    )


@pytest.fixture(autouse=True)
def no_cuda_sync(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)


def test_replaced_static_weight_passes_when_declared_static():
    assert check(static_inputs=(1,)).ok


def test_replaced_weight_fails_when_not_static():
    result = check(static_inputs=())
    assert not result.ok and "did not follow an in-place change" in result.note


def test_data_input_is_still_perturbed():
    # A is data: a candidate that cached A @ B.T would still be caught.
    torch.manual_seed(0)
    bound = clone_args((torch.randn(32, 16), torch.randn(24, 16)))
    stored = bound[0] @ bound[1].T
    d = torch.empty_like(stored)
    candidate = KernelRun(lambda: d.copy_(stored), ())
    candidate.args = bound  # binds A and B in place
    candidate.fn = lambda *_: d.copy_(stored)
    candidate.run()
    result = input_dependence_check(
        candidate_runner=candidate,
        bound_args=bound,
        correctness_fn=lambda a, b: a @ b.T,
        correctness_prepare=None,
        device=torch.device("cpu"),
        atol=1e-4,
        rtol=1e-4,
        required_matched_ratio=1.0,
        required_rms_error_ratios=None,
        phase="input-dependence trial 1",
        seed=1,
        static_inputs=(1,),
    )
    assert not result.ok


def test_budget_counts_static_once_and_data_twice():
    weight, data = torch.empty(1000, dtype=torch.uint8), torch.empty(10, dtype=torch.float32)
    assert static_weight_budget((data, weight), (1,), scratch=0) == 1100 + 80


@pytest.mark.parametrize(
    ("before", "after", "passes"),
    [
        ((0, 0, 0), (1000, 0, 0), True),  # tensors within the budget
        ((0, 4096, 0), (3000, 4096, 0), False),  # served from torch's cache: NVML sees nothing
        ((0, 0, 0), (0, 0, 3000), False),  # memory taken outside the torch allocator
        ((0, 0, None), (1500, 2048, None), True),  # no NVML: tensors are still counted
    ],
)
def test_setup_memory_budget(monkeypatch, before, after, passes):
    readings = iter([before, after])
    monkeypatch.setattr(benchmark_common, "setup_memory_reading", lambda device: next(readings))
    run = lambda: prepare_within_budget(  # noqa: E731
        lambda x: (x,), (torch.ones(2),), lambda args: 2000, torch.device("cpu")
    )
    if passes:
        assert run()[0].sum() == 2
    else:
        with pytest.raises(SetupMemoryError, match="over its 0 MiB budget"):
            run()


def test_no_prepare_step_binds_a_clone(monkeypatch):
    # The baseline-only mode has no prepare step; the budget then has nothing to measure.
    monkeypatch.setattr(benchmark_common, "setup_memory_reading", lambda device: 1 / 0)
    args = (torch.ones(2),)
    bound = prepare_within_budget(None, args, lambda a: 0, torch.device("cpu"))
    assert bound[0] is not args[0] and bound[0].sum() == 2


def test_rubin_workloads_enable_static_weights():
    root = adapter.CANDIDATES_ROOT
    assert adapter._static_weights(root / "moe_decode")
    assert adapter._static_weights(root / "grouped_gemm/fp8_static")
    assert not adapter._static_weights(root / "moe")
    assert not adapter._static_weights(root / "grouped_gemm/fp8")
    for key in adapter.STATIC_WEIGHT_WORKLOADS:
        assert key in adapter.PACKAGED
