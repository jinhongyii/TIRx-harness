"""The calibrated H=128 MLA gates apply only to H=128 rows, split by decode/prefill and dtype."""

from evolution.benchmark import adapter

adapter._bench_repo_on_path()
from flashinfer_bench_evolve.tasks.mla_dsv4.benchmark import h128_gate  # noqa: E402


def row(heads, sum_q, kv_dtype):
    return {"axes": {"num_heads": heads, "sum_q": sum_q, "kv_dtype": kv_dtype}}


def test_other_head_counts_keep_the_general_gate():
    assert h128_gate(row(64, 12, "float8_e4m3fn")) == {}


def test_h128_gates():
    assert h128_gate(row(128, 12, "bfloat16"))["required_rms_error_ratios"] == (0.006,)
    assert h128_gate(row(128, 12, "float8_e4m3fn"))["required_rms_error_ratios"] == (0.12,)
    assert h128_gate(row(128, 386, "float8_e4m3fn"))["required_rms_error_ratios"] == (0.025,)
    assert h128_gate(row(128, 386, "float8_e4m3fn"))["atol"] == 1e-2
