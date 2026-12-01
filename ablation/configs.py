"""The ablation matrix: which task variant and toolset each cell uses."""

from __future__ import annotations

from pathlib import Path

# cell -> (task suffix, toolset)
CELLS: dict[str, tuple[str, str]] = {
    "full": ("", "kda_flow"),  # 1. TIRx-lite, our tools, KB
    "notools": ("", "ablation_no_tools"),  # 2. TIRx-lite, KB only
    "nokb": ("", "ablation_no_kb"),  # 3. TIRx-lite, our tools only
    "cutedsl": ("_cutedsl", "ablation_no_tools"),  # 5. CuTeDSL, KB
    "cuda": ("_cuda", "ablation_no_tools"),  # 6. CUDA (+ inline PTX), KB
    "triton": ("_triton", "ablation_no_tools"),  # 7. Triton, KB
    # Rubin study (SM107): the full cell with and without skills/tirx-wiki/rubin.
    "rubin": ("_rubin", "ablation_rubin"),
    "norubin": ("_rubin", "ablation_no_rubin"),
    # norubin without the tirx-kernels Rubin reference kernels (PTX ISA only).
    "nokern": ("_rubin", "ablation_no_rubin_kernels"),
}
TASKS = (
    "kda_forward",
    "mla_dsv4",
    "msa_prefill",
    "kda_decode",
    # Rubin study tasks; only the rubin/norubin cells (suffix "_rubin") exist for them.
    # grouped_gemm_fp8_rubin and alphamoe_rubin specs stay in evolution/tasks but are not
    # run: moe_prefill and moe_decode cover the same regimes, plus the ragged token gather.
    "moe_decode",
    "moe_prefill",
    "mla_dsv4_h128_decode",
    "mla_dsv4_h128_prefill",
)
SHORT = {
    "kda_forward": "kda",
    "mla_dsv4": "mla",
    "msa_prefill": "msa",
    "kda_decode": "kdd",
    "moe_decode": "moed",
    "moe_prefill": "moep",
    "mla_dsv4_h128_decode": "mlad",
    "mla_dsv4_h128_prefill": "mlap",
}

AGENT = "claude/claude-opus-5-5:max"
REMOTE = "http://127.0.0.1:9000"


def run_name(prefix: str, task: str, cell: str, rep: int | None = None) -> str:
    name = f"{prefix}-{SHORT[task]}-{cell}"
    return name if rep is None else f"{name}-r{rep}"


def task_for(task: str, cell: str) -> str:
    return task + CELLS[cell][0]


# Directories outside the run that hold prior KDA/MLA solutions or other runs'
# agent transcripts. Banned by name rather than banning the whole home
# directory, which blocked the agent's own session files and $TMPDIR.
HOME_BANS = tuple(
    str(Path.home() / name)
    for name in (
        "KDA-internal",
        "kda-for-kda-release",
        "experiments",
        ".hmz",
        # Rubin study: the base checkout is a separate worktree, so the main
        # checkout (prior runs' solutions) and every place holding Rubin notes,
        # probes or session transcripts are banned explicitly.
        "TIRx-harness",
        "worktrees",
        ".claude/projects",
        ".codex",
        ".cache/claude-code-tmp",
        "nvdev",
    )
)
