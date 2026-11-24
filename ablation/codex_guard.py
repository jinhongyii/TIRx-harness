#!/usr/bin/env python3
"""User-level Codex PreToolUse hook for ablation runs driven over `codex app-server`.

Codex runs a project's own `.codex/hooks.json` only after it has been trusted, and hmz
drives Codex over the app server, which has no flag to bypass that. So this one script is
registered (and trusted) once in ~/.codex/config.toml. It does nothing outside an ablation
run's worktree; inside one it runs that worktree's own guard hooks on the same payload.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "kda_flow_runs"


def _worktree(payload: dict) -> Path | None:
    tool_input = payload.get("tool_input") or {}
    for raw in (tool_input.get("workdir"), payload.get("cwd")):
        if not raw:
            continue
        path = Path(raw).resolve()
        for parent in (path, *path.parents):
            if parent.parent.parent == RUNS and parent.name == "worktree":
                return parent
    return None


def main() -> int:
    data = sys.stdin.read()
    try:
        payload = json.loads(data)
    except json.JSONDecodeError:
        return 0
    worktree = _worktree(payload)
    if worktree is None:
        return 0
    for name in ("process-guard.py", "banned-paths.py"):
        hook = worktree / ".codex" / "hooks" / name
        if not hook.is_file():
            continue
        result = subprocess.run(
            [sys.executable, str(hook)], input=data, capture_output=True, text=True, cwd=worktree
        )
        if result.returncode != 0:
            sys.stderr.write(result.stderr or result.stdout)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
