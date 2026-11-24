"""Test-case contract for the Rubin wiki example kernels.

Each module in ``cases/`` exposes ``CASES: list[RubinCase]`` for the kernel of
the same name in ``skills/tirx-wiki/rubin/kernels``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RubinCase:
    """One runnable kernel invocation with an independent reference."""

    name: str
    group: str  # "G1".."G6", see ../README.md
    features: tuple[str, ...]
    kernel: Callable[[], Any]  # () -> PrimFunc
    inputs: Callable[[], dict[str, Any]]  # fresh host arguments (np arrays / PairedTensorMap)
    outputs: tuple[str, ...]
    reference: Callable[[Mapping[str, Any]], dict[str, np.ndarray]]  # initial inputs -> expected
    # Absolute/relative tolerance against the reference, per output; outputs not
    # listed are compared bit exact, and also bit exact between NumSim and GPU.
    tolerance: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    # Outputs not compared with the reference (checked through another output).
    skip_reference: tuple[str, ...] = ()
    arch: str = "sm_107a"
    # Expected Synccheck/Racecheck verdict where it is not "clean": a documented
    # limitation of the checker for this pattern.
    verdicts: Mapping[str, str] = field(default_factory=dict)
    # Why the GPU run is expected to fail with the current TIRx release, if it is.
    gpu_xfail: str = ""
    notes: str = ""
