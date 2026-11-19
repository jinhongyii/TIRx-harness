"""Shared contract for the Rubin representative kernels.

Each ``g*_*.py`` module in this folder exposes ``CASES: list[RubinCase]``.
``../run_checks.py`` runs every case through Synccheck, Racecheck and NumSim
against the case's independent NumPy reference, and with ``--gpu`` also on a
live SM107 GPU (VR200), comparing GPU against the reference and NumSim.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import tvm_tirx
from tvm_tirx.script import tirx as T


def from_source(source: str):
    """Parse one ``@T.function`` TVMScript source string into a PrimFunc."""
    return tvm_tirx.script.from_source(source, extra_vars={"T": T})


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
    # Absolute/relative tolerance per output; (0, 0) means bit exact.
    tolerance: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    arch: str = "sm_107a"
    # Checkers the case is not expected to pass, with the reason (reported, not hidden).
    known_gaps: Mapping[str, str] = field(default_factory=dict)
    # Expected checker verdict when the case is a deliberate negative control.
    expect_verdict: str = "clean"
    notes: str = ""
