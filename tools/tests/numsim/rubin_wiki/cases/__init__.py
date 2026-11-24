"""Test cases for the Rubin wiki example kernels; makes ``kernels`` importable."""

import sys
from pathlib import Path

_RUBIN_WIKI = Path(__file__).resolve().parents[5] / "skills" / "tirx-wiki" / "rubin"
if str(_RUBIN_WIKI) not in sys.path:
    sys.path.insert(0, str(_RUBIN_WIKI))
