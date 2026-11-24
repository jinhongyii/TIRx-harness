"""Parse the TVMScript sources of the Rubin example kernels."""

import tvm_tirx
from tvm_tirx.script import tirx as T


def from_source(source: str):
    """Parse one ``@T.function`` TVMScript source string into a PrimFunc."""
    return tvm_tirx.script.from_source(source, extra_vars={"T": T})
