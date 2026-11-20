"""Print the SASS of kernels whose mangled name contains a substring: python isa_sync_sass.py <exe> <substr>..."""
import sys

from isa_sync_common import OUT, sass_kernels

exe = sys.argv[1] if "/" in sys.argv[1] else f"{OUT}/{sys.argv[1]}"
for k, ops in sass_kernels(exe).items():
    if any(s in k for s in sys.argv[2:]):
        print("=== " + k)
        for o in ops:
            if not o.startswith("NOP"):
                print("   " + o)
