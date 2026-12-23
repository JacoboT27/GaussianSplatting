"""Patch gsplat 1.5.x so that its CUDA code compiles on Windows (MSVC). Safe to run twice.

    python scripts/patch_gsplat_windows.py

Two small edits to the installed gsplat package (not to this repo):

1. gsplat/cuda/_backend.py passes the GCC-only flag "-Wno-attributes" to the C++ compiler.
   It is replaced with "-O2", which both GCC and MSVC accept.
2. gsplat/cuda/csrc/IntersectTile.cu includes a PyTorch header that has a variable called
   `small`. A Windows header (rpcndr.h) #defines `small` as `char`, which breaks it, so we
   #undef it just before that include.

It finds gsplat without importing it, because importing gsplat starts the CUDA compile.
After patching, run `python -m pytest tests/test_gsplat_backend.py` from the
x64 Native Tools Command Prompt to build and check it.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

INCLUDE = "#include <c10/cuda/CUDACachingAllocator.h>"
EDITS = [
    # (file inside the gsplat package, text to find, replacement, text that shows it is done)
    ("cuda/_backend.py", '"-Wno-attributes"', '"-O2"', None),
    ("cuda/csrc/IntersectTile.cu", INCLUDE, "#undef small  // Windows' rpcndr.h: #define small char\n" + INCLUDE,
     "#undef small"),
]


def find_gsplat() -> Path:
    spec = importlib.util.find_spec("gsplat")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("gsplat is not installed in this environment: pip install gsplat")
    return Path(list(spec.submodule_search_locations)[0])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gsplat-dir", default=None, help="gsplat package folder (default: the installed one)")
    args = ap.parse_args(argv)
    root = Path(args.gsplat_dir) if args.gsplat_dir else find_gsplat()
    print(f"gsplat package: {root}")

    for rel, old, new, done_marker in EDITS:
        path = root / rel
        if not path.exists():
            print(f"  {rel}: not found (different gsplat version?), skipped")
            continue
        text = path.read_text(encoding="utf-8")
        if (done_marker or new) in text and old not in text.replace(new, ""):
            print(f"  {rel}: already patched")
        elif old in text:
            path.write_text(text.replace(old, new, 1), encoding="utf-8")
            print(f"  {rel}: patched")
        else:
            print(f"  {rel}: expected text not found (different gsplat version?), skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
