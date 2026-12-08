"""Externally-owned repo roots.

Original repos stay read-only. We only add their source roots to sys.path so we
can import their real modules (not reimplementations) during shape verification
and later during training.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

CODES = Path(os.environ.get("UNI3D_CODES", "/home/hongjiacheng/codes"))

REPO_ROOTS = {
    "3drae": CODES / "3DRAE",
    "oneworld": CODES / "OneWorld",
    "vggtdiff": CODES / "VGGT-Diff",
}

# 3DRAE exposes modules as top-level `stage1.*`, `stage2.*` -> needs src/ on path.
IMPORT_PATHS = {
    "3drae": [CODES / "3DRAE" / "src"],
    "oneworld": [CODES / "OneWorld", CODES / "OneWorld" / "weights" / "Pi3-source"],
    "vggtdiff": [CODES / "VGGT-Diff"],
}


def add(which: str) -> None:
    if which not in IMPORT_PATHS:
        raise KeyError(f"unknown repo {which!r}; have {sorted(IMPORT_PATHS)}")
    for p in IMPORT_PATHS[which]:
        if not Path(p).is_dir():
            raise FileNotFoundError(f"{which}: missing import path {p}")
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def add_all() -> None:
    for which in IMPORT_PATHS:
        try:
            add(which)
        except FileNotFoundError:
            pass


def available() -> dict[str, bool]:
    return {k: all(Path(p).is_dir() for p in v) for k, v in IMPORT_PATHS.items()}
