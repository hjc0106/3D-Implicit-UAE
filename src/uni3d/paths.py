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

# Third-party packages that VGGT-Diff imports but does not vendor.
# `vggt_omega` is Meta's model code; the checkpoint alone is not enough.
EXTERNAL_PKGS = {
    "vggt_omega": Path("/datacc05/yangchao/vwm/vggt-omega"),
    # OneWorld imports `vggt` (heads/dpt_head, heads/utils, utils/rotation) but does
    # not vendor it. This tree is byte-identical to the commit OneWorld pins at
    # requirements.txt:16 (facebookresearch/vggt@a288dd0f), and is git-ignored
    # under weights/ so it is not part of OneWorld's own repo history.
    # NOT interchangeable with `vggt_omega` (different namespace) nor with
    # 3DRAE/src/stage1/decoders/dpt_head.py (no `expand` kwarg on _make_scratch).
    "vggt": CODES / "OneWorld" / "weights" / "VGGT-source",
}

# Weight files that exist on this machine, keyed by role.
WEIGHTS = {
    "vggt_omega": Path("/datacc05/hongjiacheng/vggt-omega-hub/vggt_omega_1b_512.pt"),
    "dinov2_base": Path("/home/hongjiacheng/codes/3DRAE/checkpoints/backbones/"
                        "dinov2-with-registers-base"),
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


def add_pkg(name: str) -> None:
    """Add a non-vendored third-party package root (e.g. vggt_omega)."""
    if name not in EXTERNAL_PKGS:
        raise KeyError(f"unknown external package {name!r}; have {sorted(EXTERNAL_PKGS)}")
    p = EXTERNAL_PKGS[name]
    if not p.is_dir():
        raise FileNotFoundError(f"{name}: missing at {p}")
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def add_all() -> None:
    for which in IMPORT_PATHS:
        try:
            add(which)
        except FileNotFoundError:
            pass


def available() -> dict[str, bool]:
    return {k: all(Path(p).is_dir() for p in v) for k, v in IMPORT_PATHS.items()}
