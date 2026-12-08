"""Unified implicit-3D representation: modular recombination of 3DRAE,
OneWorld and VGGT-Diff.

Import order matters: contracts have no torch-model dependencies, adapters pull
in the external repos lazily so that `import uni3d` stays cheap.
"""

from .contracts.bundles import (
    Axes, CondBundle, DecodedScene, FeatureBundle, LatentBundle, Layout, Param,
)
from .contracts.cameras import (
    CameraFrame, CameraFrameInfo, Cameras, canonicalize_reference_relative,
)

__all__ = [
    "Axes", "CondBundle", "DecodedScene", "FeatureBundle", "LatentBundle",
    "Layout", "Param", "CameraFrame", "CameraFrameInfo", "Cameras",
    "canonicalize_reference_relative",
]
