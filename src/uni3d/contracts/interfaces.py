"""The five module interfaces. Implementations live in sibling packages.

A module is splicable into the unified pipeline iff:
  1. it exposes `axes` (contracts.bundles.Axes),
  2. its declared axes pass `Axes.assert_compatible_with` at every seam,
  3. it does not re-canonicalize cameras (that is the driver's job, once).

These are runtime-checkable Protocols, deliberately structural: an existing
repo module can be wrapped without inheriting from anything.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch

from .bundles import Axes, CondBundle, DecodedScene, FeatureBundle, LatentBundle
from .cameras import Cameras


@runtime_checkable
class GeometryEncoder(Protocol):
    """Images + cameras -> per-patch features.

    Implementations: DINOv2 (3DRAE), Pi3X (OneWorld), VGGT-Omega (VGGT-Diff).
    Nobody here does patchification of the *latent*; that is `LatentCompressor`.
    """

    axes: Axes
    out_dim: int

    def __call__(self, images: torch.Tensor, cams: Cameras) -> FeatureBundle:
        ...


@runtime_checkable
class LatentCompressor(Protocol):
    """Features -> latent (the denoising target) and back.

    Implementations:
      - 3DRAE `LatentFuseNeck`  : token-set compression, n=1024 fixed
      - OneWorld `RAEEncoder`   : grid, channel compression 1024+32
      - `IdentityCompressor`    : no compression (VGGT-Diff path)

    `decode` may return any subset of DecodedScene; returning `rgb=None` means
    "this compressor has no pixel-space decoder" and forces the renderer to do
    the work instead.
    """

    axes: Axes

    def encode(
        self,
        feats: FeatureBundle,
        cams: Cameras,
        images: torch.Tensor | None = None,
    ) -> LatentBundle:
        """`images` is optional and only meaningful for compressors that mix in a
        raw-RGB appearance branch (OneWorld `AppearanceEncoder`). Compressors that
        work purely in feature space (3DRAE neck) must ignore it."""
        ...

    def decode(self, z: LatentBundle, cams: Cameras) -> DecodedScene:
        ...


@runtime_checkable
class Denoiser(Protocol):
    """x_t, t, cond -> prediction in the *same space as x_t*.

    The prediction is interpreted per `axes.param`:
      VELOCITY -> v, clean = x_t + (1-t) * v      (rectified-flow, sigma=t)
      X0       -> clean = prediction directly
    The objective must agree with `axes.param`; `Objective.assert_matches` checks.
    """

    axes: Axes

    def __call__(
        self,
        x_t: LatentBundle,
        t: torch.Tensor,          # [B] in [0,1]
        cond: CondBundle,
    ) -> torch.Tensor:
        ...


@runtime_checkable
class Renderer(Protocol):
    """Latent -> observable outputs (rgb, pointmap, gaussians).

    Implementations:
      - `LatentImageDecoder` + `LatentPointDecoder` (3DRAE, token-set only)
      - `RAEHeads` rgb_dpt + gs_dpt (OneWorld, grid only)
      - Wan VAE decode (VGGT-Diff, rgb only)

    Note: renderers are layout-bound. A TOKEN_SET latent cannot feed a DPT trunk
    that expects [B,V,C,h,w] without an unsupervised de-tokenizer, which does not
    train. This is a hard wall, not an inconvenience.
    """

    axes: Axes

    def __call__(self, z: LatentBundle, cams: Cameras) -> DecodedScene:
        ...


@runtime_checkable
class Objective(Protocol):
    """Loss assembly, split into three tiers so they can be swapped independently.

    L_latent      must live in the backbone's latent space -> follows the denoiser
    L_structure   pointmap / depth / correspondence -> portable across repos
    L_appearance  LPIPS / GAN / DSSIM -> bound to a specific renderer

    Swapping a renderer should only change L_appearance.
    """

    axes: Axes

    def __call__(
        self,
        pred: LatentBundle,
        target: LatentBundle,
        *,
        decoded: DecodedScene | None = None,
        gt: DecodedScene | None = None,
        cams: Cameras | None = None,
        **aux,
    ) -> dict[str, torch.Tensor]:
        ...
