"""OneWorld adapters: Pi3X geometry encoder + RAE latent compressor + Wan flow.

Key structural fact: OneWorld never destroys the grid. `RAELatentEncoder` keeps
[B,V,1056,h,w] at Pi3's H/14 stride and only compresses *channels*
(1024 geometry + 32 appearance). That is why grid-shaped Gaussian heads work
here and not on 3DRAE latents.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .. import paths
from ..contracts.bundles import Axes, CondBundle, DecodedScene, FeatureBundle, Layout, LatentBundle, Param
from ..contracts.cameras import CameraFrame, Cameras


def _ensure() -> None:
    paths.add("oneworld")


class Pi3GeometryEncoder(nn.Module):
    """Pi3X as a feature extractor at the pre-boundary stage.

    In OneWorld the geometry and appearance halves are fused inside
    `RAELatentEncoder`; exposing Pi3 alone here is for splicing experiments
    (e.g. Pi3 features -> 3DRAE neck). The fused path is `OneWorldRAECompressor`.
    """

    axes = Axes(layout=Layout.GRID, patch_stride=14, patchify="encoder",
                varlen=True, camera_path="encoder")

    def __init__(self, pi3x_checkpoint: str = "yyfz233/Pi3X", device: str = "cuda"):
        super().__init__()
        _ensure()
        from pi3.models.pi3x import Pi3X

        self.model = Pi3X.from_pretrained(pi3x_checkpoint).to(device).eval()
        self.out_dim = int(self.model.dec_embed_dim)
        self.patch_size = int(self.model.patch_size)

    @torch.no_grad()
    def __call__(self, images: torch.Tensor, cams: Cameras) -> FeatureBundle:
        B, V, _, H, W = images.shape
        # Pi3 takes (B,V,3,H,W) plus normalized c2w/K, as RAEEncoder does.
        out = self.model(images, cams.c2w, cams.K)
        tok = out["dec_features"] if isinstance(out, dict) else out
        gh, gw = H // self.patch_size, W // self.patch_size
        if tok.ndim == 3:
            tok = tok.view(B, V, gh * gw, -1)
        return FeatureBundle(tokens=tok, grid_hw=(gh, gw), axes=self.axes).validate()


class OneWorldRAECompressor(nn.Module):
    """`RAELatentEncoder`: (Pi3 z18, raw RGB appearance) -> 1056-ch grid latent.

    Camera contract: OneWorld's latent is only valid in
    `CameraFrame.REFERENCE_RELATIVE_MAXABS`. `canonicalize_cameras` is declared
    part of the latent contract by OneWorld itself; feeding another frame
    produces latents that look plausible and decode wrong.
    """

    def __init__(self, pi3x, appearance_dim: int = 32, max_views: int = 8):
        super().__init__()
        _ensure()
        # `vggt` is an *import-time* dependency of oneworld.rae.model (via rae/dpt.py
        # and rae/gaussian_adapter.py), not merely a call-time one. Called here rather
        # than in _ensure() because add_pkg raises FileNotFoundError when the tree is
        # absent, which would break the Pi3-only path on machines without it.
        paths.add_pkg("vggt")
        from oneworld.rae.model import RAELatentEncoder
        if appearance_dim != 32:
            raise ValueError("RAELatentEncoder hard-codes appearance_dim=32")
        self.model = RAELatentEncoder(pi3x, appearance_dim=appearance_dim,
                                      max_views=max_views)
        self.latent_dim = self.model.latent_dim          # 1056
        self.geometry_dim = self.model.geometry_dim      # 1024
        self.appearance_dim = self.model.appearance_dim  # 32
        self.patch_size = int(pi3x.patch_size)
        self.axes = Axes(layout=Layout.GRID, patch_stride=self.patch_size,
                         patchify="encoder", varlen=True, camera_path="encoder")

    def encode(self, feats: FeatureBundle, cams: Cameras,
               images: torch.Tensor | None = None) -> LatentBundle:
        if cams.frame is not CameraFrame.REFERENCE_RELATIVE_MAXABS:
            raise ValueError(
                f"OneWorld latent requires frame "
                f"{CameraFrame.REFERENCE_RELATIVE_MAXABS.value}, got {cams.frame.value}"
            )
        if images is None:
            raise ValueError(
                "OneWorldRAECompressor needs raw images for the appearance branch"
            )
        out = self.model.encode_latent(images, cams.c2w, cams.K)
        return LatentBundle(x=out["latent"], axes=self.axes).validate()

    def decode(self, z: LatentBundle, cams: Cameras) -> DecodedScene:
        raise NotImplementedError("OneWorld decodes via RAEHeads, see OneWorldHeadsRenderer")


class OneWorldWanDenoiser(nn.Module):
    """`WanPi3Flow`. Predicts x0 (NOT velocity) at 1056 channels.

    Note the axis mismatch with 3DRAE/VGGT-Diff: `axes.param = X0`. Pairing this
    denoiser with a velocity-target objective is a silent gradient error, which
    is exactly what `Axes.assert_compatible_with(check_param=True)` guards.
    """

    def __init__(self, wan_root: str, latent_dim: int = 1056, max_views: int = 8,
                 head_depth: int = 2, input_alignment: str = ""):
        super().__init__()
        _ensure()
        from oneworld.rae.wan_flow import WanPi3Flow
        self.model, self.text_projector = WanPi3Flow.from_pretrained_with_text_projector(
            wan_root, max_views=max_views, head_depth=head_depth,
            latent_dim=latent_dim, input_alignment=input_alignment,
        )
        self.latent_dim = latent_dim
        self.max_views = max_views
        self.axes = Axes(layout=Layout.GRID, patch_stride=None, patchify="backbone",
                         param=Param.X0, varlen=True, camera_path="token")

    def __call__(self, x_t: LatentBundle, t: torch.Tensor, cond: CondBundle) -> torch.Tensor:
        if cond.ctx_latent is None:
            raise ValueError("OneWorld denoiser needs a clean reference latent")
        if cond.cams is None or cond.cams.frame is not CameraFrame.REFERENCE_RELATIVE_MAXABS:
            raise ValueError(
                "WanPi3Flow camera tokens are reference-relative Plucker rays; "
                "re-canonicalize before calling"
            )
        H, W = x_t.x.shape[-2:]
        rays = cond.cams.plucker((H, W))
        mask = cond.per_channel
        if mask is None:
            mask = torch.ones_like(x_t.x[:, :, :1])
        return self.model(
            noisy_latent=x_t.x, condition_latent=cond.ctx_latent.x,
            plucker=rays, condition_mask=mask, timestep=t,
            text_context=cond.scalar if cond.scalar is not None and cond.scalar.ndim == 3 else None,
        )


class IdentityCompressor:
    """No compression. For the VGGT-Diff path where the latent is a VAE code.

    Declares GRID_CHANNEL_COND with the caller-supplied stride so that a
    VGGT-Diff-style `CondBundle` (channel-conditioned) can be spliced onto it
    while a 3DRAE-style token-set module cannot.
    """

    def __init__(self, dim: int, patch_stride: int, grid_hw: tuple[int, int]):
        self.latent_dim = dim
        self.grid_hw = grid_hw
        self.axes = Axes(layout=Layout.GRID_CHANNEL_COND, patch_stride=patch_stride,
                         patchify="backbone", varlen=True, camera_path="channel")

    def encode(self, feats: FeatureBundle, cams: Cameras,
               images: torch.Tensor | None = None) -> LatentBundle:
        a, b, _, _ = self.grid_hw
        raise NotImplementedError(
            "IdentityCompressor has no features->latent map; the VAE encoder runs "
            "outside the unified pipeline"
        )

    def decode(self, z: LatentBundle, cams: Cameras) -> DecodedScene:
        raise NotImplementedError("VAE decode runs outside the unified pipeline")
