"""3DRAE adapters: DINOv2 encoder + LatentFuseNeck compressor + 3DDiT + decoders.

Everything here wraps the *real* modules from the 3DRAE repo (imported through
`uni3d.paths`); nothing is reimplemented. Only shape plumbing is ours.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .. import paths
from ..contracts.bundles import Axes, CondBundle, DecodedScene, FeatureBundle, Layout, LatentBundle
from ..contracts.cameras import Cameras


def _ensure() -> None:
    paths.add("3drae")


class DINOv2Encoder(nn.Module):
    """3DRAE `Dinov2withNorm`. Frozen, 768-d, patch 14, drops 5 register tokens.

    Input must be ImageNet-normalized by the caller: the repo applies
    `normalize=false` to the backbone's final LayerNorm instead of rescaling
    pixels, so the contract is "already normalized, unnormalized LayerNorm".
    """

    axes = Axes(layout=Layout.TOKEN_SET, patch_stride=14, patchify="neck",
                varlen=False, camera_path="none")

    def __init__(self, ckpt: str = "checkpoints/backbones/dinov2-with-registers-base",
                 repo_root: Optional[str] = None, normalize: bool = False):
        super().__init__()
        _ensure()
        from stage1.encoders.dinov2 import Dinov2withNorm

        root = repo_root or str(paths.REPO_ROOTS["3drae"])
        path = ckpt if ckpt.startswith("/") else f"{root}/{ckpt}"
        self.model = Dinov2withNorm(dinov2_path=path, normalize=normalize)
        self.model.requires_grad_(False)
        self.model.eval()
        self.out_dim = self.model.hidden_size
        self.patch_size = self.model.patch_size

    @torch.no_grad()
    def __call__(self, images: torch.Tensor, cams: Cameras) -> FeatureBundle:
        B, V = images.shape[:2]
        H, W = images.shape[-2:]
        flat = images.reshape(B * V, 3, H, W)
        tok = self.model(flat)                      # [B*V, P, 768]
        P = tok.shape[1]
        gh, gw = H // self.patch_size, W // self.patch_size
        if P != gh * gw:
            raise ValueError(f"token count {P} != {gh}x{gw}; check input size")
        return FeatureBundle(
            tokens=tok.view(B, V, P, -1),
            grid_hw=(gh, gw),
            axes=self.axes,
        ).validate()


class LatentFuseCompressor(nn.Module):
    """3DRAE `LatentFuseNeck`: V x P patch tokens -> fixed 1024 tokens.

    This is the module that *destroys* the grid. Its output is a set, which is
    why every grid-shaped renderer is unusable downstream.
    """

    def __init__(self, encoder_dim: int = 768, hidden: int = 768,
                 latent_tokens: int = 1024, patch_size: int = 14,
                 depth: int = 12, num_heads: int = 16, ckpt: Optional[str] = None,
                 repo_root: Optional[str] = None):
        super().__init__()
        _ensure()
        from stage1.neck.latent_fuse import LatentFuseNeck

        self.neck = LatentFuseNeck(
            latent_token_num=latent_tokens, hidden_size_input=encoder_dim,
            hidden_size=hidden, patch_size=patch_size, depth=depth,
            num_heads=num_heads,
        )
        if ckpt:
            from utils.weights import load_safetensors
            root = repo_root or str(paths.REPO_ROOTS["3drae"])
            load_safetensors(self.neck, f"{root}/{ckpt}", strict=True)
        self.latent_tokens = latent_tokens
        self.hidden = hidden
        self.axes = Axes(layout=Layout.TOKEN_SET, patch_stride=patch_size,
                         patchify="neck", varlen=False, camera_path="encoder")

    def encode(self, feats: FeatureBundle, cams: Cameras,
               images: torch.Tensor | None = None) -> LatentBundle:
        B, V, P, D = feats.tokens.shape
        H, W = cams.image_hw
        rays = cams.plucker((H, W))                       # [B,V,6,H,W]
        # LatentFuseNeck appends its own 1-ch visibility mask internally, so the
        # caller must hand it exactly 6 channels in [B,V,H,W,6] layout.
        z = self.neck(feats.tokens, visible_ids=None,
                      ray_maps=rays.permute(0, 1, 3, 4, 2))   # [B,V,H,W,6]
        return LatentBundle(x=z, axes=self.axes).validate()

    def decode(self, z: LatentBundle, cams: Cameras) -> DecodedScene:
        raise NotImplementedError("3DRAE decodes via LatentImageDecoder, not the neck")


class ThreeDDiTDenoiser(nn.Module):
    """3DRAE `DiTwDDTHead`. Velocity parameterization, fixed token count.

    Two numbers are coupled to `latent_tokens * in_channels`:
      - pos_embed          [1, latent_size, encoder_hidden]
      - time_dist_shift_dim (`latent_size * in_channels` via the caller)
    Callers get `shift_dim` from `.shift_dim` rather than hardcoding it.
    """

    def __init__(self, latent_tokens: int = 1024, in_channels: int = 768,
                 hidden=(1152, 2048), depth=(28, 2), num_heads=(16, 16)):
        super().__init__()
        _ensure()
        from stage2.models.ddt3d import DiTwDDTHead

        self.model = DiTwDDTHead(
            latent_size=latent_tokens, in_channels=in_channels,
            hidden_size=hidden, depth=depth, num_heads=num_heads,
        )
        self.latent_tokens = latent_tokens
        self.in_channels = in_channels
        self.shift_dim = latent_tokens * in_channels
        self.axes = Axes(layout=Layout.TOKEN_SET, patch_stride=None,
                         patchify="neck", varlen=False, camera_path="encoder")

    def __call__(self, x_t: LatentBundle, t: torch.Tensor, cond: CondBundle) -> torch.Tensor:
        if x_t.x.shape[1] != self.latent_tokens:
            raise ValueError(
                f"3DDiT is fixed at {self.latent_tokens} tokens (pos_embed is a "
                f"learned parameter, not interpolated); got {x_t.x.shape[1]}"
            )
        ci = cond.ctx_latent.x if cond.ctx_latent is not None else None
        return self.model(x_t.x, t, ci=ci)


class LatentImageRenderer(nn.Module):
    """3DRAE `LatentImageDecoder`: 1024 tokens + per-view rays -> RGB."""

    def __init__(self, hidden_in: int = 768, hidden: int = 768, patch_size: int = 14,
                 depth: int = 16, num_heads: int = 16, ckpt: Optional[str] = None,
                 repo_root: Optional[str] = None):
        super().__init__()
        _ensure()
        from stage1.decoders.latent_image_decoder import LatentImageDecoder

        self.model = LatentImageDecoder(
            hidden_size_input=hidden_in, hidden_size=hidden,
            patch_size=patch_size, depth=depth, num_heads=num_heads,
        )
        if ckpt:
            from utils.weights import load_safetensors
            root = repo_root or str(paths.REPO_ROOTS["3drae"])
            load_safetensors(self.model, f"{root}/{ckpt}", strict=True)
        self.patch_size = patch_size
        self.axes = Axes(layout=Layout.TOKEN_SET, patch_stride=patch_size,
                         patchify="neck", varlen=False, camera_path="token")

    def __call__(self, z: LatentBundle, cams: Cameras) -> DecodedScene:
        H, W = cams.image_hw
        rays = cams.plucker((H, W)).permute(0, 1, 3, 4, 2)   # [B,V,H,W,6]
        out = self.model(z.x, rays)
        rgb = self.model.unpatchify(out.logits, original_image_size=(H, W))
        return DecodedScene(rgb=rgb)
