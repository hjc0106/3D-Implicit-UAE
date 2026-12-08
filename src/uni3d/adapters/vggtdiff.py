"""VGGT-Diff adapters: VGGT-Omega geometry encoder + channel-concatenated conditioning.

The distinguishing structural choice of VGGT-Diff is that geometry conditioning
does NOT ride in tokens. It is projected into extra *input channels* of the DiT:
    Plucker 6ch --PixelUnshuffle(8)--> 384ch
    Omega tokens [P,2048] --LayerNorm+Linear--> 32ch
and everything is concatenated before a single Conv3d patch embed.

Channel budget at the DiT input (verified against vggtdiff/checkpoint.py):
    452 = 16 (RGB VAE latent) + 4 (I2V mask) + 384 (Plucker) + 32 (Omega) + 16 (y)
    420 = 452 - 32   ->  `_replace_patch_embedding(model, 420)` then `expand(+32)`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from .. import paths
from ..contracts.bundles import Axes, CondBundle, DecodedScene, FeatureBundle, Layout, LatentBundle, Param
from ..contracts.cameras import CameraFrame, Cameras

# ---- frozen channel budget, single source of truth ----
LATENT_CH = 16
MASK_CH = 4
PLUCKER_CH = 384        # 6 * 8**2
OMEGA_CH = 32
Y_CH = 16
DIT_IN_TOTAL = 452
DIT_IN_PRE_OMEGA = DIT_IN_TOTAL - OMEGA_CH   # 420
DIT_WIDTH = 5120        # Wan-14B in this repo's config (dim/ffn 5120/13824, 40 blk)


def _ensure() -> None:
    paths.add("vggtdiff")


@dataclass
class OmegaPriors:
    """What Omega gives for free. Reusable as supervision without any decoder."""

    tokens: torch.Tensor      # [1, P, 2048]
    xyz: torch.Tensor         # [V, P, 3] world frame after Umeyama alignment
    confidence: torch.Tensor  # [V, P]
    target_w2c: torch.Tensor  # [V,4,4]
    target_K: torch.Tensor    # [V,3,3]


class OmegaGeometryEncoder(nn.Module):
    """VGGT-Omega at a single aggregator layer, pooled to a patch grid.

    This is the most reusable module in the three repos: it hands back world-frame
    pointmaps + confidences, which means a downstream architecture can train a
    *pointmap distillation* loss with no DPT head at all.
    """

    axes = Axes(layout=Layout.GRID_CHANNEL_COND, patch_stride=16,
                patchify="backbone", varlen=True, camera_path="channel")

    def __init__(self, checkpoint: str = "", device: str = "cuda",
                 layer_index: int = 23, image_resolution: int = 512,
                 default_checkpoint: bool = True):
        super().__init__()
        _ensure()
        paths.add_pkg("vggt_omega")      # VGGT-Diff imports but does not vendor it
        if default_checkpoint and not checkpoint:
            checkpoint = str(paths.WEIGHTS["vggt_omega"])
        from vggtdiff.omega import OmegaRuntime

        self.runtime = OmegaRuntime(checkpoint_path=checkpoint, device=device,
                                    layer_index=layer_index,
                                    image_resolution=image_resolution)
        self.out_dim = 2048
        self.patch_stride = 16
        self.layer_index = layer_index

    def __call__(self, images: torch.Tensor, cams: Cameras) -> tuple[FeatureBundle, OmegaPriors]:
        """OmegaRuntime takes `list[PIL.Image]` in, not tensors.

        So this adapter is the one place in the unified pipeline that leaves tensor
        space. It also means Omega cannot be backward-differentiated: it is a frozen
        teacher whose pointmaps are *supervision*, never a trainable encoder. Any
        architecture that wants gradients through it must use Pi3/DINO instead.

        `cams` supplies the grid shape and (optionally) the target extrinsics for the
        Umeyama alignment; the returned frame is OMEGA_UMEYAMA_TO_INPUT.
        """
        if cams.frame is CameraFrame.OMEGA_UMEYAMA_TO_INPUT:
            raise ValueError("cameras are already Omega-aligned; do not re-run Omega")
        pil = _to_pil_list(images)                    # [V] PIL, batch must be 1
        V = len(pil)
        raw_w2c = cams.w2c[0].detach().float()
        raw_K = cams.K[0].detach().float()
        out = self.runtime(pil, raw_w2c=raw_w2c, raw_intrinsics=raw_K,
                           num_output_frames=V)
        # `omega_tokens` is `tokens[0]`, i.e. [V, P, 2048] — batch is squeezed
        # because OmegaRuntime is batch-1. Do not assume a leading batch axis.
        tok = out["omega_tokens"]
        if tok.ndim != 3:
            raise ValueError(f"omega_tokens must be [V,P,D], got {tuple(tok.shape)}")
        tv, P, D = tok.shape
        if tv != V:
            raise ValueError(f"omega_tokens views {tv} != images {V}")
        H, W = cams.image_hw
        # Omega resizes to `image_resolution` (default 512) before its aggregator,
        # so P is ~(512/16)**2 = 1024 tokens per view and is INDEPENDENT of the
        # input image size. Dividing the original H,W by stride is therefore
        # wrong by construction; factor P against the aspect ratio instead.
        gh, gw = _factor(P, W / H)
        feats = FeatureBundle(
            tokens=tok.unsqueeze(0).contiguous(),      # [1, V, P, D]
            grid_hw=(gh, gw),
            axes=self.axes,
            # omega_xyz is [V, P, 3] -> [V,gh,gw,3] -> [1, V, 3, gh, gw].
            # Permute order is (V, xyz, h, w): channel axis must land at dim 2.
            pts3d=out["omega_xyz"].view(V, gh, gw, 3).permute(0, 3, 1, 2)
                  .unsqueeze(0).contiguous(),
            conf=out["omega_confidence"].view(V, 1, gh, gw).unsqueeze(0),
        ).validate()
        priors = OmegaPriors(
            tokens=tok, xyz=out["omega_xyz"], confidence=out["omega_confidence"],
            target_w2c=out["omega_target_w2c"], target_K=out["omega_target_intrinsics"],
        )
        return feats, priors


def _to_pil_list(images: torch.Tensor) -> list:
    """[1,V,3,H,W] in [0,1] -> list of V PIL images. Omega's hard boundary."""
    from PIL import Image

    if images.ndim != 5 or images.shape[0] != 1:
        raise ValueError(
            f"OmegaRuntime is batch-1 and takes PIL input; got {tuple(images.shape)}"
        )
    arr = (images[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1)
    return [Image.fromarray(a.cpu().numpy()) for a in arr]


def _factor(n: int, aspect: float) -> tuple[int, int]:
    best = None
    for h in range(1, int(n ** 0.5) + 1):
        if n % h:
            continue
        w = n // h
        for hh, ww in ((h, w), (w, h)):
            err = abs(ww / hh - aspect)
            if best is None or err < best[0]:
                best = (err, hh, ww)
    if best is None:
        raise ValueError(f"cannot factor {n} tokens into a grid")
    return best[1], best[2]


class OmegaChannelConditioner(nn.Module):
    """`OmegaGridAdapter`: Omega tokens -> geometry-routed target-frame channels.

    Despite the name "adapter", this is a renderer: it splats source-view features
    onto target cameras using Omega's pointmaps. Output is [B, C, F, H, W] where
    F = 1 source frame + `num_output_frames` targets.
    """

    def __init__(self, token_dim: int = 2048, out_channels: int = OMEGA_CH,
                 router_mode: str = "soft_multilayer"):
        super().__init__()
        _ensure()
        from diffsynth.models.omega_condition import OmegaGridAdapter

        self.adapter = OmegaGridAdapter(token_dim=token_dim,
                                        output_channels=out_channels,
                                        router_mode=router_mode)
        self.out_channels = out_channels

    def forward(self, tokens: torch.Tensor, output_hw: tuple[int, int],
                num_output_frames: int, priors: "OmegaPriors | None" = None) -> torch.Tensor:
        """Returns [B, F, C, h, w] on the latent grid, not [B,V,P,C].

        The adapter renders source features into target frames using Omega's
        geometry, so it is a *renderer* in disguise; `num_output_frames` must be
        the number of target views and `output_hw` the latent grid.
        """
        geom = {}
        if priors is not None:
            geom = dict(omega_xyz=priors.xyz, omega_confidence=priors.confidence,
                        omega_target_w2c=priors.target_w2c,
                        omega_target_intrinsics=priors.target_K)
        return self.adapter(tokens, output_hw=output_hw,
                            num_output_frames=num_output_frames, **geom)


class PluckerChannelBuilder:
    """6ch rays -> 384ch via PixelUnshuffle(8), matching vggtdiff/camera.py."""

    def __init__(self, downsample: int = 8):
        self.unshuffle = nn.PixelUnshuffle(downsample)
        self.downsample = downsample

    def __call__(self, cams: Cameras, grid_hw: tuple[int, int]) -> torch.Tensor:
        gh, gw = grid_hw
        rays = cams.plucker((gh, gw))                 # [B,V,6,gh,gw]
        return self.unshuffle(rays)                   # [B,V,6*d^2,gh/d,gw/d]


class VGGTDiffDenoiser(nn.Module):
    """Wan DiT with the 452-channel input contract. Velocity parameterization."""

    def __init__(self, model, latent_hw: tuple[int, int] = (32, 32)):
        super().__init__()
        _ensure()
        self.model = model
        self.latent_hw = latent_hw
        self.axes = Axes(layout=Layout.GRID_CHANNEL_COND, patch_stride=16,
                         patchify="backbone", param=Param.VELOCITY,
                         varlen=True, camera_path="channel")

    def channel_plan(self) -> dict[str, int]:
        return {
            "latent": LATENT_CH, "mask": MASK_CH, "plucker": PLUCKER_CH,
            "omega": OMEGA_CH, "y": Y_CH, "total": DIT_IN_TOTAL,
        }

    def __call__(self, x_t: LatentBundle, t: torch.Tensor, cond: CondBundle) -> torch.Tensor:
        raised = self.model.in_dim if hasattr(self.model, "in_dim") else DIT_IN_TOTAL
        if raised != DIT_IN_TOTAL:
            raise ValueError(
                f"DiT in_dim is {raised}, expected {DIT_IN_TOTAL}. "
                f"Run configure_dit(..., omega=True) before splicing."
            )
        x = torch.cat([x_t.x, cond.per_channel], dim=2)
        return self.model(x, t)
