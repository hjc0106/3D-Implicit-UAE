"""The four bundles plus the four contract axes.

Design rationale (why these shapes):

Every module in 3DRAE / OneWorld / VGGT-Diff can be described as taking a
`CondBundle` and a noisy `LatentBundle` and producing a clean `LatentBundle`.
The three repos differ only in *layout* and in *where patchification happens*,
so the bundles carry a `layout` tag and every seam asserts it.

Three axes are recorded on each module (see `Axes`); a fourth (`param`) lives on
the objective. Two modules may only be spliced when their axes are compatible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional

import torch


class Layout(str, Enum):
    """Where the latent lives. This is the hardest boundary in the whole design."""

    # 3DRAE: a *set* of `n` tokens with no spatial grid. Patchification happened
    # upstream in the neck, so a grid-shaped decoder cannot consume this.
    TOKEN_SET = "token_set"

    # OneWorld: a full V x h x w grid, one token per H/14 pixel. Channel-only
    # compression (1024 geometry + 32 appearance). Grid-shaped heads work.
    GRID = "grid"

    # VGGT-Diff: a Wan VAE grid at H/16; conditioning rides in extra *channels*
    # (Plucker unshuffled to 384, Omega projected to 32) rather than in tokens.
    GRID_CHANNEL_COND = "grid_channel_cond"


class Param(str, Enum):
    """What the denoiser predicts. Mismatching this with the objective is silent."""

    VELOCITY = "v"   # v = noise - x0 ; target = x0 - x1 (3DRAE, VGGT-Diff)
    X0 = "x0"        # cleaner prediction (OneWorld WanPi3Flow)


PATCHIFY_STAGE = Literal["encoder", "neck", "backbone"]


@dataclass
class Axes:
    """Compatibility declaration. Checked at every splice."""

    layout: Layout
    patch_stride: Optional[int]      # 14 for 3DRAE/OneWorld, 16 for VGGT-Diff
    patchify: PATCHIFY_STAGE
    param: Optional[Param] = None    # only denoisers/objectives set this
    varlen: bool = True              # False only for 3DRAE's fixed-1024 set
    camera_path: Literal["none", "token", "channel", "encoder"] = "none"

    def assert_compatible_with(self, other: "Axes", seam: str, *,
                               check_param: bool = False,
                               check_stride: bool = True) -> None:
        if self.layout != other.layout:
            raise ValueError(
                f"[{seam}] layout mismatch: {self.layout.value} vs {other.layout.value}"
            )
        if check_stride and self.patch_stride != other.patch_stride:
            raise ValueError(
                f"[{seam}] patch stride mismatch: {self.patch_stride} vs "
                f"{other.patch_stride}. Re-patchify explicitly (unfold + linear); "
                f"do not interpolate."
            )
        if self.varlen != other.varlen:
            raise ValueError(
                f"[{seam}] varlen mismatch: {self.varlen} vs {other.varlen}. "
                f"A fixed-token-set module has its token count baked into its "
                f"positional embedding."
            )
        if check_param and self.param != other.param:
            raise ValueError(
                f"[{seam}] parameterization mismatch: {self.param} vs {other.param}"
            )


@dataclass
class FeatureBundle:
    """GeometryEncoder output. `tokens` is always the canonical currency."""

    tokens: torch.Tensor          # [B, V, P, D_enc]  P = gh*gw
    grid_hw: tuple[int, int]      # (gh, gw)
    axes: Axes
    pts3d: Optional[torch.Tensor] = None    # [B,V,3,gh,gw] world frame
    conf: Optional[torch.Tensor] = None     # [B,V,1,gh,gw]
    depth: Optional[torch.Tensor] = None    # [B,V,1,gh,gw]

    def validate(self) -> "FeatureBundle":
        if self.tokens.ndim != 4:
            raise ValueError(f"tokens must be [B,V,P,D], got {tuple(self.tokens.shape)}")
        gh, gw = self.grid_hw
        if self.tokens.shape[2] != gh * gw:
            raise ValueError(
                f"token count {self.tokens.shape[2]} != grid {gh}x{gw}={gh*gw}"
            )
        return self


@dataclass
class LatentBundle:
    """The denoising target. Shape is determined by `axes.layout`."""

    x: torch.Tensor               # see table below
    axes: Axes
    mask: Optional[torch.Tensor] = None   # token-level validity, same leading dims

    #   layout=TOKEN_SET          -> [B, n, D]                    (3DRAE: [B,1024,768])
    #   layout=GRID               -> [B, V, D, gh, gw]            (OneWorld: 1056ch)
    #   layout=GRID_CHANNEL_COND  -> [B, V, D, gh, gw]            (VGGT: 16ch, H/16)

    def validate(self) -> "LatentBundle":
        if self.axes.layout is Layout.TOKEN_SET:
            if self.x.ndim != 3:
                raise ValueError(f"TOKEN_SET latent must be [B,n,D], got {tuple(self.x.shape)}")
        else:
            if self.x.ndim != 5:
                raise ValueError(f"grid latent must be [B,V,D,h,w], got {tuple(self.x.shape)}")
        return self


@dataclass
class CondBundle:
    """Everything that conditions the denoiser, split by *injection path*.

    Keeping these as four separate fields rather than one dict is the point:
    they are not interchangeable, and each maps to a different piece of code in
    every repo.
    """

    axes: Axes

    # clean observed latent; the thing being *completed*
    ctx_latent: Optional[LatentBundle] = None

    # added to every token before the backbone (OneWorld main_camera /
    # main_condition_input)
    per_token: Optional[torch.Tensor] = None     # [B,V,P,D_tok]

    # concatenated on the channel axis (VGGT-Diff Plucker 384 / Omega 32)
    per_channel: Optional[torch.Tensor] = None   # [B,V,C,h,w]

    # AdaLN / Fourier scalar modulation: timestep, text, CFG label
    scalar: Optional[torch.Tensor] = None        # [B, d_scalar]

    # explicit position code when the backbone does not derive it
    pos: Optional[torch.Tensor] = None

    cams: Optional["Cameras"] = None             # type: ignore[name-defined]


@dataclass
class DecodedScene:
    """Renderer output. Any subset may be present; objectives pick what they use."""

    rgb: Optional[torch.Tensor] = None          # [B,V,3,H,W] in [0,1]
    pts3d: Optional[torch.Tensor] = None        # [B,V,3,H,W]
    conf: Optional[torch.Tensor] = None         # [B,V,1,H,W]
    gaussians: Optional[dict] = None            # OneWorld 83-ch parameterization
    extras: dict = field(default_factory=dict)
