"""Camera buffer and its normalization contract.

The single most important thing in this file is `CameraFrame`: it records *how*
the camera tensors were canonicalized. Two modules built against different
frames will silently produce garbage rather than raising, so every adapter must
carry its frame and every seam must assert frame equality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import torch


class CameraFrame(str, Enum):
    """How a set of cameras has been expressed. Treat as a type tag, not a hint."""

    # Raw dataset / world coordinates. Never feed this to a trained latent module.
    DATASET = "dataset"

    # OneWorld `canonicalize_cameras`: reference-relative pose, scale normalized
    # by the max absolute component. Declared part of the latent contract by
    # OneWorld's own rae/camera.py docstring.
    REFERENCE_RELATIVE_MAXABS = "ref_rel_maxabs"

    # VGGT-Diff: Omega predicts in its own frame, then Umeyama-aligned onto the
    # input cameras. Target w2c/K come from Omega, source cams from the caller.
    OMEGA_UMEYAMA_TO_INPUT = "omega_umeyama"

    # No geometry encoder in the loop; poses are trusted as given (3DRAE stage-1
    # style: only per-view Plucker rays are consumed, poses never re-normalized).
    PASSTHROUGH = "passthrough"


@dataclass
class CameraFrameInfo:
    """Audit trail for a CameraFrame. Mirrors OneWorld's metadata dump."""

    frame: CameraFrame
    reference_c2w: Optional[torch.Tensor] = None  # [4,4]
    scale: Optional[float] = None
    scale_definition: str = ""
    inverse: str = ""
    versions: dict[str, str] = field(default_factory=dict)


@dataclass
class Cameras:
    """Camera bundle. Shapes are the contract; violations must raise, not broadcast.

    c2w / w2c: [B, V, 4, 4]
    K:         [B, V, 3, 3]
    image_hw:  (H, W) of the *image*, not of any latent grid.
    """

    c2w: torch.Tensor
    K: torch.Tensor
    image_hw: tuple[int, int]
    frame: CameraFrame = CameraFrame.PASSTHROUGH
    ref_idx: int = 0
    info: Optional[CameraFrameInfo] = None

    # ---- derived ----

    @property
    def views(self) -> int:
        return self.c2w.shape[1]

    @property
    def w2c(self) -> torch.Tensor:
        return torch.linalg.inv(self.c2w)

    def validate(self) -> "Cameras":
        if self.c2w.ndim != 4 or self.c2w.shape[-2:] != (4, 4):
            raise ValueError(f"c2w must be [B,V,4,4], got {tuple(self.c2w.shape)}")
        if self.K.ndim != 4 or self.K.shape[-2:] != (3, 3):
            raise ValueError(f"K must be [B,V,3,3], got {tuple(self.K.shape)}")
        if self.c2w.shape[:2] != self.K.shape[:2]:
            raise ValueError(
                f"c2w/K batch-view mismatch: {tuple(self.c2w.shape)} vs "
                f"{tuple(self.K.shape)}"
            )
        if not (0 <= self.ref_idx < self.views):
            raise ValueError(f"ref_idx {self.ref_idx} out of range for V={self.views}")
        return self

    # ---- agreement ----

    def assert_same_frame(self, other: "Cameras", seam: str) -> None:
        """Guard every module boundary. Silent mismatch is the #1 failure mode."""
        if self.frame != other.frame:
            raise ValueError(
                f"[{seam}] camera frame mismatch: {self.frame.value} vs "
                f"{other.frame.value}. Re-canonicalize explicitly; do not mix."
            )
        if self.views != other.views:
            raise ValueError(f"[{seam}] view count {self.views} vs {other.views}")

    # ---- geometry ----

    def plucker(self, grid_hw: tuple[int, int], normalize_dirs: bool = True):
        """Per-pixel rays in *this* frame, shaped [B,V,6,gh,gw].

        Channel order matches neither repo by accident: we emit (dir, moment)
        and let adapters permute. VGGT-Diff wants (dir, moment) then a
        PixelUnshuffle(8); 3DRAE wants raw 6ch and its own PatchEmbed(p=14).
        """
        gh, gw = grid_hw
        device, dtype = self.c2w.device, self.c2w.dtype
        ys = (torch.arange(gh, device=device, dtype=dtype) + 0.5) / gh * self.image_hw[0]
        xs = (torch.arange(gw, device=device, dtype=dtype) + 0.5) / gw * self.image_hw[1]
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")

        pix = torch.stack([xx, yy, torch.ones_like(xx)], dim=-1)  # [gh,gw,3]
        pix = pix.view(1, 1, gh * gw, 3).expand(self.c2w.shape[0], self.views, -1, -1)
        kinv = torch.linalg.inv(self.K)  # [B,V,3,3]
        dirs_cam = torch.einsum("bvij,bvpj->bvpi", kinv, pix)
        if normalize_dirs:
            dirs_cam = dirs_cam / dirs_cam.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        rot = self.c2w[..., :3, :3]
        dirs_world = torch.einsum("bvij,bvpj->bvpi", rot, dirs_cam)
        moments = torch.cross(self.c2w[..., :3, 3].unsqueeze(2).expand_as(dirs_world),
                              dirs_world, dim=-1)
        rays = torch.cat([dirs_world, moments], dim=-1)  # [B,V,P,6]
        return rays.view(*rays.shape[:2], gh, gw, 6).permute(0, 1, 4, 2, 3).contiguous()


def canonicalize_reference_relative(
    c2w: torch.Tensor, K: torch.Tensor, image_hw: tuple[int, int], ref_idx: int = 0
) -> Cameras:
    """Reference-relative pose + max-abs-component scale (OneWorld's contract).

    This is a deliberate reimplementation of OneWorld `canonicalize_cameras`
    semantics so that the unified repo owns the transform. If you change it you
    invalidate every OneWorld-derived latent and must re-run stats extraction.
    """
    B, V = c2w.shape[:2]
    ref = c2w[:, ref_idx : ref_idx + 1]  # [B,1,4,4]
    ref_inv = torch.linalg.inv(ref)

    # translation into reference camera frame, then isotropic scale
    trans = c2w[..., :3, 3]                                    # [B,V,3]
    trans_ref = torch.einsum("bvij,bvj->bvi", ref_inv[..., :3, :3].expand(B, V, 3, 3),
                             trans - ref[:, 0, :3, 3].unsqueeze(1))
    scale = trans_ref.abs().amax(dim=(1, 2))                   # [B]
    scale = torch.where(scale > 1e-8, scale, torch.ones_like(scale))

    rel = torch.einsum("bvij,bjk->bvik", ref_inv.expand(B, V, 4, 4), c2w)
    rel = rel.clone()
    rel[..., :3, 3] = rel[..., :3, 3] / scale.view(B, 1, 1)

    info = CameraFrameInfo(
        frame=CameraFrame.REFERENCE_RELATIVE_MAXABS,
        reference_c2w=c2w[0, ref_idx].detach().clone(),
        scale=float(scale.mean()),
        scale_definition="max abs component of reference-frame translation",
        inverse="X_dataset = R_ref @ (scale * X_canonical) + t_ref",
    )
    return Cameras(
        c2w=rel, K=K, image_hw=image_hw,
        frame=CameraFrame.REFERENCE_RELATIVE_MAXABS,
        ref_idx=ref_idx, info=info,
    ).validate()
