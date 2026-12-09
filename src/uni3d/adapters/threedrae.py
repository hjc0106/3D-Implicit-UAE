"""3DRAE adapters: DINOv2 encoder + LatentFuseNeck compressor + 3DDiT + decoders.

Everything here wraps the *real* modules from the 3DRAE repo (imported through
`uni3d.paths`); nothing is reimplemented. Only shape plumbing is ours.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .. import paths
from ..contracts.bundles import (
    Axes, CondBundle, DecodedScene, FeatureBundle, Layout, LatentBundle, Param,
)
from ..contracts.cameras import Cameras


def _ensure() -> None:
    paths.add("3drae")


def _same_device(a: torch.device, b: torch.device) -> bool:
    """Compare devices so that `cuda` vs `cuda:0` — the same device — are equal.

    `torch.device("cuda") == torch.device("cuda:0")` is `False`, so a naive `==`
    rejects a perfectly valid pairing. An unspecified index means "the current
    one", which is the same thing for our purposes.
    """
    a, b = torch.device(a), torch.device(b)
    if a.type != b.type:
        return False
    if a.type == "cpu":
        return True
    return a.index is None or b.index is None or a.index == b.index


def module_device(module: nn.Module, seam: str) -> torch.device:
    """The single device a module lives on.

    A module split across devices cannot be a splice target: `encode` would then
    be right about *half* of its parameters. Say so here rather than letting the
    neck fail on whichever tensor it touches first.
    """
    devs = {p.device for p in module.parameters()} | {b.device for b in module.buffers()}
    if not devs:
        raise ValueError(
            f"[{seam}] module has no parameters or buffers; cannot infer its device"
        )
    if len(devs) > 1:
        raise ValueError(
            f"[{seam}] module is split across devices {sorted(str(d) for d in devs)}; "
            f"call .to(single_device) before splicing."
        )
    return next(iter(devs))


def cameras_to(cams: Cameras, device, seam: str = "cameras_to") -> Cameras:
    """Move a `Cameras` bundle. Lives in the adapter because the contract cannot.

    `Cameras` is a dataclass with no `.to()` and `src/uni3d/contracts/` is frozen,
    so the only place a device move can be expressed is an adapter. Returns a new
    bundle (the input is not mutated); `image_hw` is device-free and carried over.
    """
    import dataclasses

    target = torch.device(device)
    if _same_device(cams.c2w.device, target) and _same_device(cams.K.device, target):
        return cams
    if not _same_device(cams.c2w.device, cams.K.device):
        raise ValueError(
            f"[{seam}] Cameras is internally inconsistent: c2w on {cams.c2w.device} "
            f"but K on {cams.K.device}. Rebuild Cameras with one device."
        )
    return dataclasses.replace(
        cams, c2w=cams.c2w.to(target), K=cams.K.to(target)
    ).validate()


def align_cams(cams: Cameras, module: nn.Module, seam: str,
               move: bool = False) -> Cameras:
    """Make `cams` agree with `module`'s device, or raise naming both devices.

    `move=False` (the default) is a pure check: a mismatched pair raises a
    `ValueError` that names both devices. The alternative is `torch.cat` dying
    inside `latent_fuse.py:139` with a message that names neither the seam nor
    the fix. `move=True` is the adapter-owned alignment, for callers that know
    the cams were built on CPU by a dataset and belong on the model's device.
    """
    target = module_device(module, seam)
    got = torch.device(cams.c2w.device)
    if not _same_device(cams.K.device, got):
        raise ValueError(
            f"[{seam}] Cameras is internally inconsistent: c2w on {got} but K on "
            f"{cams.K.device}. Rebuild Cameras with one device."
        )
    if _same_device(got, target):
        return cams
    if not move:
        raise ValueError(
            f"[{seam}] device mismatch: Cameras on {got}, model on {target}. "
            f"Cameras has no .to(); either move it with "
            f"`cameras_to(cams, '{target}')` / `encode(..., move_cams=True)`, "
            f"or build the cameras on {target}."
        )
    return cameras_to(cams, target, seam)


def assert_plain(tensor: torch.Tensor, seam: str) -> torch.Tensor:
    """The seam guard for T06: an inference tensor here is an unrecoverable bug.

    `OmegaRuntime` produces inference tensors, and 3DRAE's neck tries to save its
    input for backward at `latent_fuse.py:91`. If one slips through, the failure
    surfaces as a raw RuntimeError deep inside the neck; assert it here instead.
    """
    if tensor.is_inference():
        raise ValueError(
            f"[{seam}] got an inference tensor (produced under "
            f"torch.inference_mode()). The neck must save it for backward and "
            f"cannot. Convert it with `detach().clone()` *outside* inference mode "
            f"— a clone made inside the scope is still an inference tensor."
        )
    return tensor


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
               images: torch.Tensor | None = None,
               move_cams: bool = False) -> LatentBundle:
        B, V, P, D = feats.tokens.shape
        # --- T06 seam guards. Order matters: every check that can produce a
        # clear error runs before the neck, so the neck only ever sees input
        # that satisfies its (undocumented, implicit) expectations.
        assert_plain(feats.tokens, "neck: feats.tokens")
        cams = align_cams(cams, self.neck, "neck", move=move_cams)

        # The neck's `pose_img_embed` is a conv with stride = patch_size, and
        # its output is *added* to the projected encoder tokens. Those two
        # counts must agree or the add silently broadcasts into a bigger
        # tensor. Derive both counts instead of trusting the caller's grid_hw.
        H, W = cams.image_hw
        stride = self.axes.patch_stride
        pose_p = (H // stride) * (W // stride)
        if pose_p != P:
            raise ValueError(
                f"[neck] encoder gave P={P} tokens ([B,V,P,D]={tuple(feats.tokens.shape)}) "
                f"but the neck re-embeds rays at patch_size={stride} over "
                f"image_hw=({H},{W}), giving {pose_p} pose tokens. The neck ADDS "
                f"the two and would broadcast instead of failing. Make the neck's "
                f"patch_size equal the encoder's stride and build cams.image_hw so "
                f"that (H//{stride})*(W//{stride}) == {P}."
            )
        if feats.axes.patch_stride not in (None, stride):
            raise ValueError(
                f"[neck] feature axes declare patch_stride={feats.axes.patch_stride} "
                f"but this neck is built for patch_size={stride}. Re-patchify "
                f"explicitly; do not interpolate position embeddings."
            )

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
                 hidden=(1152, 2048), depth=(28, 2), num_heads=(16, 16),
                 ckpt: Optional[str] = None, repo_root: Optional[str] = None):
        super().__init__()
        _ensure()
        from stage2.models.ddt3d import DiTwDDTHead

        self.model = DiTwDDTHead(
            latent_size=latent_tokens, in_channels=in_channels,
            hidden_size=hidden, depth=depth, num_heads=num_heads,
        )
        # `ckpt` is a *behavioural* knob, not just a convenience: at random init
        # `DDTFinalLayer.linear` is zero-initialised (ddt3d.py:173-175), so the
        # velocity is identically 0 and every gradient w.r.t. the neck is 0 too.
        # Loading the released weights is the only way to get a non-degenerate
        # signal out of this module.
        if ckpt:
            from utils.weights import load_safetensors
            root = repo_root or str(paths.REPO_ROOTS["3drae"])
            load_safetensors(self.model, f"{root}/{ckpt}", strict=True)
        self.latent_tokens = latent_tokens
        self.in_channels = in_channels
        self.shift_dim = latent_tokens * in_channels
        # `patch_stride=None` is a claim, not a gap: the input is a TOKEN_SET
        # with no grid, so this denoiser is stride-agnostic (the released 3DRAE
        # chain feeds it from a p14 neck; M2 feeds it from a p16 neck). `param`
        # is the *objective's* axis and this module predicts velocity — leaving
        # it unset let a VELOCITY/X0 splice go uncaught, so it is declared here
        # exactly as VGGTDiffDenoiser does.
        self.axes = Axes(layout=Layout.TOKEN_SET, patch_stride=None,
                         patchify="neck", param=Param.VELOCITY,
                         varlen=False, camera_path="encoder")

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
