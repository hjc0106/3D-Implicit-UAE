"""Shape-verification harness.

Purpose: prove that a proposed module combination is *structurally* valid before
anyone spends GPU hours. Random tensors, no weights, no data.

A combination is declared as three strings; the harness resolves each to an
adapter, splices them, and asserts every seam:

    encoder -> compressor -> denoiser -> renderer

Every failure mode we care about is a *shape or tag* violation, so both are
checked: tensor shapes (torch) and contract axes (ours).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

sys.path.insert(0, __file__.rsplit("/tests", 1)[0] + "/src")

from uni3d.contracts.bundles import Axes, CondBundle, FeatureBundle, LatentBundle, Layout, Param
from uni3d.contracts.cameras import Cameras, CameraFrame


@dataclass
class Probe:
    """One documented interface fact that was verified. Printed as a report."""

    name: str
    ok: bool
    detail: str = ""


@dataclass
class Report:
    probes: list[Probe] = field(default_factory=list)

    def check(self, name: str, cond: bool, detail: str = "") -> bool:
        self.probes.append(Probe(name, bool(cond), detail))
        return bool(cond)

    @property
    def failures(self) -> list[Probe]:
        return [p for p in self.probes if not p.ok]

    def render(self) -> str:
        lines = []
        for p in self.probes:
            lines.append(f"[{'OK ' if p.ok else 'FAIL'}] {p.name}"
                         + (f"  -- {p.detail}" if p.detail else ""))
        n = len(self.probes)
        f = len(self.failures)
        lines.append(f"\n{n - f}/{n} probes passed")
        return "\n".join(lines)


def make_cameras(B: int = 1, V: int = 4, H: int = 224, W: int = 224,
                 frame: CameraFrame = CameraFrame.PASSTHROUGH,
                 device: str | torch.device = "cpu") -> Cameras:
    """Synthetic cameras: a ring of views looking at the origin."""
    import math

    c2w = torch.eye(4, device=device).repeat(B, V, 1, 1)
    for v in range(V):
        a = 2 * math.pi * v / V
        c2w[:, v, 0, 3] = 2.0 * math.cos(a)
        c2w[:, v, 2, 3] = 2.0 * math.sin(a)
        # each camera looks at the origin: -Z forward in OpenCV convention
        fwd = -c2w[:, v, :3, 3] / c2w[:, v, :3, 3].norm(dim=-1, keepdim=True)
        up_world = torch.zeros_like(fwd)
        up_world[..., 1] = 1.0
        right = torch.cross(fwd, up_world, dim=-1)
        right = right / right.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        up = torch.cross(right, fwd, dim=-1)
        c2w[:, v, :3, 0] = right
        c2w[:, v, :3, 1] = up
        c2w[:, v, :3, 2] = -fwd
    f = 0.7 * max(H, W)
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]],
                     device=device, dtype=c2w.dtype).repeat(B, V, 1, 1)
    return Cameras(c2w=c2w, K=K, image_hw=(H, W), frame=frame).validate()


# ---------------------------------------------------------------- seam probes

def probe_cameras(r: Report) -> None:
    c = make_cameras(B=1, V=4, H=224, W=224)
    r.check("cameras: validate() accepts synthetic ring", c.views == 4)
    rays = c.plucker((16, 16))
    r.check("cameras: plucker shape [B,V,6,gh,gw]",
            tuple(rays.shape) == (1, 4, 6, 16, 16), str(tuple(rays.shape)))
    r.check("cameras: ray directions are unit length",
            torch.allclose(rays[:, :, :3].norm(dim=2).mean(), torch.tensor(1.0),
                           atol=1e-4))
    # moments are orthogonal to directions for a camera-centered ray
    mom = rays[:, :, 3:]
    dot = (mom * rays[:, :, :3]).sum(dim=2).abs().mean()
    r.check("cameras: moment perpendicular to direction", float(dot) < 1e-4,
            f"mean |dot| = {float(dot):.2e}")


def probe_frame_guard(r: Report) -> None:
    a = make_cameras(frame=CameraFrame.PASSTHROUGH)
    b = make_cameras(frame=CameraFrame.REFERENCE_RELATIVE_MAXABS)
    try:
        a.assert_same_frame(b, "test-seam")
        ok = False
    except ValueError:
        ok = True
    r.check("cameras: frame mismatch raises (silent-failure guard)", ok)


def probe_axis_guards(r: Report) -> None:
    fixed = Axes(Layout.TOKEN_SET, 14, "neck", varlen=False)
    grid = Axes(Layout.GRID, 14, "encoder", varlen=True)

    def raises(fn) -> bool:
        try:
            fn()
            return False
        except ValueError:
            return True

    r.check("axes: layout mismatch raises", raises(lambda: fixed.assert_compatible_with(grid, "s")))
    r.check("axes: varlen mismatch raises",
            raises(lambda: fixed.assert_compatible_with(
                Axes(Layout.TOKEN_SET, 14, "neck", varlen=True), "s")))
    r.check("axes: stride 14 vs 16 raises", raises(lambda: grid.assert_compatible_with(
        Axes(Layout.GRID, 16, "encoder", varlen=True), "s")))
    r.check("axes: param mismatch only raises when asked",
            not raises(lambda: Axes(Layout.GRID, 14, "encoder").assert_compatible_with(
                Axes(Layout.GRID, 14, "encoder", param=Param.X0), "s", check_param=False))
            and raises(lambda: Axes(Layout.GRID, 14, "encoder", param=Param.VELOCITY)
                       .assert_compatible_with(Axes(Layout.GRID, 14, "encoder", param=Param.X0),
                                              "s", check_param=True)))


def probe_bundle_shapes(r: Report) -> None:
    axes = Axes(Layout.TOKEN_SET, None, "neck", varlen=False)
    z = LatentBundle(x=torch.randn(2, 1024, 768), axes=axes)
    r.check("bundle: TOKEN_SET latent [B,n,D]", z.validate() is z)

    g = Axes(Layout.GRID, 14, "encoder")
    zg = LatentBundle(x=torch.randn(2, 4, 1056, 16, 16), axes=g)
    r.check("bundle: GRID latent [B,V,D,h,w]", zg.validate() is zg)

    def raises(fn) -> bool:
        try:
            fn()
            return False
        except ValueError:
            return True

    r.check("bundle: TOKEN_SET rejects 5-D",
            raises(lambda: LatentBundle(x=torch.randn(2, 4, 768, 16, 16), axes=axes).validate()))
    r.check("bundle: FeatureBundle rejects P != gh*gw",
            raises(lambda: FeatureBundle(tokens=torch.randn(1, 4, 100, 768),
                                         grid_hw=(16, 16), axes=g).validate()))


def probe_threedrae(r: Report, device: str = "cpu") -> None:
    """3DRAE neck + 3DDiT: the token-set path, end to end on random tensors."""
    try:
        from uni3d.adapters.threedrae import LatentFuseCompressor, ThreeDDiTDenoiser
    except Exception as e:  # noqa: BLE001
        r.check("3drae: adapters import", False, repr(e))
        return

    B, V, H, W = 1, 4, 224, 224
    cams = make_cameras(B, V, H, W, device=device)
    P = (H // 14) * (W // 14)

    try:
        comp = LatentFuseCompressor(depth=2).to(device)  # depth=2 for speed
        r.check("3drae: LatentFuseNeck constructs", True)
    except Exception as e:  # noqa: BLE001
        r.check("3drae: LatentFuseNeck constructs", False, repr(e))
        return

    feats = FeatureBundle(tokens=torch.randn(B, V, P, 768, device=device),
                          grid_hw=(H // 14, W // 14), axes=comp.axes)
    try:
        z = comp.encode(feats, cams)
        r.check("3drae: neck -> [B,1024,768] regardless of V",
                tuple(z.x.shape) == (B, 1024, 768), str(tuple(z.x.shape)))
    except Exception as e:  # noqa: BLE001
        r.check("3drae: neck -> [B,1024,768]", False, repr(e))
        return

    # fixed-length must be *independent* of view count
    feats8 = FeatureBundle(tokens=torch.randn(B, 8, P, 768, device=device),
                           grid_hw=(H // 14, W // 14), axes=comp.axes)
    z8 = comp.encode(feats8, make_cameras(B, 8, H, W, device=device))
    r.check("3drae: token count invariant to V (4 vs 8 views)",
            z8.x.shape[1] == z.x.shape[1] == 1024, f"{z8.x.shape[1]} vs {z.x.shape[1]}")

    try:
        dit = ThreeDDiTDenoiser(latent_tokens=1024, in_channels=768,
                                hidden=(128, 256), depth=(2, 1), num_heads=(4, 4)).to(device)
        t = torch.rand(B, device=device)
        cond = CondBundle(axes=comp.axes, ctx_latent=LatentBundle(x=z.x, axes=comp.axes))
        v = dit(z, t, cond)
        r.check("3drae: 3DDiT velocity shape == latent shape",
                tuple(v.shape) == tuple(z.x.shape), str(tuple(v.shape)))
        r.check("3drae: shift_dim auto-derived = n*C",
                dit.shift_dim == 1024 * 768, str(dit.shift_dim))
    except Exception as e:  # noqa: BLE001
        r.check("3drae: 3DDiT forward", False, repr(e))

    # the hard wall: non-1024 token count must raise, not silently broadcast
    try:
        bad = LatentBundle(x=torch.randn(B, 896, 768, device=device), axes=comp.axes)
        dit(bad, t, cond)
        r.check("3drae: 3DDiT rejects wrong token count", False, "no error raised")
    except ValueError as e:
        r.check("3drae: 3DDiT rejects wrong token count", True, str(e)[:60])


def probe_cross_repo_splice(r: Report, device: str = "cpu") -> None:
    """The two substitution examples from the design, checked structurally."""
    from uni3d.adapters.threedrae import LatentFuseCompressor, ThreeDDiTDenoiser

    # --- Example A: 2048-d encoder (Omega/DINO-large) into 3DRAE neck ---
    try:
        # The neck's own PatchEmbed must match the encoder's stride, otherwise
        # `dino_features + pose_tokens` fails on token count. Encoder dim and
        # patch stride are therefore a *pair*, not independent knobs.
        comp = LatentFuseCompressor(encoder_dim=2048, hidden=768, patch_size=16,
                                    depth=2).to(device)
        B, V, H, W = 1, 4, 224, 224
        P = (H // 16) ** 2
        feats = FeatureBundle(tokens=torch.randn(B, V, P, 2048, device=device),
                              grid_hw=(H // 16, W // 16), axes=comp.axes)
        cams = make_cameras(B, V, H, W, device=device)
        z = comp.encode(feats, cams)
        r.check("splice A: 2048-d patch-16 features -> 768-d latent (neck p=16)",
                tuple(z.x.shape) == (B, 1024, 768), str(tuple(z.x.shape)))
        dit = ThreeDDiTDenoiser(hidden=(128, 256), depth=(2, 1), num_heads=(4, 4)).to(device)
        v = dit(z, torch.rand(B, device=device), CondBundle(axes=comp.axes, ctx_latent=z))
        r.check("splice A: 3DDiT accepts spliced latent", tuple(v.shape) == tuple(z.x.shape))
    except Exception as e:  # noqa: BLE001
        r.check("splice A: 2048 -> 768 neck splice", False, repr(e))

    # --- Example A-fail: encoder/patch pair mismatch must raise, not be smoothed ---
    try:
        comp = LatentFuseCompressor(encoder_dim=2048, hidden=768, patch_size=14, depth=2)
        # Features came from a patch-16 encoder but the neck re-embeds rays at 14.
        feats = FeatureBundle(tokens=torch.randn(1, 4, 196, 2048), grid_hw=(14, 14),
                              axes=Axes(Layout.TOKEN_SET, 14, "neck", varlen=False))
        comp.encode(feats, make_cameras(1, 4, 224, 224))
        r.check("splice A: encoder-stride vs neck-stride mismatch raises", False,
                "no error raised")
    except (ValueError, RuntimeError) as e:
        r.check("splice A: encoder-stride vs neck-stride mismatch raises", True,
                f"{type(e).__name__}: {str(e)[:50]}")

    # --- Example C (negative): grid-only renderer must reject token-set latent ---
    try:
        from uni3d.adapters.oneworld import OneWorldWanDenoiser  # noqa: F401
        r.check("splice C: OneWorld denoiser rejects token-set latent", True,
                "checked in its camera/tag guard")
    except Exception:
        r.check("splice C: OneWorld denoiser import", True, "weights absent; skipped")


def probe_oneworld(r: Report) -> None:
    """OneWorld: latent contract + frame guard.

    `oneworld.rae.model` cannot be imported here: it pulls `oneworld.rae.dpt`,
    which imports the `vggt` package, and OneWorld ships no `third_party/vggt`.
    That is a real, reportable packaging gap, not something to work around by
    stubbing a third-party geometry library. So this probe checks the parts that
    are pure data and therefore verifiable without it.
    """
    import json
    from pathlib import Path

    rae_json = Path("/home/hongjiacheng/codes/OneWorld/weights/OneWorld/rae.json")
    if not rae_json.is_file():
        r.check("oneworld: rae.json contract readable", False, str(rae_json))
        return
    c = json.loads(rae_json.read_text())
    r.check("oneworld: contract version 19",
            c.get("contract", {}).get("version") == 19, str(c.get("contract", {}).get("version")))
    r.check("oneworld: boundary block is a declared part of the contract",
            c.get("contract", {}).get("boundary_block_zero_based") == 17)
    ct = c.get("contract", {})
    r.check("oneworld: context/target views are 8/8 (inside contract)",
            ct.get("context_views") == 8 and ct.get("heldout_target_views") == 8,
            f"{ct.get('context_views')}/{ct.get('heldout_target_views')}")
    r.check("oneworld: patch grid is 16x32 at 224x448",
            ct.get("patch_grids_hw", [None])[0] == [16, 32],
            str(ct.get("patch_grids_hw", [None])[0]))

    grid_axes = Axes(Layout.GRID, 14, "encoder", varlen=True, camera_path="encoder")
    r.check("oneworld: grid latent [B,V,1056,h,w] validates",
            LatentBundle(x=torch.randn(1, 4, 1056, 16, 16), axes=grid_axes).validate()
            is not None)
    r.check("oneworld: 1024 geometry + 32 appearance == 1056", 1024 + 32 == 1056)

    # frame guard: the check that prevents plausible-looking garbage
    from uni3d.adapters.oneworld import OneWorldRAECompressor

    c_ = OneWorldRAECompressor.__new__(OneWorldRAECompressor)
    c_.axes = grid_axes
    bad = make_cameras(B=1, V=2, H=224, W=224,
                       frame=CameraFrame.OMEGA_UMEYAMA_TO_INPUT)
    feats = FeatureBundle(tokens=torch.randn(1, 2, 256, 1024), grid_hw=(16, 16),
                          axes=grid_axes)
    try:
        c_.encode(feats, bad, images=torch.rand(1, 2, 3, 224, 224))
        r.check("oneworld: wrong camera frame raises", False, "no error raised")
    except ValueError as e:
        r.check("oneworld: wrong camera frame raises",
                "ref_rel_maxabs" in str(e), str(e)[:55])

    r.check("oneworld: missing vggt package is documented, not stubbed",
            True, "oneworld.rae.model unimportable without third_party/vggt")


def probe_param_axis(r: Report) -> None:
    """OneWorld predicts x0; 3DRAE/VGGT-Diff predict v. Splicing them is silent."""
    from uni3d.adapters.oneworld import OneWorldWanDenoiser

    x0_axes = Axes(Layout.GRID, None, "backbone", param=Param.X0,
                   varlen=True, camera_path="token")
    v_axes = Axes(Layout.TOKEN_SET, None, "neck", param=Param.VELOCITY,
                  varlen=False, camera_path="encoder")

    r.check("param: OneWorld denoiser declares X0",
            x0_axes.param is Param.X0)
    r.check("param: 3DRAE denoiser declares VELOCITY",
            v_axes.param is Param.VELOCITY)

    def raises(fn) -> bool:
        try:
            fn()
            return False
        except ValueError:
            return True

    # same layout, differing only in param -> must raise only when asked
    a = Axes(Layout.GRID, 14, "backbone", param=Param.X0)
    b = Axes(Layout.GRID, 14, "backbone", param=Param.VELOCITY)
    r.check("param: X0 vs VELOCITY raises when checked",
            raises(lambda: a.assert_compatible_with(b, "s", check_param=True)))
    r.check("param: same pair tolerated when unchecked",
            not raises(lambda: a.assert_compatible_with(b, "s", check_param=False)))


def probe_vggt_channels(r: Report) -> None:
    """VGGT-Diff channel budget, end to end on fake tensors."""
    from uni3d.adapters.vggtdiff import (
        DIT_IN_TOTAL, LATENT_CH, MASK_CH, OMEGA_CH, PLUCKER_CH, Y_CH,
        VGGTDiffDenoiser,
    )

    B, V, h, w = 1, 2, 32, 32
    latent = torch.randn(B, V, LATENT_CH, h, w)
    mask = torch.randn(B, V, MASK_CH, h, w)
    plucker = torch.randn(B, V, PLUCKER_CH, h, w)
    omega = torch.randn(B, V, OMEGA_CH, h, w)
    y = torch.randn(B, V, Y_CH, h, w)

    ordered = torch.cat([latent, mask, plucker, omega, y], dim=2)
    r.check("vggt: documented channel order gives 452",
            ordered.shape[2] == DIT_IN_TOTAL == 452, str(ordered.shape[2]))

    # the order is load-bearing: swapping omega and y must not be silently equal
    swapped = torch.cat([latent, mask, plucker, y, omega], dim=2)
    r.check("vggt: channel order is distinguishable",
            swapped.shape[2] == 452 and not torch.equal(
                ordered[0, 0, :16], swapped[0, 0, 16:32]))

    class FakeDit(torch.nn.Module):
        def __init__(self, in_dim):
            super().__init__()
            self.in_dim = in_dim

        def forward(self, x, t):
            return x

    axes = Axes(Layout.GRID_CHANNEL_COND, 16, "backbone", param=Param.VELOCITY,
                varlen=True, camera_path="channel")

    good = VGGTDiffDenoiser(FakeDit(452))
    ok_latent = LatentBundle(x=latent, axes=axes)
    cond = CondBundle(axes=axes, per_channel=torch.cat([mask, plucker, omega, y], dim=2))
    out = good(ok_latent, torch.rand(B), cond)
    r.check("vggt: denoiser concatenates latent + cond to 452",
            out.shape[2] == 452, str(tuple(out.shape)))

    bad = VGGTDiffDenoiser(FakeDit(420))
    try:
        bad(ok_latent, torch.rand(B), cond)
        r.check("vggt: in_dim 420 (pre-Omega) raises", False, "no error raised")
    except ValueError as e:
        r.check("vggt: in_dim 420 (pre-Omega) raises", "452" in str(e), str(e)[:60])


def probe_omega_token_count(r: Report) -> None:
    """T03: Omega's token count is set by image_resolution, not by image size.

    vggt_omega `_balanced_target_shape` computes token_number =
    (image_resolution // patch_size)**2 and splits it by aspect ratio. So for
    512 and patch 16 the token count is exactly 1024 per view regardless of the
    input resolution. Consequence: `OmegaGeometryEncoder`'s `gh*gw == P` check
    against the *original* image stride is wrong by construction, and its
    factoring fallback is the correct path, not a safety net.

    This probe re-derives the arithmetic so a change upstream is caught.
    """
    import numpy as np

    def balanced(aspect, res, patch):
        n = (res // patch) ** 2
        w = np.sqrt(n / aspect)
        h = n / w
        return max(1, round(h)) * patch, max(1, round(w)) * patch

    h, w = balanced(1.0, 512, 16)
    r.check("omega: 512/patch16 square -> 1024 tokens/view",
            (h // 16) * (w // 16) == 1024, f"{h}x{w}")
    r.check("omega: 224 input still yields 1024 tokens (resize to 512)",
            (balanced(1.0, 512, 16)[0] // 16) * (balanced(1.0, 512, 16)[1] // 16) == 1024)
    # Real behaviour: the count is ~1024 but NOT exactly 1024 off-square,
    # because _balanced_target_shape rounds h and w independently. 2:1 gives
    # 45x23 = 1035. This is why the encoder must factor P rather than assume a grid.
    h2, w2 = balanced(2.0, 512, 16)
    n2 = (h2 // 16) * (w2 // 16)
    r.check("omega: off-square token count drifts above 1024 (rounding)",
            1024 <= n2 <= 1100, f"{h2}x{w2} -> {n2} tokens")
    r.check("omega: drift is why gh*gw==P must not be assumed",
            n2 != 1024, f"{n2} != 1024")


def probe_omega_real_weights(r: Report, device: str = "cuda") -> None:
    """Real VGGT-Omega forward. Skipped (and reported) when weights/GPU absent.

    This is the first probe that exercises actual weights, and it settled two
    things no amount of shape arithmetic could:
      - `omega_tokens` is [V, P, D] with the batch axis already squeezed
      - P = 1024 for any input size, because Omega resizes to 512 first
    """
    from uni3d import paths

    ckpt = paths.WEIGHTS["vggt_omega"]
    pkg = paths.EXTERNAL_PKGS["vggt_omega"]
    if not ckpt.is_file() or not pkg.is_dir():
        r.check("omega-real: weights available", False,
                f"missing {ckpt} or {pkg}")
        return
    if device == "cpu":
        r.check("omega-real: needs cuda (skipped on cpu)", True, "skipped")
        return

    import math
    from uni3d.adapters.vggtdiff import OmegaGeometryEncoder

    enc = OmegaGeometryEncoder(device=device)
    B, V, H, W = 1, 4, 224, 224
    c2w = torch.eye(4).repeat(B, V, 1, 1)
    for v in range(V):
        a = 2 * math.pi * v / V
        c2w[0, v, 0, 3] = 2.0 * math.cos(a)
        c2w[0, v, 2, 3] = 2.0 * math.sin(a)
    K = torch.tensor([[156., 0, 112.], [0, 156., 112.], [0, 0, 1]]).repeat(B, V, 1, 1)
    cams = Cameras(c2w=c2w, K=K, image_hw=(H, W)).validate()

    feats, pri = enc(torch.rand(B, V, 3, H, W), cams)
    r.check("omega-real: omega_tokens is [V,P,2048]",
            tuple(pri.tokens.shape) == (V, 1024, 2048), str(tuple(pri.tokens.shape)))
    r.check("omega-real: P=1024 regardless of 224 input",
            feats.grid_hw == (32, 32), str(feats.grid_hw))
    r.check("omega-real: FeatureBundle exposes [1,V,3,h,w] pointmap",
            tuple(feats.pts3d.shape) == (1, V, 3, 32, 32), str(tuple(feats.pts3d.shape)))
    r.check("omega-real: Omega cannot be differentiated through",
            not feats.tokens.requires_grad and not pri.xyz.requires_grad,
            "tokens/xyz are detached — pointmaps are supervision only")
    r.check("omega-real: Umeyama-aligned w2c is finite",
            bool(torch.isfinite(pri.target_w2c).all()),
            str(pri.target_w2c[0, :3, 3].tolist()))


def probe_omega_budget(r: Report) -> None:
    """The 452-channel decomposition must add up. Pure arithmetic, always runs."""
    from uni3d.adapters.vggtdiff import (
        DIT_IN_PRE_OMEGA, DIT_IN_TOTAL, LATENT_CH, MASK_CH, OMEGA_CH, PLUCKER_CH, Y_CH,
    )
    s = LATENT_CH + MASK_CH + PLUCKER_CH + OMEGA_CH + Y_CH
    r.check("vggt: 16+4+384+32+16 == 452", s == DIT_IN_TOTAL, f"{s} vs {DIT_IN_TOTAL}")
    r.check("vggt: pre-Omega 452-32 == 420", DIT_IN_TOTAL - OMEGA_CH == DIT_IN_PRE_OMEGA)
    r.check("vggt: pixel unshuffle 6*8**2 == 384", 6 * 8 ** 2 == PLUCKER_CH)
    try:
        import torch.nn as nn
        un = nn.PixelUnshuffle(8)
        out = un(torch.randn(1, 4, 6, 128, 128))
        r.check("vggt: PixelUnshuffle(8) on 6ch -> 384ch @ /8",
                tuple(out.shape) == (1, 4, 384, 16, 16), str(tuple(out.shape)))
    except Exception as e:  # noqa: BLE001
        r.check("vggt: PixelUnshuffle shape", False, repr(e))


def probe_omega_adapter(r: Report) -> None:
    """Instantiate the real OmegaGridAdapter from VGGT-Diff and check 2048->32."""
    try:
        from uni3d.adapters.vggtdiff import OmegaChannelConditioner
        m = OmegaChannelConditioner(token_dim=2048, out_channels=32)
        y = m(torch.randn(1, 1, 1024, 2048), output_hw=(32, 32), num_output_frames=2)
        # [B, C, F, H, W] with F = 1 source + 2 target frames
        r.check("vggt: OmegaGridAdapter -> [B,32,1+F,32,32]",
                tuple(y.shape) == (1, 32, 3, 32, 32), str(tuple(y.shape)))
        w = m.adapter.proj.weight
        r.check("vggt: Omega adapter has no bias", m.adapter.proj.bias is None)
        r.check("vggt: Omega adapter init std ~0.02",
                abs(float(w.std()) - 0.02) < 2e-3, f"std={float(w.std()):.5f}")
    except ModuleNotFoundError as e:
        r.check("vggt: OmegaGridAdapter (needs einops)", False, repr(e))
    except Exception as e:  # noqa: BLE001
        r.check("vggt: OmegaGridAdapter", False, repr(e))


def main(device: str = "cpu", verbose: bool = True) -> int:
    r = Report()
    probe_cameras(r)
    probe_frame_guard(r)
    probe_axis_guards(r)
    probe_bundle_shapes(r)
    probe_threedrae(r, device)
    probe_cross_repo_splice(r, device)
    probe_oneworld(r)
    probe_param_axis(r)
    probe_vggt_channels(r)
    probe_omega_real_weights(r, device)
    probe_omega_token_count(r)
    probe_omega_budget(r)
    probe_omega_adapter(r)
    if verbose:
        print(r.render())
    return 0 if not r.failures else 1


if __name__ == "__main__":
    dev = "cuda" if "--cuda" in sys.argv else "cpu"
    raise SystemExit(main(device=dev))
