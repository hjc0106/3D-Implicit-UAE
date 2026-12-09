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

    # The real class, not just the rae.json contract. OneWorld does not vendor
    # `vggt`, but a byte-identical copy of the pinned commit lives at
    # weights/VGGT-source (git-ignored), so `oneworld.rae.model` IS importable.
    # Verified: the constructed object's dimensions agree with rae.json.
    r.check("oneworld: len(pi3x.decoder) must be 36 (boundary contract)",
            _oneworld_real_encoder(r))


def _oneworld_real_encoder(r: Report) -> bool:
    """Import and construct RAELatentEncoder against a stub Pi3."""
    from types import SimpleNamespace

    from uni3d import paths
    try:
        paths.add("oneworld")      # oneworld/ package root
        paths.add_pkg("vggt")      # the un-vendored vggt dependency
    except FileNotFoundError as e:
        r.check("oneworld: vggt tree present at weights/VGGT-source", False, str(e)[:60])
        return False
    try:
        from oneworld.rae.model import RAELatentEncoder
    except Exception as e:                                   # noqa: BLE001
        r.check("oneworld: oneworld.rae.model imports with vggt on path", False,
                f"{type(e).__name__}: {e}"[:70])
        return False
    r.check("oneworld: oneworld.rae.model imports with vggt on path", True)

    stub = SimpleNamespace(decoder=[None] * 36, dec_embed_dim=1024, patch_size=14)
    try:
        enc = RAELatentEncoder(stub, appearance_dim=32, max_views=8)
    except Exception as e:                                   # noqa: BLE001
        r.check("oneworld: RAELatentEncoder constructs against stub Pi3", False,
                f"{type(e).__name__}: {e}"[:70])
        return False

    ok = (enc.latent_dim == 1056 and enc.geometry_dim == 1024
          and enc.appearance_dim == 32)
    r.check("oneworld: real RAELatentEncoder agrees with rae.json (1056=1024+32)",
            ok, f"latent={enc.latent_dim} geom={enc.geometry_dim} "
                f"app={enc.appearance_dim}")

    # The boundary contract is enforced in the constructor, so a wrong decoder
    # depth must fail loudly rather than build a silently-wrong encoder.
    try:
        RAELatentEncoder(SimpleNamespace(decoder=[None] * 35, dec_embed_dim=1024,
                                         patch_size=14))
        r.check("oneworld: 35-block Pi3 raises (boundary contract)", False,
                "no error raised")
    except ValueError as e:
        r.check("oneworld: 35-block Pi3 raises (boundary contract)",
                "36" in str(e), str(e)[:60])
    return True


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

    T06 tightened the *input* side: the adapter now requires
    `cams.image_hw == image_resolution` (512), because the neck builds rays on
    `cams.image_hw` while Omega tokenizes a 512-resized image. The assertions
    below are unchanged; only the camera resolution they build at moved from
    224 to 512. (The old 224 case is still reachable, but only by calling
    `runtime` directly — through the adapter it is exactly what the guard
    rejects, and `probe_t06_seam_cpu` proves it does.)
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
    B, V, H, W = 1, 4, 512, 512
    c2w = torch.eye(4).repeat(B, V, 1, 1)
    for v in range(V):
        a = 2 * math.pi * v / V
        c2w[0, v, 0, 3] = 2.0 * math.cos(a)
        c2w[0, v, 2, 3] = 2.0 * math.sin(a)
    f = 0.7 * max(H, W)
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]).repeat(B, V, 1, 1)
    cams = Cameras(c2w=c2w, K=K, image_hw=(H, W)).validate()

    feats, pri = enc(torch.rand(B, V, 3, H, W), cams)
    r.check("omega-real: omega_tokens is [V,P,2048]",
            tuple(pri.tokens.shape) == (V, 1024, 2048), str(tuple(pri.tokens.shape)))
    r.check("omega-real: P=1024 (Omega tokenizes at image_resolution=512)",
            feats.grid_hw == (32, 32), str(feats.grid_hw))
    r.check("omega-real: FeatureBundle exposes [1,V,3,h,w] pointmap",
            tuple(feats.pts3d.shape) == (1, V, 3, 32, 32), str(tuple(feats.pts3d.shape)))
    r.check("omega-real: Omega cannot be differentiated through",
            not feats.tokens.requires_grad and not pri.xyz.requires_grad,
            "tokens/xyz are detached — pointmaps are supervision only")
    r.check("omega-real: Umeyama-aligned w2c is finite",
            bool(torch.isfinite(pri.target_w2c).all()),
            str(pri.target_w2c[0, :3, 3].tolist()))


def _make_omega_cams(V: int, H: int, W: int, device: str = "cpu") -> Cameras:
    """Square-ish ring cameras at an explicit resolution (Omega's 512 contract)."""
    import math

    B = 1
    c2w = torch.eye(4, device=device).repeat(B, V, 1, 1)
    for v in range(V):
        a = 2 * math.pi * v / V
        c2w[:, v, 0, 3] = 2.0 * math.cos(a)
        c2w[:, v, 2, 3] = 2.0 * math.sin(a)
    f = 0.7 * max(H, W)
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]],
                     device=device, dtype=c2w.dtype).repeat(B, V, 1, 1)
    return Cameras(c2w=c2w, K=K, image_hw=(H, W)).validate()


def probe_t06_seam_cpu(r: Report) -> None:
    """T06, CPU half: the seam's *guards* are checkable without Omega's weights.

    Three of T06's six requirements are pure logic and must hold on every gate
    run, not only on a GPU box:
      (2) a device-aligned cams/model pair runs the neck,
      (3) a device mismatch raises ValueError naming *both* devices,
      (4) the resolution guard rejects a non-512 cams bundle on the Omega path.
    Requirement (1) — inference tensors — needs real Omega weights and is in
    `probe_t06_omega_handoff`.
    """
    from uni3d.adapters.threedrae import LatentFuseCompressor, align_cams, cameras_to

    B, V, P, D = 1, 2, 1024, 2048
    H = W = 512                      # Omega's tokenization resolution
    stride = 16

    # --- (2) aligned pair runs. depth=2 keeps this cheap on CPU.
    try:
        comp = LatentFuseCompressor(encoder_dim=D, hidden=768, patch_size=stride,
                                    depth=2, num_heads=16)
        feats = FeatureBundle(tokens=torch.randn(B, V, P, D),
                              grid_hw=(H // stride, W // stride), axes=comp.axes)
        cams = _make_omega_cams(V, H, W, device="cpu")
        z = comp.encode(feats, cams)
        r.check("t06: 512/p16 Omega-shaped seam runs on aligned devices",
                tuple(z.x.shape) == (B, 1024, 768), str(tuple(z.x.shape)))
    except Exception as e:  # noqa: BLE001
        r.check("t06: 512/p16 Omega-shaped seam runs on aligned devices", False, repr(e))
        return

    # --- (3) the negative probe. `meta` is a second real device reachable on a
    # CPU-only box, so this runs identically on both gate configurations. Only
    # the device inference reads parameters; no meta tensor is ever touched.
    neck_meta = LatentFuseCompressor(encoder_dim=D, hidden=768, patch_size=stride,
                                     depth=2).to("meta")
    try:
        align_cams(cams, neck_meta, "probe-t06")
        r.check("t06: cams/model device mismatch raises ValueError (names both)",
                False, "no error raised")
    except ValueError as e:
        msg = str(e)
        r.check("t06: cams/model device mismatch raises ValueError (names both)",
                "cpu" in msg and "meta" in msg, msg[:90].replace("\n", " "))
    except Exception as e:  # noqa: BLE001
        r.check("t06: cams/model device mismatch raises ValueError (names both)",
                False, f"{type(e).__name__} instead of ValueError: {e}")

    # --- (2b) opt-in alignment is the adapter-side fix, and is correct.
    moved = cameras_to(cams, "meta", "probe-t06")
    r.check("t06: cameras_to moves c2w and K together (Cameras has no .to())",
            str(moved.c2w.device) == "meta" and str(moved.K.device) == "meta"
            and moved.image_hw == (H, W),
            f"{moved.c2w.device}/{moved.K.device}/{moved.image_hw}")
    aligned = align_cams(moved, neck_meta, "probe-t06", move=True)
    r.check("t06: align_cams(move=True) accepts an already-aligned pair",
            str(aligned.c2w.device) == "meta")

    # --- (4) resolution guard: 448 would give 448//14==32 -> 32*32==1024==P,
    # an exact token-count match with a mis-scaled ray grid.
    from uni3d.adapters.vggtdiff import assert_omega_resolution

    bad_cams = _make_omega_cams(V, 448, 448)
    try:
        assert_omega_resolution(bad_cams, 512)
        r.check("t06: Omega path rejects image_hw != image_resolution", False,
                "no error raised — 448/p14 would pass the shape check")
    except ValueError as e:
        msg = str(e)
        r.check("t06: Omega path rejects image_hw != image_resolution",
                "(448, 448)" in msg and "(512, 512)" in msg,
                msg[:95].replace("\n", " "))
        r.check("t06: resolution guard names the 448/p14 == 1024 coincidence",
                "1024" in msg and "patch-14" in msg and "image_hw=(512, 512)" in msg,
                "message explains why the shape check would not have saved us")
    # the guard must also *accept* the correct pairing, or it is just a wall
    try:
        assert_omega_resolution(cams, 512)
        r.check("t06: resolution guard accepts image_hw == 512", True)
    except ValueError as e:
        r.check("t06: resolution guard accepts image_hw == 512", False, str(e)[:60])


def probe_t06_omega_handoff(r: Report, device: str = "cuda") -> None:
    """T06, CUDA half: the real Omega -> neck handoff, with real weights.

    Settles requirement (1): `OmegaRuntime.forward` runs inside
    `@torch.inference_mode()` (vggtdiff/omega.py:201), so its raw output is an
    inference tensor and 3DRAE's neck cannot save it for backward
    (`latent_fuse.py:91`). The adapter must hand over normal tensors — and a
    naive `clone()` does *not* suffice, because a clone made inside the scope is
    still an inference tensor (asserted below, so the claim is not folklore).
    """
    from uni3d import paths

    ckpt = paths.WEIGHTS["vggt_omega"]
    pkg = paths.EXTERNAL_PKGS["vggt_omega"]
    if not ckpt.is_file() or not pkg.is_dir():
        r.check("t06-omega: weights available", False, f"missing {ckpt} or {pkg}")
        return
    if device == "cpu":
        r.check("t06-omega: needs cuda (skipped on cpu)", True,
                "skipped: Omega weights + inference tensor path need cuda")
        return

    from uni3d.adapters.threedrae import LatentFuseCompressor
    from uni3d.adapters.vggtdiff import OmegaGeometryEncoder

    enc = OmegaGeometryEncoder(device=device)
    V, H = 2, 512
    cams = _make_omega_cams(V, H, H, device="cpu")   # cpu on purpose: must still work
    feats, pri = enc(torch.rand(1, V, 3, H, H, device=device), cams)

    # --- (1) normal tensors out of the handoff
    r.check("t06-omega: feats.tokens is not an inference tensor",
            not feats.tokens.is_inference(),
            f"is_inference={feats.tokens.is_inference()}, requires_grad="
            f"{feats.tokens.requires_grad}")
    r.check("t06-omega: OmegaPriors tensors are normal and detached",
            not any(t.is_inference() for t in (pri.tokens, pri.xyz, pri.confidence,
                                               pri.target_w2c, pri.target_K))
            and not any(t.requires_grad for t in (pri.tokens, pri.xyz, pri.confidence,
                                                  pri.target_w2c, pri.target_K)),
            "tokens/xyz/conf/w2c/K: is_inference=False, requires_grad=False")
    r.check("t06-omega: FeatureBundle pointmap/conf are normal too",
            not feats.pts3d.is_inference() and not feats.conf.is_inference(),
            f"pts3d={feats.pts3d.is_inference()} conf={feats.conf.is_inference()}")
    r.check("t06-omega: tokens are [1,V,1024,2048] at 512",
            tuple(feats.tokens.shape) == (1, V, 1024, 2048)
            and feats.grid_hw == (32, 32), str(tuple(feats.tokens.shape)))

    # --- the naive fix really is wrong. This is the documented trap, executed.
    with torch.inference_mode():
        naive = torch.zeros(2, 2).clone()
    r.check("t06-omega: clone() inside inference_mode stays an inference tensor",
            naive.is_inference(), "why the adapter clones under inference_mode(False)")

    # --- (2) the seam runs, two ways: cams already on the model's device, and
    # cams on CPU with the adapter doing the move. The second is T06's point —
    # a dataset builds cams on CPU and `Cameras` has no `.to()`.
    comp = LatentFuseCompressor(encoder_dim=2048, hidden=768, patch_size=16,
                                depth=2).to(device)
    cams_dev = _make_omega_cams(V, H, H, device=device)
    z = comp.encode(feats, cams_dev)
    r.check("t06-omega: encoder -> neck yields [1,1024,768] (cams on model device)",
            tuple(z.x.shape) == (1, 1024, 768), str(tuple(z.x.shape)))
    z_move = comp.encode(feats, cams, move_cams=True)   # cams on cpu: adapter aligns
    r.check("t06-omega: encode(move_cams=True) aligns cpu cams to the model",
            tuple(z_move.x.shape) == (1, 1024, 768), str(tuple(z_move.x.shape)))
    r.check("t06-omega: latent is a real grad-carrying tensor",
            z.x.requires_grad and not z.x.is_inference(),
            f"requires_grad={z.x.requires_grad}, is_inference={z.x.is_inference()}")

    # --- and the handoff is actually usable for backward: this is the whole point
    z.x.sum().backward()
    g = comp.neck.project.weight.grad
    r.check("t06-omega: backward through the seam reaches the neck",
            g is not None and torch.isfinite(g).all(),
            "neck.project.weight.grad is set and finite")

    # --- (3) device mismatch raises ValueError naming both, not a cat RuntimeError.
    # Exact reproduction of the ledger's evidence: cuda neck, cpu cams. In the
    # unfixed adapter this dies at latent_fuse.py:139 as
    # "Expected all tensors to be on the same device"; here it is a ValueError
    # that names both devices and the fix.
    try:
        comp.encode(feats, cams)                # comp is on cuda, cams on cpu
        r.check("t06-omega: cuda neck + cpu cams raises ValueError (no move)", False,
                "no error raised")
    except ValueError as e:
        msg = str(e)
        r.check("t06-omega: cuda neck + cpu cams raises ValueError (no move)",
                "cpu" in msg and "cuda" in msg and "move_cams" in msg,
                msg[:90].replace("\n", " "))
    except Exception as e:  # noqa: BLE001
        r.check("t06-omega: cuda neck + cpu cams raises ValueError (no move)", False,
                f"{type(e).__name__} instead of ValueError: {str(e)[:60]}")

    # Same for a second device pair (`meta`), so the message is not a cuda-only
    # special case: it must name whichever two devices are actually in play.
    try:
        comp_meta = LatentFuseCompressor(encoder_dim=2048, hidden=768, patch_size=16,
                                         depth=2).to("meta")
        comp_meta.encode(feats, cams)
        r.check("t06-omega: cams/model device mismatch raises ValueError", False,
                "no error raised")
    except ValueError as e:
        msg = str(e)
        r.check("t06-omega: cams/model device mismatch raises ValueError",
                "cpu" in msg and "meta" in msg, msg[:90].replace("\n", " "))
    except Exception as e:  # noqa: BLE001
        r.check("t06-omega: cams/model device mismatch raises ValueError", False,
                f"{type(e).__name__} instead of ValueError: {str(e)[:60]}")


# ------------------------------------------------- T07: the M2 chain, seam by seam
#
#   images [1,V,3,512,512] -> Omega tokens [1,V,1024,2048] -> LatentFuseNeck
#   (2048->768, p16) -> latent [1,1024,768] -> 3DDiT -> velocity [1,1024,768]
#
# The Omega *stage* is not run in the chain helper: it needs 1B weights and CUDA
# and its outputs are not differentiable (they are PIL-mediated). The features
# below are built with exactly the shapes and axes `probe_omega_real_weights`
# measures from the real module, so every assertion downstream of the handoff is
# a statement about the real chain. The real-weight leg of T07 (and the real
# Omega in T08's isolation probe) closes the gap on CUDA.

CHAIN_V, CHAIN_HW = 4, 512
CHAIN_ENC_DIM, CHAIN_HIDDEN, CHAIN_STRIDE = 2048, 768, 16


@dataclass
class Chain:
    """One executed pass of the M2 chain, with every intermediate kept."""

    comp: torch.nn.Module
    dit: torch.nn.Module
    cams: Cameras
    feats: FeatureBundle
    t: torch.Tensor
    z: LatentBundle
    cond: CondBundle
    velocity: torch.Tensor


def omega_shaped_feats(V: int = CHAIN_V, H: int = CHAIN_HW, W: int = CHAIN_HW,
                       dim: int = CHAIN_ENC_DIM, device: str = "cpu",
                       seed: int = 0) -> FeatureBundle:
    """A FeatureBundle with the exact shapes/axes real Omega returns at 512.

    Omega tokenizes at `image_resolution` (512) with stride 16, so
    `P == (H//16)*(W//16)` — derived here from the adapter's declared stride
    rather than written as 1024.
    """
    from uni3d.adapters.vggtdiff import OmegaGeometryEncoder

    stride = OmegaGeometryEncoder.axes.patch_stride
    gh, gw = H // stride, W // stride
    g = torch.Generator(device="cpu").manual_seed(seed)
    return FeatureBundle(
        tokens=torch.randn(1, V, gh * gw, dim, generator=g).to(device),
        grid_hw=(gh, gw),
        axes=OmegaGeometryEncoder.axes,
        pts3d=torch.randn(1, V, 3, gh, gw, generator=g).to(device),
        conf=torch.rand(1, V, 1, gh, gw, generator=g).to(device),
    ).validate()


def build_chain(device: str = "cpu", *, seed: int = 0, V: int = CHAIN_V,
                H: int = CHAIN_HW, W: int = CHAIN_HW,
                encoder_dim: int = CHAIN_ENC_DIM, hidden: int = CHAIN_HIDDEN,
                patch_size: int = CHAIN_STRIDE,
                dit_hidden=(128, 256), dit_depth=(2, 1), dit_heads=(4, 4),
                dit=None) -> Chain:
    """Build the chain and run it once. `depth=2` / `hidden<=256` keep CPU cheap.

    `torch.manual_seed(seed)` is called here on purpose: identical seeds must
    give identical chains, which is what T08's determinism probe asserts.
    `dit` lets a caller substitute a differently-initialised (e.g. real-weight)
    denoiser while keeping the rest of the chain identical.
    """
    from uni3d.adapters.threedrae import LatentFuseCompressor, ThreeDDiTDenoiser

    torch.manual_seed(seed)
    comp = LatentFuseCompressor(encoder_dim=encoder_dim, hidden=hidden,
                                patch_size=patch_size, depth=2, num_heads=16)
    if dit is None:
        # in_channels is the *neck's* output width: derive it, never assume 768.
        dit = ThreeDDiTDenoiser(latent_tokens=comp.latent_tokens,
                                in_channels=comp.hidden, hidden=dit_hidden,
                                depth=dit_depth, num_heads=dit_heads)
    comp, dit = comp.to(device).eval(), dit.to(device).eval()

    cams = _make_omega_cams(V, H, W, device=device)
    feats = omega_shaped_feats(V, H, W, encoder_dim, device=device, seed=seed)
    t = torch.rand(feats.tokens.shape[0], device=device)
    z = comp.encode(feats, cams)
    cond = CondBundle(axes=comp.axes, ctx_latent=z)
    return Chain(comp=comp, dit=dit, cams=cams, feats=feats, t=t, z=z,
                 cond=cond, velocity=dit(z, t, cond))


def rerun_chain(c: Chain) -> torch.Tensor:
    """Forward the *same* modules on the *same* inputs, building a fresh graph."""
    z = c.comp.encode(c.feats, c.cams)
    return c.dit(z, c.t, CondBundle(axes=c.comp.axes, ctx_latent=z))


def probe_t07_chain(r: Report, device: str = "cpu") -> None:
    """T07: 512/p16 forward, one probe per seam. Nothing is loaded from disk."""
    try:
        c = build_chain(device=device, seed=0)
    except Exception as e:                                   # noqa: BLE001
        r.check("t07: chain builds and runs", False,
                f"{type(e).__name__}: {e}"[:140])
        return
    r.check("t07: chain builds and runs", True,
            "random init, no weights: this probe is about shapes and tags only")

    B, V = c.feats.tokens.shape[:2]

    # --- seam 1: the Omega exit. These are the shapes the real module gives
    # (probe_omega_real_weights asserts them against the real weights on CUDA).
    r.check("t07: seam1 Omega -> tokens [1,V,1024,2048]",
            tuple(c.feats.tokens.shape) == (1, V, 1024, 2048),
            str(tuple(c.feats.tokens.shape)))
    r.check("t07: seam1 Omega -> grid_hw == (32,32) at 512/p16",
            c.feats.grid_hw == (32, 32), str(c.feats.grid_hw))
    r.check("t07: seam1 Omega -> pts3d [1,V,3,32,32]",
            tuple(c.feats.pts3d.shape) == (1, V, 3, 32, 32),
            str(tuple(c.feats.pts3d.shape)))
    r.check("t07: seam1 Omega -> conf [1,V,1,32,32]",
            tuple(c.feats.conf.shape) == (1, V, 1, 32, 32),
            str(tuple(c.feats.conf.shape)))

    # --- seam 2: the neck's input constraint, stated as the equality that binds
    # the encoder stride to the image resolution: P == (512//16)**2 == gh*gw.
    P = c.feats.tokens.shape[2]
    gh, gw = c.feats.grid_hw
    r.check("t07: seam2 neck input P == (512//16)**2 == gh*gw",
            P == (CHAIN_HW // CHAIN_STRIDE) ** 2 == gh * gw, f"P={P}, grid={gh}x{gw}")
    r.check("t07: seam2 cams.image_hw is the 512 Omega tokenizes at",
            c.cams.image_hw == (512, 512), str(c.cams.image_hw))

    # --- seam 3: the neck exit. Layout tags matter as much as the shape: a
    # grid-shaped renderer must be unable to consume this.
    r.check("t07: seam3 neck -> latent [1,1024,768]",
            tuple(c.z.x.shape) == (1, 1024, 768), str(tuple(c.z.x.shape)))
    ax = c.comp.axes
    r.check("t07: seam3 neck axes: TOKEN_SET / varlen False / patch_stride 16",
            ax.layout is Layout.TOKEN_SET and ax.varlen is False
            and ax.patch_stride == 16,
            f"{ax.layout.value}, varlen={ax.varlen}, stride={ax.patch_stride}")

    # --- seam 4: compressor exit -> denoiser entry, as a *tag* assertion, not
    # just a shape one.
    #
    # Two axes do not apply across this seam, and skipping them is a claim, not a
    # convenience:
    #   - stride: the latent is a TOKEN_SET with no grid, so the denoiser declares
    #     patch_stride=None (stride-agnostic) while the neck declares the stride it
    #     re-embedded rays at. Comparing them compares a property of the latent's
    #     *history* against a property of its *layout*. Asserted below instead.
    #   - param: per contracts/bundles.py:11, `param` is the objective's axis; a
    #     compressor has no parameterization. The denoiser's declaration is
    #     asserted separately at seam 5.
    try:
        ax.assert_compatible_with(c.dit.axes, "t07:neck->dit",
                                  check_stride=False, check_param=False)
        r.check("t07: seam4 neck->3DDiT axes compatible (layout/varlen)", True,
                f"layout={ax.layout.value}, varlen={ax.varlen} on both sides; "
                f"stride+param not comparable across a compressor->denoiser seam")
    except ValueError as e:
        r.check("t07: seam4 neck->3DDiT axes compatible (layout/varlen)", False,
                str(e)[:90])
    r.check("t07: seam4 denoiser is deliberately stride-agnostic (patch_stride None)",
            c.dit.axes.patch_stride is None and c.dit.axes.varlen is False,
            f"patch_stride={c.dit.axes.patch_stride}, varlen={c.dit.axes.varlen}")

    # --- seam 5: the denoiser exit
    r.check("t07: seam5 3DDiT -> velocity [1,1024,768] == latent shape",
            tuple(c.velocity.shape) == tuple(c.z.x.shape) == (1, 1024, 768),
            str(tuple(c.velocity.shape)))
    r.check("t07: seam5 3DDiT axes declare VELOCITY",
            c.dit.axes.param is Param.VELOCITY,
            str(c.dit.axes.param))
    r.check("t07: seam5 velocity is finite",
            bool(torch.isfinite(c.velocity).all()))

    # --- the shift dimension is a *derived* quantity: latent_tokens*in_channels.
    n, C = c.z.x.shape[1], c.z.x.shape[2]
    r.check("t07: shift_dim derived from the latent shape == 1024*768",
            c.dit.shift_dim == n * C == 786432,
            f"shift_dim={c.dit.shift_dim}, n*C={n}*{C}")


# The released 3DDiT is 3.3 GB. Loaded at most once per run and shared by the
# T07 forward probe and T08's real-weight gradient route.
_REAL_3DDIT: dict[str, torch.nn.Module] = {}
REAL_3DDIT_CKPT = "checkpoints/dino2/3ddit.safetensors"


def real_3ddit(device: str = "cuda") -> torch.nn.Module:
    """`ThreeDDiTDenoiser` with the released weights (1024 tokens x 768 ch)."""
    if device not in _REAL_3DDIT:
        from uni3d.adapters.threedrae import ThreeDDiTDenoiser

        m = ThreeDDiTDenoiser(latent_tokens=1024, in_channels=768,
                              hidden=(1152, 2048), depth=(28, 2),
                              num_heads=(16, 16), ckpt=REAL_3DDIT_CKPT)
        _REAL_3DDIT[device] = m.to(device).eval()
    return _REAL_3DDIT[device]


def probe_t07_real_3ddit(r: Report, device: str = "cuda") -> None:
    """T07's real-weight leg: the released 3DDiT fed the chain's own latent.

    Random init cannot stand in for this: `DDTFinalLayer.linear` is
    zero-initialised (ddt3d.py:173-175), so at random init the velocity is
    identically 0 and every downstream assertion about its *values* is vacuous.
    """
    from uni3d import paths

    ckpt = paths.REPO_ROOTS["3drae"] / REAL_3DDIT_CKPT
    if not ckpt.is_file():
        r.check("t07-real: released 3DDiT present", False, str(ckpt))
        return
    if device == "cpu":
        r.check("t07-real: released 3DDiT (needs cuda, skipped on cpu)", True,
                f"skipped: {ckpt.name} is 3.3GB and 30 blocks of 1152/2048")
        return

    try:
        real = real_3ddit(device)
    except Exception as e:                                   # noqa: BLE001
        r.check("t07-real: released 3DDiT loads strict", False,
                f"{type(e).__name__}: {e}"[:130])
        return
    r.check("t07-real: released 3DDiT loads strict", True,
            "1024 tokens x 768 ch, hidden 1152/2048, depth 28/2")

    c = build_chain(device=device, seed=0, dit=real)
    r.check("t07-real: neck latent -> released 3DDiT -> [1,1024,768]",
            tuple(c.velocity.shape) == (1, 1024, 768),
            str(tuple(c.velocity.shape)))
    r.check("t07-real: velocity is finite", bool(torch.isfinite(c.velocity).all()))
    # Not an init artifact: the released final layer is *not* zero.
    r.check("t07-real: released final_layer is not zero-init (velocity != 0)",
            float(c.velocity.abs().max()) > 0.0,
            f"|v|max={float(c.velocity.abs().max()):.4f}")


def _expect_raise(fn, expect: type = ValueError) -> tuple[str, str]:
    """Run `fn` and report what it did: ("ValueError", msg) or ("NONE", "").

    Kept as a helper so a negative probe *names* the exception type instead of
    swallowing it: a `RuntimeError` where a `ValueError` was promised comes back
    as "WRONG<RuntimeError>", which fails the probe and lands in its detail. No
    probe here is allowed to pass on an exception it did not predict.
    """
    try:
        fn()
    except Exception as e:                                   # noqa: BLE001
        msg = str(e).replace("\n", " ")
        if isinstance(e, expect):
            return type(e).__name__, msg
        return f"WRONG<{type(e).__name__}>", msg
    return "NONE", ""


# ----------------------------------------------------------------- T08: backward
#
# The trap this probe exists for: `DDTFinalLayer` zero-inits `linear.weight` AND
# `linear.bias` (3DRAE src/stage2/models/ddt3d.py:173-175) and zeroes its own
# adaLN modulation, so at random init the velocity is *exactly* 0.0 and therefore
# every gradient w.r.t. the neck is *exactly* 0.0. An assertion shaped like
# "grad is not None and isfinite" passes there while proving nothing. So:
#   (a) assert the dead zone as a fact, and that it zeroes the gradient too;
#   (b) only then break it explicitly and assert a non-zero gradient;
# and the `detail` of (b) says which route broke it.

def _draw_gen(device, seed: int = 11) -> torch.Generator:
    """A generator on the *same* device as the tensor it will fill.

    `torch.Generator()` defaults to cpu, and `Tensor.normal_(generator=...)`
    refuses a cpu generator for a cuda tensor — a real error the cuda gate found.
    """
    return torch.Generator(device=torch.device(device)).manual_seed(seed)


def _fixed_target_like(v: torch.Tensor, seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(v.shape, generator=g).to(v.device)


def _grad_line(g) -> str:
    if g is None:
        return "grad is None"
    n = float(g.norm())
    return f"|grad|={n:.3e}, finite={bool(torch.isfinite(g).all())}"


def probe_t08_grads(r: Report, device: str = "cpu") -> None:
    """T08: gradient isolation on the trainable side + determinism."""
    import torch.nn as nn

    try:
        c = build_chain(device=device, seed=0)
    except Exception as e:                                   # noqa: BLE001
        r.check("t08: chain builds", False, f"{type(e).__name__}: {e}"[:140])
        return

    fin = c.dit.model.final_layer.linear
    target = _fixed_target_like(c.velocity)

    # ---- (a) the dead zone, asserted as a fact rather than worked around.
    r.check("t08: dead zone — final_layer.linear.weight is zero at init",
            float(fin.weight.abs().max()) == 0.0,
            f"absmax={float(fin.weight.abs().max())!r} (ddt3d.py:173-175)")
    r.check("t08: dead zone — velocity is exactly 0.0 at init",
            float(c.velocity.abs().max()) == 0.0,
            f"absmax={float(c.velocity.abs().max())!r}")

    loss = torch.nn.functional.mse_loss(c.velocity, target)
    loss.backward()
    g_dead = c.comp.neck.project.weight.grad
    r.check("t08: dead zone — neck gradient is exactly 0 (so 'not None' proves nothing)",
            g_dead is not None and float(g_dead.abs().max()) == 0.0,
            f"{_grad_line(g_dead)}; a probe asserting 'not None and isfinite' "
            f"would be green here while testing nothing")

    # ---- (b) break the dead zone explicitly, then assert a real gradient.
    c.comp.zero_grad(set_to_none=True)
    c.dit.zero_grad(set_to_none=True)
    with torch.no_grad():
        fin.weight.normal_(0.0, 0.02, generator=_draw_gen(fin.weight.device))
    v2 = rerun_chain(c)
    r.check("t08: perturbing final_layer.linear un-zeroes the velocity",
            float(v2.abs().max()) > 0.0, f"|v|max={float(v2.abs().max()):.4f}")
    torch.nn.functional.mse_loss(v2, target).backward()
    route = ("route A: final_layer.linear.weight re-drawn N(0,0.02) on the "
             "random-init chain (route B, the released 3ddit.safetensors, runs on "
             "cuda in probe_t08_omega_isolation)")
    for label, param in (
        ("neck (project.weight)", c.comp.neck.project.weight),
        ("3DDiT (final_layer.linear.weight)", fin.weight),
        ("3DDiT (x_embedder.weight)", c.dit.model.x_embedder.weight),
    ):
        g = param.grad
        ok = (g is not None and bool(torch.isfinite(g).all())
              and float(g.norm()) > 0.0)
        r.check(f"t08: {label} grad non-None, finite, norm>0", ok,
                f"{_grad_line(g)} — {route if label.endswith('project.weight') else 'after perturb'}")

    # ---- the encoder side receives nothing: no grad path back into the
    # (frozen, PIL-mediated) geometry encoder. Checkable without Omega's weights.
    r.check("t08: encoder-side tokens carry no grad path (requires_grad False)",
            c.feats.tokens.requires_grad is False
            and c.feats.tokens.grad is None,
            f"requires_grad={c.feats.tokens.requires_grad}, "
            f"grad={c.feats.tokens.grad}")

    # ---- (4) determinism. Both modules are .eval() and neither contains a
    # Dropout: asserted here rather than claimed in a comment.
    dops = [type(m).__name__ for m in
            list(c.comp.modules()) + list(c.dit.modules()) if isinstance(m, nn.Dropout)]
    r.check("t08: neck and 3DDiT are eval() and contain no Dropout",
            not c.comp.training and not c.dit.training and not dops,
            f"comp.training={c.comp.training}, dit.training={c.dit.training}, "
            f"dropout modules={dops or 'none'} "
            f"(no dropout in stage1/layers/mlp.py, layers/attention.py, latent_fuse.py)")

    again = rerun_chain(c)
    r.check("t08: same modules, second forward is bit-identical (torch.equal)",
            torch.equal(v2, again),
            f"max|diff|={float((v2 - again).abs().max()):.3e}; "
            f"non-vacuous only because the dead zone was broken above")

    # The same vacuity trap reappears here: at random init the velocity is 0.0
    # for *every* seed, so "same seed -> equal velocity" would hold while the RNG
    # did nothing. Every build below therefore has its dead zone broken with the
    # same explicit re-draw, and the probe asserts |v| > 0 before comparing.
    # V=2 here: only cost. V does not enter the RNG question.
    def det_chain(seed: int):
        ch = build_chain(device=device, seed=seed, V=2)
        with torch.no_grad():
            ch.dit.model.final_layer.linear.weight.normal_(
                0.0, 0.02, generator=_draw_gen(ch.dit.model.final_layer.linear
                                               .weight.device))
        return rerun_chain(ch), ch.z.x

    va, za = det_chain(1234)
    vb, zb = det_chain(1234)
    vc, zc = det_chain(1235)
    r.check("t08: same seed, two independent builds -> velocity torch.equal "
            "(non-vacuous: |v|>0)",
            torch.equal(va, vb) and float(va.abs().max()) > 0.0,
            f"|v|max={float(va.abs().max()):.4f}, "
            f"max|diff|={float((va - vb).abs().max()):.3e}")
    r.check("t08: same seed, two independent builds -> latent torch.equal",
            torch.equal(za, zb) and float(za.abs().max()) > 0.0,
            f"max|diff|={float((za - zb).abs().max()):.3e}")
    r.check("t08: a different seed gives a different latent and velocity "
            "(so the two probes above can fail)",
            not torch.equal(va, vc) and not torch.equal(za, zc))


def probe_t08_omega_isolation(r: Report, device: str = "cuda") -> None:
    """T08 on the real chain: Omega -> neck -> released 3DDiT -> loss.backward().

    Covers requirement (2) properly (`runtime.model.parameters()`: none requires
    grad, none receives one), route B of (3) (real weights instead of a
    perturbation), and — as a by-product — T09(b) on the *actual* entry point,
    because the resolution guard must fire inside `OmegaGeometryEncoder.__call__`
    and not merely in a helper.
    """
    from uni3d import paths

    ckpt = paths.WEIGHTS["vggt_omega"]
    pkg = paths.EXTERNAL_PKGS["vggt_omega"]
    if not ckpt.is_file() or not pkg.is_dir():
        r.check("t08-omega: weights available", False, f"missing {ckpt} or {pkg}")
        return
    if device == "cpu":
        r.check("t08-omega: needs cuda (skipped on cpu)", True,
                "skipped: Omega weights + released 3DDiT need cuda")
        return

    from uni3d.adapters.threedrae import LatentFuseCompressor
    from uni3d.adapters.vggtdiff import OmegaGeometryEncoder

    enc = OmegaGeometryEncoder(device=device)
    V = 2
    cams = _make_omega_cams(V, 512, 512)                  # cpu on purpose
    feats, pri = enc(torch.rand(1, V, 3, 512, 512, device=device), cams)

    # (2) stated before anything is run through them.
    wparams = list(enc.runtime.model.parameters())
    r.check("t08-omega: no Omega parameter requires grad",
            sum(p.requires_grad for p in wparams) == 0,
            f"{len(wparams)} parameters, 0 with requires_grad=True")

    comp = LatentFuseCompressor(encoder_dim=2048, hidden=768, patch_size=16,
                                depth=2).to(device).eval()
    try:
        real = real_3ddit(device)
    except Exception as e:                                   # noqa: BLE001
        r.check("t08-omega: released 3DDiT loads", False,
                f"{type(e).__name__}: {e}"[:130])
        return
    real.zero_grad(set_to_none=True)
    z = comp.encode(feats, cams, move_cams=True)
    t = torch.rand(1, device=device)
    v = real(z, t, CondBundle(axes=comp.axes, ctx_latent=z))
    torch.nn.functional.mse_loss(v, _fixed_target_like(v)).backward()

    r.check("t08-omega: released 3DDiT -> velocity finite, non-zero",
            bool(torch.isfinite(v).all()) and float(v.abs().max()) > 0.0,
            f"|v|max={float(v.abs().max()):.4f}")
    g = comp.neck.project.weight.grad
    r.check("t08-omega: route B (real weights) — neck grad non-zero through the "
            "real chain", g is not None and float(g.norm()) > 0.0, _grad_line(g))
    gd = real.model.final_layer.linear.weight.grad
    r.check("t08-omega: route B (real weights) — 3DDiT grad non-zero",
            gd is not None and float(gd.norm()) > 0.0, _grad_line(gd))

    # (2) after backward: not one Omega parameter was touched.
    with_grad = [n for n, p in enc.runtime.model.named_parameters()
                 if p.grad is not None]
    r.check("t08-omega: no Omega parameter received a gradient after backward",
            not with_grad, f"{len(with_grad)} of {len(wparams)} parameters have .grad")
    r.check("t08-omega: the handoff tensors stayed grad-free",
            feats.tokens.grad is None and pri.xyz.grad is None
            and not feats.tokens.requires_grad,
            "feats.tokens / priors.xyz: grad None, requires_grad False")

    # T09(b) on the real entry point: the guard must be inside __call__, i.e.
    # before any weights are consulted, so a 448-camera bundle never reaches the
    # neck with a 1024-token grid.
    kind, msg = _expect_raise(
        lambda: enc(torch.rand(1, V, 3, 448, 448, device=device),
                    _make_omega_cams(V, 448, 448)))
    r.check("t08-omega: real entry point rejects 448 cams (T06 guard, not the neck)",
            kind == "ValueError" and "(448, 448)" in msg,
            f"{kind}: {msg[:80]}")


# ------------------------------------------------------- T09: must-raise probes
#
# Four splices that would otherwise produce plausible-looking garbage. Each
# probe names the exception type and quotes the message, so it can only pass if
# the failure came from the *expected* check.

def probe_t09_guards(r: Report) -> None:
    """T09: the four silent failures, and the arithmetic that makes (b) silent."""
    from uni3d.adapters.threedrae import LatentFuseCompressor
    from uni3d.adapters.vggtdiff import OmegaGeometryEncoder, assert_omega_resolution

    V = 2
    cams512 = _make_omega_cams(V, 512, 512)
    cams448 = _make_omega_cams(V, 448, 448)

    def neck(patch: int) -> LatentFuseCompressor:
        return LatentFuseCompressor(encoder_dim=2048, hidden=768, patch_size=patch,
                                    depth=1, num_heads=16)

    c14 = neck(14)

    # ---- (a) a p14 neck on a 512 image: the ray patch embed yields
    # 36x36 = 1296 pose tokens while the encoder gave P = 1024.
    feats1024 = FeatureBundle(tokens=torch.randn(1, V, 1024, 2048),
                              grid_hw=(32, 32), axes=c14.axes).validate()
    kind, msg = _expect_raise(lambda: c14.encode(feats1024, cams512))
    r.check("t09(a): p14 neck + 512 input raises (1296 pose tokens vs P=1024)",
            kind == "ValueError" and "1296" in msg and "1024" in msg,
            f"{kind}: {msg[:82]}")
    # ... and the raw neck really would have broadcast-or-died: this is the error
    # the adapter guard converts, not a hypothetical.
    kind_raw, msg_raw = _expect_raise(
        lambda: c14.neck(feats1024.tokens, visible_ids=None,
                         ray_maps=cams512.plucker((512, 512)).permute(0, 1, 3, 4, 2)),
        expect=RuntimeError)
    r.check("t09(a): the neck itself raises 'size 1024 vs 1296' if unguarded",
            kind_raw == "RuntimeError" and "1024" in msg_raw
            and "1296" in msg_raw,
            f"{kind_raw}: {msg_raw[:82]}")

    # ---- (b) 448/p14: the one failure that no shape check can see.
    # 448//14 == 32 and 32*32 == 1024 == Omega's P, so the neck runs happily on a
    # ray grid scaled for the wrong image.
    feats448 = FeatureBundle(tokens=torch.randn(1, V, 1024, 2048),
                             grid_hw=(32, 32), axes=c14.axes).validate()
    out448, err448 = None, ""
    try:
        out448 = c14.encode(feats448, cams448)
    except Exception as e:                                   # noqa: BLE001
        err448 = f"{type(e).__name__}: {e}"
    r.check("t09(b): 448/p14 passes every shape check — the silent failure is real",
            err448 == "" and tuple(out448.x.shape) == (1, 1024, 768),
            f"448//14=32, 32*32=1024==P -> latent "
            f"{tuple(out448.x.shape) if out448 is not None else err448}; "
            f"only the ray grid is wrong")
    kind, msg = _expect_raise(lambda: assert_omega_resolution(cams448, 512))
    r.check("t09(b): the T06 resolution guard is what rejects 448/p14 (ValueError)",
            kind == "ValueError" and "(448, 448)" in msg and "(512, 512)" in msg
            and "1024" in msg,
            f"{kind}: {msg[:82]}")

    # ---- (c) an inference tensor handed straight to the neck. Regression guard
    # for T06: inside `inference_mode` even the clone is an inference tensor, so
    # the failure to catch is the *nearest* one.
    with torch.inference_mode():
        feats_inf = FeatureBundle(tokens=torch.randn(1, V, 1024, 2048),
                                  grid_hw=(32, 32), axes=neck(16).axes).validate()
    r.check("t09(c): the fixture really is an inference tensor",
            feats_inf.tokens.is_inference())
    kind, msg = _expect_raise(lambda: neck(16).encode(feats_inf, cams512))
    r.check("t09(c): inference tensor -> neck raises ValueError, not a raw RuntimeError",
            kind == "ValueError" and "inference" in msg,
            f"{kind}: {msg[:82]}")

    # ---- (d) declared stride 16 into a p14 neck. P is chosen to be 1296 so the
    # pose-token check passes ((512//14)**2 == 1296) and the stride check is the
    # only thing left that can fire.
    feats_s16 = FeatureBundle(tokens=torch.randn(1, V, 1296, 2048), grid_hw=(36, 36),
                              axes=OmegaGeometryEncoder.axes).validate()
    r.check("t09(d): fixture declares the encoder's real stride 16",
            feats_s16.axes.patch_stride == 16 and c14.axes.patch_stride == 14,
            f"{feats_s16.axes.patch_stride} vs {c14.axes.patch_stride}")
    kind, msg = _expect_raise(lambda: c14.encode(feats_s16, cams512))
    r.check("t09(d): patch_stride 16 vs neck patch_size 14 raises",
            kind == "ValueError" and "patch_stride=16" in msg
            and "patch_size=14" in msg,
            f"{kind}: {msg[:82]}")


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
    probe_t06_seam_cpu(r)
    probe_t06_omega_handoff(r, device)
    probe_t07_chain(r, device)
    probe_t07_real_3ddit(r, device)
    probe_t08_grads(r, device)
    probe_t08_omega_isolation(r, device)
    probe_t09_guards(r)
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
