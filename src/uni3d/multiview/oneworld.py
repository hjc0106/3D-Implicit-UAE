"""Native OneWorld RAE training and held-out view rendering."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from uni3d import paths


def canonical_poses(c2w):
    from oneworld.rae.camera import canonicalize_pi3_cameras

    # Subtract the origin before Pi3 converts global coordinates to float32.
    cameras = c2w.clone()
    cameras[..., :3, 3] -= c2w[:, :1, :3, 3]
    return canonicalize_pi3_cameras(cameras, scale_view_count=cameras.shape[1]).c2w


def _new_rae(pi3x, checkpoint, device):
    """Start with stock Pi3X and fresh heads, retaining fixed Pi3 feature statistics."""
    from oneworld.rae.model import RAE
    from safetensors import safe_open

    model = RAE(
        pi3x, appearance_dim=32, appearance_hidden_dim=384, appearance_depth=6,
        appearance_heads=8, appearance_transformer_dropout=0.0, rgb_skip_drop=0.0,
        features=256, sh_degree=1, grad_checkpoint=False, level_drop_prob=0.0,
        gaussian_ray_mode="z_depth", detail_hidden_dim=0, detail_merge="feature",
    ).to(device)
    with safe_open(checkpoint.with_name("model.safetensors"), framework="pt") as tensors:
        model.load_decoder_denorm_stats({
            "format": model.DENORM_FORMAT,
            "channels": model.geometry_dim,
            "scale": tensors.get_tensor("rae.decoder_denorm_scale").flatten(),
            "bias": tensors.get_tensor("rae.decoder_denorm_bias").flatten(),
        })
    model.heads.rgb_head._coarse_scale.fill_(1.0)
    model.heads.rgb_head._detail_scale.fill_(1.0)
    return model


class Backend:
    def __init__(self, device: torch.device, pretrained: bool = True):
        paths.add("oneworld")
        paths.add_pkg("vggt")
        from oneworld.rae.checkpoint import load_rae_model
        from pi3.models.pi3x import Pi3X
        from train.train_rae import configure_trainable

        weights = paths.REPO_ROOTS["oneworld"] / "weights"
        pi3x = Pi3X.from_pretrained(str(weights / "Pi3X")).to(device)
        checkpoint = weights / "OneWorld" / "rae.json"
        if pretrained:
            self.model, _ = load_rae_model(pi3x, str(checkpoint), device)
        else:
            self.model = _new_rae(pi3x, checkpoint, device)
        self._groups = configure_trainable(self.model)
        self._lpips = None

    def parameter_groups(self) -> list[dict]:
        return [{"params": params} for params in self._groups]

    def _perceptual(self, device):
        if self._lpips is None:
            paths.add("3drae")
            from disc.lpips import LPIPS

            weights = paths.REPO_ROOTS["3drae"] / "checkpoints" / "perceptual"
            self._lpips = LPIPS(weights / "vgg16-397923af.pth", weights / "vgg.pth")
            self._lpips.to(device).eval().requires_grad_(False)
        return self._lpips

    def forward(self, batch, training: bool, use_lpips: bool):
        self.model.train(training)
        cameras, K = batch["c2w"], batch["K"]
        views = cameras.shape[1]
        if views % 2 or not 2 <= views <= 16:
            raise ValueError("OneWorld expects 1 to 8 context views and as many targets")
        mid = views // 2
        ref = batch["rgb"][:, :mid]
        poses = canonical_poses(cameras)
        renders = [dict(c2w=poses[:, mid:], K=K[:, mid:], random_background=False)]
        if training:
            renders.append(dict(c2w=poses[:, :mid], K=K[:, :mid], random_background=False))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = self.model(
                ref, poses[:, :mid], K[:, :mid], want=("rgb", "depth", "gs"),
                renders=renders, random_background=False,
            )
        if not result["gs_ok"]:
            raise ValueError("OneWorld generated invalid Gaussians")
        pred = result["renders"][0]["rgb"].float()
        if not training:
            return pred.new_zeros(()), pred.clamp(0, 1)

        target = batch["rgb"][:, mid:]
        direct = result["rgb"].float()
        context = result["renders"][1]["rgb"].float()
        loss = (F.mse_loss(pred, target) + F.mse_loss(direct, ref)
                + F.mse_loss(context, ref)) / 3 + 1e-6 * result["kl_loss"]
        if use_lpips:
            lpips = self._perceptual(ref.device)
            loss = loss + 0.025 * (
                lpips(ref[0] * 2 - 1, direct[0] * 2 - 1)
                + lpips(target[0] * 2 - 1, pred[0] * 2 - 1)
            )
        return loss, pred.clamp(0, 1)
