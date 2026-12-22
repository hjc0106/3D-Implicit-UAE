"""OneWorld single-image DiT head fine-tuning and four-step 3DGS sampling."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from uni3d import paths

from .oneworld import canonical_poses

_HEADS = ("head_blocks.", "main_to_head.", "head_camera.", "output_head.")


class Backend:
    def __init__(self, device: torch.device, pretrained: bool = True):
        if not pretrained:
            raise ValueError("OneWorld Stage 2 requires the released generator and RAE")
        paths.add("oneworld")
        paths.add_pkg("vggt")
        from infer import infer
        from oneworld.rae.checkpoint import load_rae_model, set_rae_inference
        from oneworld.rae.wan_flow import WanPi3Flow
        from pi3.models.pi3x import Pi3X

        weights = paths.REPO_ROOTS["oneworld"] / "weights"
        release = weights / "OneWorld"
        self.stats = infer.load_statistics(release / "latent_stats.pt", device)
        _, self.sigmas = infer.load_contract(release / "checkpoint")
        model, projector = WanPi3Flow.from_pretrained_with_text_projector(
            str(weights / "Wan2.1-T2V-1.3B"), max_views=8, head_depth=2,
            latent_dim=1056, input_alignment="", aligned_input=True,
        )
        del projector
        infer.load_named_parameters(release / "model.safetensors", model.float(), "generator.")
        self.model = model.to(device).eval().requires_grad_(False)
        # Wan lazily moves this plain tensor. Do so before inference_mode so
        # later gradient checkpointing can save it for backward.
        model.freqs = model.freqs.to(device)
        self._params = [p.requires_grad_(True) for name, p in model.named_parameters()
                        if name.startswith(_HEADS)]
        self._embeddings = {name: getattr(model, name) for name in
                            ("main_view_embedding", "head_view_embedding")}
        pi3x = Pi3X.from_pretrained(str(weights / "Pi3X")).to(device)
        self.rae, _ = load_rae_model(pi3x, str(release / "rae.json"), device)
        set_rae_inference(self.rae)

    def parameter_groups(self) -> list[dict]:
        return [{"params": self._params}]

    def _set_views(self, views):
        if views not in (8, 16):
            raise ValueError("OneWorld DiT expects 8 or 16 views")
        if views == self.model.max_views:
            return
        # The release has eight frozen slots. For MV16 interpolate both tables
        # along chronological view order, retaining the two endpoint embeddings.
        for name, original in self._embeddings.items():
            value = original
            if views != original.shape[1]:
                table = original.squeeze(2).transpose(1, 2)
                table = F.interpolate(table, size=views, mode="linear", align_corners=True)
                value = torch.nn.Parameter(table.transpose(1, 2).unsqueeze(2), requires_grad=False)
            setattr(self.model, name, value)
        self.model.max_views = self.rae.encoder.max_views = views

    def forward(self, batch, training: bool, use_lpips: bool):
        from infer import infer
        from oneworld.rae.wan_flow import (
            dynamic_timestep_shift, sample_x0_training_timestep, wan_flow_sample,
        )
        from pi3.utils.geometry import opencv_camera_to_plucker
        from train.train_dit import cross_view_correspondence_loss, latent_plucker

        rgb, K = batch["rgb"], batch["K"]
        views = K.shape[1]
        self._set_views(views)
        self.model.train(training)
        if rgb.shape[-2:] != (224, 448):
            raise ValueError("OneWorld DiT requires 224x448 images with adjusted intrinsics")
        poses = canonical_poses(batch["c2w"])
        rays = latent_plucker(poses, K, 16, 32, 224, 448, opencv_camera_to_plucker).float()
        stats = self.stats
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            raw = self.rae.encode_latent(rgb[:, :1], poses[:, :1], K[:, :1])["latent"].float()
            if training:
                gt = self.rae.encode_latent(rgb, poses, K)["latent"].float()
        cond = raw.new_zeros(1, views, 1056, 16, 32)
        cond[:, :1] = (raw - stats["ref_mean"]) / stats["ref_std"]
        mask = torch.zeros_like(cond[:, :, :1])
        mask[:, :1] = 1
        if not training:
            z = infer.sample(self.model, self.rae, cond, rays, mask, None, None,
                             poses, K, stats, self.sigmas, torch.initial_seed())
            latent = z * stats["target_std"] + stats["target_mean"]
            pred, _, _ = infer.decode_scene(self.rae, latent, poses, K, 0)
            return pred.new_zeros(()), pred[:, 1:]

        target = (gt - stats["target_mean"]) / stats["target_std"]
        shift = dynamic_timestep_shift(16, 32, views, 1056)
        sigma, t, weight = sample_x0_training_timestep(1, rgb.device, shift)
        noisy, _ = wan_flow_sample(target, torch.randn_like(target), sigma)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = self.model(noisy, cond, rays, mask, t, gradient_checkpointing="full").float()
        diff = F.mse_loss(pred, target) * weight.mean()
        latent = pred * stats["target_std"] + stats["target_mean"]
        correspondence, _ = cross_view_correspondence_loss(latent, gt, raw)
        return diff + 0.2 * correspondence, None
