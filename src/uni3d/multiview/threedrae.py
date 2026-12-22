"""3DRAE Stage 1 novel-view reconstruction with the released DINOv2 model."""

import torch
import yaml

from uni3d import paths


def camera_rays(batch, training: bool):
    from utils.camera import plucker_rays_from_K_w2c

    images = batch["rgb"]
    if training and images.shape[:2] != batch["K"].shape[:2]:
        raise ValueError("Training requires RGB for every camera")
    height, width = images.shape[-2:]
    # Keep the camera transform in double precision and ray construction in
    # float32 even when the caller enables autocast for the transformer.
    with torch.autocast(images.device.type, enabled=False):
        poses = batch["c2w"][0]
        reference = batch.get("ray_reference", poses[None, :len(poses) // 2])[0]
        relative = torch.linalg.inv(poses) @ reference[0]
        offsets = reference[:, :3, 3] - reference[0, :3, 3]
        distance = torch.linalg.vector_norm(offsets, dim=-1).max()
        scale = torch.rand((), device=images.device) * 1.5 + 0.5 if training else 1.0
        relative[:, :3, 3] /= (distance / scale).clamp_min(0.1)
        return plucker_rays_from_K_w2c(batch["K"][0], relative.float(), height, width)[None]


class Backend:
    def __init__(self, device: torch.device, pretrained: bool = True):
        paths.add("3drae")
        from stage1 import RAE_Latent

        root = paths.REPO_ROOTS["3drae"]
        config = yaml.safe_load((root / "configs/training/dino2_stage1_scannet.yaml").read_text())
        params = config["model"]["params"]
        encoder = params["encoder_params"]
        # Stage 1 always uses a frozen feature extractor, including scratch runs.
        encoder["dinov2_path"] = str(root / encoder["dinov2_path"])
        if pretrained:
            weights = root / "checkpoints/dino2"
            params.update(
                pretrained_neck_path=str(weights / "neck.safetensors"),
                pretrained_decoder_img_path=str(weights / "decoder.safetensors"),
            )
        self.model = RAE_Latent(**params).to(device)
        self.model.encoder.requires_grad_(False).eval()
        self.perceptual = None
        self._weights = (
            root / config["perceptual"]["vgg_weights"],
            root / config["perceptual"]["lpips_weights"],
        )
        self._weight = config["loss"]["perceptual_weight"]

    def parameter_groups(self) -> list[dict]:
        params = [p for p in self.model.parameters() if p.requires_grad]
        return [dict(params=params, betas=(0.9, 0.95), weight_decay=0.0)]

    def forward(self, batch, training: bool, use_lpips: bool):
        images = batch["rgb"]
        b, views = batch["K"].shape[:2]
        if b != 1 or views < 2 or views % 2:
            raise ValueError("3DRAE requires one scene with equally many context and target views")
        n = views // 2
        self.model.train(training)
        self.model.encoder.eval()
        rays = camera_rays(batch, training)
        visible = torch.arange(n, device=images.device)[None]
        reconstruction = self.model(images[:, :n], visible, rays[:, :n], rays[:, n:])[0]
        reconstruction = reconstruction.float()
        loss = reconstruction.new_zeros(())
        if training:
            target = images[0, n:]
            loss = (reconstruction - target).abs().mean()
            if use_lpips:
                if self.perceptual is None:
                    from disc import LPIPS

                    self.perceptual = LPIPS(*self._weights).to(images.device).eval().requires_grad_(False)
                loss = loss + self._weight * self.perceptual(target * 2 - 1, reconstruction * 2 - 1)
        return loss, reconstruction[None].clamp(0, 1)
