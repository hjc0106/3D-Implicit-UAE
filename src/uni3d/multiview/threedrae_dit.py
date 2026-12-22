"""Single-image conditioned 3DRAE Stage 2 with frozen Stage 1 latents."""

import math

import torch
import yaml

from uni3d import paths
from .threedrae import camera_rays


class Backend:
    def __init__(self, device: torch.device, pretrained: bool = True):
        paths.add("3drae")
        from stage1 import RAE_Latent
        from stage2.models import DiTwDDTHead
        from stage2.transport import Sampler, create_transport
        from utils import load_safetensors

        root = paths.REPO_ROOTS["3drae"]
        weights = root / "checkpoints/dino2"
        config = yaml.safe_load((root / "configs/training/dino2_stage2_scannet.yaml").read_text())
        params = config["autoencoder"]["params"]
        encoder = params["encoder_params"]
        encoder["dinov2_path"] = str(root / encoder["dinov2_path"])
        params.update(
            pretrained_neck_path=str(weights / "neck.safetensors"),
            pretrained_decoder_img_path=str(weights / "decoder.safetensors"),
            normalization_stat_path=str(weights / "stats.safetensors"),
        )
        self.rae = RAE_Latent(**params).to(device).eval().requires_grad_(False)
        self.model = DiTwDDTHead(**config["model"]["params"]).to(device)
        if pretrained:
            load_safetensors(self.model, weights / "3ddit.safetensors", strict=True)
        shift = math.sqrt(config["time_distribution_shift_dim"] / config["time_distribution_shift_base"])
        self.transport = create_transport(**config["transport"], time_dist_shift=shift)
        self.sample = Sampler(self.transport).sample_ode(num_steps=10)

    def parameter_groups(self) -> list[dict]:
        return [dict(params=list(self.model.parameters()), betas=(0.9, 0.95), weight_decay=0.0)]

    def forward(self, batch, training: bool, use_lpips: bool):
        self.model.train(training)
        images = batch["rgb"]
        rays = camera_rays(batch, training)
        visible = torch.zeros((1, 1), device=images.device, dtype=torch.long)
        with torch.no_grad():
            condition = self.rae.encode(images[:, :1], visible, ray_maps=rays)
            if training:
                latent = self.rae.encode(images, None, ray_maps=rays)
        if training:
            terms = self.transport.training_losses(self.model, latent, {"ci": condition})
            return terms["loss"].mean(), None
        with torch.no_grad():
            noise = torch.randn_like(condition, dtype=torch.float32)
            generated = self.sample(noise, self.model.forward, ci=condition)[-1]
            rgb = self.rae.decode(generated.float(), rays)[0].float()
            return rgb.new_zeros(()), rgb[None, 1:].clamp(0, 1)
