"""Export official 3DRAE EMA checkpoints and evaluate them on NVS data."""

import math
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file

from uni3d import paths
from uni3d.multiview import engine, threedrae, threedrae_dit


def export_ema(out: Path, stage: str, checkpoint: Path):
    """Read only the EMA tensors from the memory-mapped training archive."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if stage not in ("1", "2") or state.get("stage") != f"stage{stage}":
        raise ValueError(f"Expected official stage{stage} checkpoint at {checkpoint}")
    ema = state["ema"]
    if stage == "1":
        parts = {"neck": {}, "decoder": {}}
        for key, value in ema.items():
            name, _, parameter = key.partition(".")
            if name not in parts or not parameter:
                raise ValueError(f"Unexpected stage1 EMA key {key!r}")
            parts[name][parameter] = value
    else:
        parts = {"3ddit": ema}
    if not all(parts.values()):
        raise ValueError(f"Incomplete stage{stage} EMA in {checkpoint}")

    folder = out / f"stage{stage}"
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {"step": str(state["step"]), "checkpoint": str(checkpoint.resolve())}
    with TemporaryDirectory(dir=folder) as temporary:
        for name, weights in parts.items():
            tensors = {k: v.contiguous() for k, v in weights.items()}
            save_file(tensors, Path(temporary) / f"{name}.safetensors", metadata=metadata)
        for name in parts:
            filename = f"{name}.safetensors"
            (Path(temporary) / filename).replace(folder / filename)


class _ExportedDiT(threedrae_dit.Backend):
    """Keep the multiview sampler and forward pass, loading only experiment weights."""

    def __init__(self, device, stage1, checkpoint):
        paths.add("3drae")
        from stage1 import RAE_Latent
        from stage2.models import DiTwDDTHead
        from stage2.transport import Sampler, create_transport
        from utils import load_safetensors

        root = paths.REPO_ROOTS["3drae"]
        config = yaml.safe_load((root / "configs/training/dino2_stage2_scannet.yaml").read_text())
        params = config["autoencoder"]["params"]
        encoder = params["encoder_params"]
        encoder["dinov2_path"] = str(root / encoder["dinov2_path"])
        params.update(
            pretrained_neck_path=str(stage1 / "neck.safetensors"),
            pretrained_decoder_img_path=str(stage1 / "decoder.safetensors"),
            normalization_stat_path=str(stage1 / "stats.safetensors"),
        )
        self.rae = RAE_Latent(**params).to(device).eval().requires_grad_(False)
        self.model = DiTwDDTHead(**config["model"]["params"]).to(device)
        load_safetensors(self.model, checkpoint, strict=True)
        shift = math.sqrt(config["time_distribution_shift_dim"] / config["time_distribution_shift_base"])
        self.transport = create_transport(**config["transport"], time_dist_shift=shift)
        self.sample = Sampler(self.transport).sample_ode(num_steps=10)


def evaluate(args):
    """Use the same held-out cameras, PSNR and inference grids as multiview."""
    args = copy(args)
    args.stage = int(args.stage)
    if args.stage not in (1, 2):
        raise ValueError("3DRAE evaluation requires stage 1 or 2")
    stage1 = args.out / "stage1"
    args.out = args.out / f"stage{args.stage}"
    args.rae = stage1 if args.stage == 2 else None
    args.checkpoint = args.out / "3ddit.safetensors" if args.stage == 2 else stage1
    weights = args.checkpoint if args.stage == 2 else stage1 / "neck.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as archive:
        step = int((archive.metadata() or {}).get("step", 0))

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    if args.stage == 1:
        backend = threedrae.Backend(device, pretrained=False)
        from utils import load_safetensors

        load_safetensors(backend.model.neck, stage1 / "neck.safetensors", strict=True)
        load_safetensors(backend.model.decoder_img, stage1 / "decoder.safetensors", strict=True)
    else:
        backend = _ExportedDiT(device, stage1, args.checkpoint)
    split = (args.split or "test") if args.action == "infer" else args.action
    return engine.evaluate(args, backend, step, split, device)
