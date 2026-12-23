"""Run the upstream 3DRAE entry points with the unified NVS dataset."""

from __future__ import annotations

import importlib.util
import os
import sys
import warnings
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from uni3d import paths

_RELEASE = paths.REPO_ROOTS["3drae"]
_WEIGHTS = _RELEASE / "checkpoints" / "dino2"
_SCRIPTS = {"1": "train_stage1", "stats": "calculate_stat", "2": "train_stage2"}


def _script(stage):
    name = _SCRIPTS[stage]
    path = _RELEASE / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_3drae_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _configure(args, module):
    suffix = "stat" if args.stage == "stats" else f"stage{args.stage}"
    filename = f"dino2_{suffix}_scannet.yaml"
    _, config = module.load_config(_RELEASE / "configs" / "training" / filename)
    config["dataset"].update(path=str(args.root), views=args.views)
    stage1 = args.out / "stage1"
    if args.stage == "stats":
        config["statistics"].update(num_workers=args.workers, seed=args.seed)
        config["model"]["params"]["pretrained_neck_path"] = str(stage1 / "neck.safetensors")
        return filename, config

    train = config["training"]
    train.update(seed=args.seed, num_workers=args.workers)
    for key, value in (
        ("max_steps", args.steps),
        ("checkpoint_interval", args.save_every),
        ("vis_interval", args.vis_every),
    ):
        if value is not None:
            train[key] = value
    if train["max_steps"] < train["log_interval"]:
        train["log_interval"] = 1
    if args.stage == "1":
        if args.pretrained:
            config["model"]["params"].update(
                pretrained_neck_path=str(_WEIGHTS / "neck.safetensors"),
                pretrained_decoder_img_path=str(_WEIGHTS / "decoder.safetensors"),
            )
        if args.disc_start is not None:
            config["loss"]["discriminator_start_step"] = args.disc_start
        if args.gan_start is not None:
            config["loss"]["gan_start_step"] = args.gan_start
    else:
        config["autoencoder"]["params"].update(
            pretrained_neck_path=str(stage1 / "neck.safetensors"),
            pretrained_decoder_img_path=str(stage1 / "decoder.safetensors"),
            normalization_stat_path=str(stage1 / "stats.safetensors"),
        )
    return filename, config


def _arguments(args, config_path):
    argv = ["--config", str(config_path), "--precision", args.precision]
    if args.stage == "stats":
        argv.extend(["--output", str(args.out / "stage1" / "stats.safetensors")])
        if args.steps is not None:
            argv.extend(["--max-batches", str(args.steps)])
    else:
        argv.extend(["--output-dir", str(args.out / f"stage{args.stage}")])
        if args.resume is not None:
            argv.extend(["--resume", str(args.resume)])
        elif args.stage == "2" and args.pretrained:
            argv.extend(["--init-weights", str(_WEIGHTS / "3ddit.safetensors")])
    return argv


def _checkpoint_hooks(module, args, config):
    """Extend the native checkpoint while keeping upstream state keys intact."""
    from uni3d.multiview.data import manifest_path
    from uni3d.multiview.engine import digest

    accumulation = int(config["training"].get("gradient_accumulation_steps", 1))
    data = {
        "views": args.views,
        "seed": args.seed,
        "world_size": int(os.environ.get("WORLD_SIZE", 1)),
        "gradient_accumulation_steps": accumulation,
        "train_sha256": digest(manifest_path(args.root, args.views, "train")),
    }
    start_step = 0
    scaler_state = None
    if args.resume is not None:
        # Upstream constructs the loader before restoring model/optimizer.
        # Read only metadata here, without duplicating the checkpoint tensors.
        state = torch.load(args.resume, map_location="meta", mmap=True, weights_only=True)
        if state["stage"] != f"stage{args.stage}":
            raise ValueError(f"Wrong checkpoint stage {state['stage']}")
        if "uni3d_data" in state:
            changed = [k for k, v in data.items() if state["uni3d_data"].get(k) != v]
            if changed:
                raise ValueError(f"Checkpoint data mismatch: {', '.join(changed)}")
        else:
            warnings.warn("Legacy checkpoint has no training data identity to verify")
        start_step = int(state["step"]) * accumulation
        scaler_state = state.get("scaler")
        if args.precision == "fp16" and not scaler_state:
            warnings.warn("No fp16 scaler in checkpoint. Starting with a fresh scaler.")

    make_scaler = module.make_grad_scaler
    save = module.save_checkpoint
    scaler = None

    def make_grad_scaler(precision):
        nonlocal scaler
        scaler = make_scaler(precision)
        if scaler.is_enabled() and scaler_state:
            scaler.load_state_dict(scaler_state)
        return scaler

    def save_checkpoint(path, state):
        state["uni3d_data"] = data
        if scaler.is_enabled():
            state["scaler"] = scaler.state_dict()
        save(path, state)

    module.make_grad_scaler = make_grad_scaler
    module.save_checkpoint = save_checkpoint
    return start_step


def run(args):
    """Delegate training, DDP, checkpointing and statistics to the release."""
    from .data import build_loader

    if args.resume is not None and (args.pretrained or args.stage == "stats"):
        raise ValueError("Resume requires a training stage without --pretrained")
    # The release imports top-level packages and prepends its own source path.
    old_path, old_argv = sys.path[:], sys.argv
    old_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        paths.add("3drae")
        module = _script(args.stage)
        filename, config = _configure(args, module)
        start_step = 0 if args.stage == "stats" else _checkpoint_hooks(module, args, config)
        module.build_scannet_loader = partial(
            build_loader, root=args.root, views=args.views, stage=args.stage, start_step=start_step
        )
        # Each rank gets a private file. The release copies the effective YAML
        # into the experiment directory on rank zero.
        with TemporaryDirectory(prefix="uni3d-3drae-") as directory:
            config_path = Path(directory) / filename
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))
            sys.argv = [module.__file__, *_arguments(args, config_path)]
            module.main()
    finally:
        sys.path[:] = old_path
        sys.argv = old_argv
        sys.dont_write_bytecode = old_bytecode
