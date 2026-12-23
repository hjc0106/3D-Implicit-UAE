"""OneWorld native DDP and FSDP runners. No writes to the release tree."""
import json
from functools import partial
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import torch
from uni3d import paths
from uni3d.multiview.data import manifest_path
from .native import local_lpips, wrap_decoder
from .ow_data import WEIGHTS, loader


def latest(folder):
    slot, step = (folder / "latest.txt").read_text().split()
    checkpoint = folder / "checkpoints" / f"slot{slot}"
    meta = json.loads((checkpoint / "contract.json").read_text())
    if int(step) != meta["step"]:
        raise ValueError(f"Inconsistent checkpoint pointer in {folder}")
    return checkpoint, int(step)


def load_release(model, projector):
    """Optional warm start from the merged release, matching the selected context count."""
    from safetensors import safe_open
    with safe_open(WEIGHTS / "OneWorld/model.safetensors", framework="pt") as archive:
        with torch.no_grad():
            for module, prefix in ((model, "generator."), (projector, "text_projector.")):
                for name, param in module.named_parameters():
                    tensor = archive.get_tensor(prefix + name)
                    if name in ("main_view_embedding", "head_view_embedding"):
                        tensor = tensor[:, :model.max_views]
                    if param.shape != tensor.shape:
                        raise ValueError(f"Release shape mismatch at {prefix}{name}")
                    param.copy_(tensor)


def native_module(a, name, source_step=None):
    # Apply version-checked unified diffs to a stdout stream. The upstream files,
    # objectives, optimizer loops and distributed checkpoint code stay in place.
    original = paths.REPO_ROOTS["oneworld"] / "train" / (name + ".py")
    diff = Path(__file__).with_name(name + ".patch")
    source = subprocess.run(
        ["patch", "--batch", "--fuzz=0", "--silent", "-o", "-", str(original)],
        input=diff.read_bytes(), stdout=subprocess.PIPE, check=True,
    ).stdout
    module = ModuleType(name)
    module.__file__ = str(original)
    version = 4 if manifest_path(a.root, a.views, "train").name == "train.jsonl" else 3
    vars(module).update(dataset_version=version, v3_views=a.views // 2, v3_loader=partial(loader, a),
                        v3_seed=a.seed, v3_pretrained=a.pretrained, v3_source_step=source_step,
                        local_lpips=local_lpips, load_release=load_release, v3_wrap_decoder=wrap_decoder)
    exec(compile(source, str(diff.with_suffix(".adapted.py")), "exec"), vars(module))
    return module


def flow(a):
    folder = a.out / f"stage{a.stage}"
    assets = a.out / "assets"
    rae = a.out / "stage1"
    flags = [
        "--out", folder, "--pi3", WEIGHTS / "Pi3X", "--wan", WEIGHTS / "Wan2.1-T2V-1.3B",
        "--rae", rae / "final.pt", "--stats", rae / "stats.pt", "--data-root", a.root,
        "--re10k-root", a.root, "--workers", a.workers, "--batch-size", 1,
        "--input-align", a.input_align or assets / "align.pt", "--text-store", a.text_store or assets / "text.json",
    ]
    if a.steps and a.steps <= 10:
        flags += ["--log-every", 1]
    dit = native_module(a, "train_dit")
    resume = a.resume
    if a.stage == "4":
        teacher, source_step = latest(a.out / "stage3")
        with patch.dict(sys.modules, {"train_dit": dit}):
            entry = native_module(a, "train_distill", source_step)
        total = a.steps or 20000
        flags += ["--updates", total, "--source-checkpoint", teacher,
                  "--seed", a.seed, "--checkpoint-every", a.save_every or 5000]
    else:
        entry = dit
        if a.stage == "3":
            flags.append("--mdf")
            if not resume:
                resume, _ = latest(a.out / "stage2")
        total = a.steps or (120000 if a.stage == "3" else 100000)
        flags += ["--steps", total, "--decay-start", min(10000, total - 1),
                  "--ckpt-every", a.save_every or 10000, "--gradient-checkpointing"]
    if resume:
        meta = json.loads((resume / "contract.json").read_text())
        if meta["views"] != a.views // 2 or meta["world_size"] != a.gpus or meta["step"] >= total:
            raise ValueError("Resume requires matching context count, world size and a higher total step")
    flags += ["--resume", resume or ""]
    with patch.object(sys, "argv", [entry.__file__, *map(str, flags)]):
        entry.main()
    if latest(folder)[1] != total:
        raise RuntimeError("OneWorld did not reach the requested update count")


def run(a):
    paths.add("oneworld")
    paths.add_pkg("vggt")
    if a.action in ("val", "test", "infer", "verify"):
        if a.stage == "1":
            from .ow_rae import evaluate
        else:
            from .ow_eval import evaluate
        return evaluate(a)
    if a.stage in ("1", "stats"):
        from . import ow_rae
        return (ow_rae.stats if a.stage == "stats" else ow_rae.train)(a)
    return flow(a)
