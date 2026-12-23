"""Launch native multi-GPU training, then export completed checkpoints."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from uni3d.multiview.data import manifest_path
from uni3d.paths import CODES
from uni3d.multiview.engine import digest


def positive(value):
    if int(value) <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(value)


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("3drae", "oneworld"))
    p.add_argument("action", choices=("train", "stats", "export", "val", "test", "infer", "verify"))
    p.add_argument("--stage", choices=("1", "2", "3", "4"))
    p.add_argument("--views", type=int, choices=(8, 16), required=True)
    p.add_argument("--root", type=Path, default=CODES / "matrixcity-gs-standard/data/nvs_dataset_v3")
    p.add_argument("--out", type=Path, required=True, help="One experiment root shared by all stages")
    p.add_argument("--gpus", type=positive, default=1)
    p.add_argument("--steps", type=positive, help="Total steps, or maximum batches per rank for stats")
    p.add_argument("--resume", type=Path, help="Native training checkpoint")
    p.add_argument("--checkpoint", type=Path, help="Checkpoint for explicit export")
    p.add_argument("--pretrained", action="store_true", help="Initialize from released weights")
    p.add_argument("--text-store", type=Path)
    p.add_argument("--input-align", type=Path)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=positive)
    p.add_argument("--vis-every", type=int)
    p.add_argument("--disc-start", type=int)
    p.add_argument("--gan-start", type=int)
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--limit", type=positive)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--split", choices=("train", "val", "test"))
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.action == "verify":
        if a.model != "oneworld":
            p.error("verify is a combined OneWorld evaluation. Use val, test or infer for 3DRAE")
        a.limit = a.limit or 1
    if a.model == "oneworld":
        if a.action == "export" or a.precision != "bf16":
            p.error("OneWorld uses BF16 and native sharded checkpoints directly")
        if a.stage in ("3", "4") and a.pretrained:
            p.error("MDF and distillation use the preceding stage checkpoint")
        if a.action == "train" and a.stage in ("2", "3") and a.gpus % 2:
            p.error("OneWorld uses an even global batch for the 1:1 text mix")
        if a.stage == "4" and a.steps and a.steps % 5:
            p.error("distillation requires a multiple of 5 updates")
    if a.action == "stats":
        if a.stage:
            p.error("stats is a separate step between stages 1 and 2")
        a.stage = "stats"
    if not a.stage or (a.model == "3drae" and a.stage in ("3", "4")):
        p.error("specify a supported --stage")
    if a.workers < 0 or a.index < 0 or any(i is not None and i < 0 for i in (a.gan_start, a.disc_start, a.vis_every)):
        p.error("negative worker count, index, or interval")
    if a.resume and (a.pretrained or a.action != "train"):
        p.error("--resume is only for training without --pretrained")
    if a.action == "export" and not a.checkpoint:
        p.error("export needs --checkpoint")
    if a.checkpoint and a.action != "export":
        p.error("--checkpoint is for export, use --resume for training")
    for key in ("root", "out", "resume", "checkpoint", "text_store", "input_align"):
        if getattr(a, key):
            setattr(a, key, getattr(a, key).expanduser().resolve())
    return a


def worker(a):
    import torch
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    if "UNI3D_GPU_FRACTION" in os.environ:
        torch.cuda.set_per_process_memory_fraction(float(os.environ["UNI3D_GPU_FRACTION"]), local)
    if a.model == "3drae":
        from .threedrae import run
    else:
        from .oneworld import run
    run(a)


def launch(a, argv):
    import torch
    if a.action != "export" and a.gpus > torch.cuda.device_count():
        raise RuntimeError("Requested more GPUs than visible via CUDA_VISIBLE_DEVICES")
    a.out.mkdir(parents=True, exist_ok=True)
    testing = a.action in ("test", "infer", "val", "verify")
    # A completed stage may be evaluated while the next stage is training.
    lockfile = f".stage{a.stage}.lock" if testing else ".official.lock"
    with (a.out / lockfile).open("a") as lock, (a.out / f".stage{a.stage}.lock").open("a") as stage_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not testing:
            fcntl.flock(stage_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.model == "3drae":
            from .export import export_ema, evaluate
        path = a.out / "experiment.json"
        if path.exists():
            prior = json.loads(path.read_text())
            if (prior["views"], prior["model"]) != (a.views, a.model):
                raise ValueError("Experiment model or view count mismatch")
        # Do not mix downstream checkpoints with newly exported Stage 1 weights.
        stage1 = a.out / "stage1"
        stats = stage1 / ("stats.safetensors" if a.model == "3drae" else "stats.pt")
        if a.stage == "1" and not testing and stats.exists():
            raise FileExistsError("Stage 1 already has latent statistics. Resume in a fresh --out to recompute them.")
        if a.action == "stats" and stats.exists():
            raise FileExistsError(f"Refusing to overwrite {stats}")
        if a.stage in ("2", "3", "4") and a.action != "export" and not stats.is_file():
            raise FileNotFoundError(f"Run stats before this stage: {stats}")
        if testing and a.model == "3drae":
            return evaluate(a)
        if testing and a.stage == "1":
            from uni3d import paths
            paths.add("oneworld")
            paths.add_pkg("vggt")
            from .ow_rae import evaluate
            return evaluate(a)
        if a.action == "export":
            return export_ema(a.out, a.stage, a.checkpoint)
        if not testing:
            manifest = manifest_path(a.root, a.views, "train")
            config = dict(model=a.model, views=a.views, train_sha256=digest(manifest), seed=a.seed)
            if path.exists() and json.loads(path.read_text()) != config:
                raise ValueError("Model, views, training data or seed changed. Use a separate --out")
            path.write_text(json.dumps(config, indent=2))
        if a.model == "oneworld" and not testing:
            from .ow_data import prepare_assets
            prepare_assets(a)
        folder = a.out / f"stage{a.stage}"
        if a.action == "train":
            folder.mkdir(exist_ok=True)
            if not a.resume and any((folder / name).exists() for name in ("final.pt", "latest.txt")):
                raise FileExistsError("Use --resume or choose a new experiment")
            world = folder / "world_size"
            if a.resume and world.exists() and int(world.read_text()) != a.gpus:
                raise ValueError("Resume with the original number of ranks")
            if not a.resume and any((folder / "checkpoints").glob("step-*.pt")):
                raise FileExistsError("Use --resume or choose a new experiment")
            world.write_text(str(a.gpus))
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc-per-node={a.gpus}", "--module", "uni3d.official", *argv, "--worker"]
        subprocess.run(cmd, check=True)
        if a.action == "train" and a.model == "3drae":
            latest = max((folder / "checkpoints").glob("step-*.pt"))
            export_ema(a.out, a.stage, latest)


if __name__ == "__main__":
    args = parse(sys.argv[1:])
    if args.worker:
        worker(args)
    else:
        launch(args, sys.argv[1:])
