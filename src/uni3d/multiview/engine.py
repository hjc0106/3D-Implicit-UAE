"""Single-GPU training, checkpointing and held-out evaluation for native backends."""

import fcntl
import hashlib
import json
from importlib import import_module
from pathlib import Path
from typing import Protocol, Optional

import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from .data import MultiView


class Backend(Protocol):
    """The runner owns optimization. Backends own mode changes and native transforms."""

    model: torch.nn.Module

    def parameter_groups(self) -> list[dict]: ...

    def forward(self, batch: dict, training: bool, use_lpips: bool) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return scalar loss and RGB predictions, optional during latent training."""
        ...


def dataset(args, split):
    return MultiView(args.root, args.views, split, 448 if args.model == "oneworld" else 224,
                     chronological=args.stage == 2, context_only=args.action == "infer")


def prepare(batch, args, device):
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    if args.model == "oneworld" and args.stage == 2:
        # Published flow statistics are calibrated for 16 x 32 latent patches.
        batch["rgb"] = batch["rgb"][..., 112:336, :]
        batch["K"][..., 1, 2] -= 112
    return batch


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False, default=str) + "\n")


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def load_rae(backend, path, config):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    expected = dict(version=1, stage=1, scratch=False, model=config["model"], views=config["views"])
    if any(saved["config"][k] != v for k, v in expected.items()):
        raise ValueError("Expected a fine-tuned Stage 1 checkpoint for the same model and views")
    # Stage 1 checkpoints omit the frozen backbone, already loaded from the release.
    state = saved["model"]
    if not state or not state.keys() <= backend.rae.state_dict().keys():
        raise ValueError("Incompatible RAE parameters")
    backend.rae.load_state_dict(state, strict=False)


def train_state(model):
    # Frozen parameters come from the original release. Persist mutable buffers too.
    frozen = {k for k, p in model.named_parameters() if not p.requires_grad}
    return {k: v for k, v in model.state_dict().items() if k not in frozen}


def restore(model, state):
    if state.keys() != train_state(model).keys():
        raise ValueError("Checkpoint and backend have different trainable parameters or buffers")
    model.load_state_dict(state, strict=False)


def save(path, backend, opt, config, step, best):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(config=config, step=step, model=train_state(backend.model),
                    optimizer=opt.state_dict(), best=best), tmp)
    tmp.replace(path)


def order(length, start, stop, seed):
    while start < stop:
        epoch, offset = divmod(start, length)
        indices = torch.randperm(length, generator=torch.Generator().manual_seed(seed + epoch))
        take = min(stop - start, length - offset)
        yield from indices[offset:offset + take].tolist()
        start += take


def save_grid(path, frames):
    grid = torch.cat(frames.unbind(0), dim=-1).permute(1, 2, 0)
    Image.fromarray(grid.clamp(0, 1).mul(255).round().byte().cpu().numpy()).save(path)


@torch.no_grad()
def evaluate(args, backend: Backend, step, split, device):
    data = dataset(args, split)
    infer = args.action == "infer"
    start = args.index
    if start >= len(data):
        raise IndexError(f"Index {start} outside {split} of size {len(data)}")
    limit = args.limit or (1 if infer else len(data))
    indices = range(start, min(start + limit, len(data)))
    folder = args.out / (f"infer_{split}_{step}" if infer else f"{split}_{step}")
    folder.mkdir(exist_ok=True)
    records = []
    n = 1 if args.stage == 2 else args.views // 2
    for i, batch in zip(indices, DataLoader(Subset(data, indices), batch_size=1)):
        torch.manual_seed(args.seed + i)
        batch = prepare(batch, args, device)
        rgb = batch["rgb"]
        batch["rgb"] = rgb[:, :n].clone()
        _, pred = backend.forward(batch, training=False, use_lpips=False)
        if pred.shape != (1, args.views - n, *rgb.shape[2:]) or not torch.isfinite(pred).all():
            raise ValueError(f"Invalid prediction for sequence {i}, shape {pred.shape}")
        row = dict(index=i, name=batch["name"][0], cameras=batch["ids"][0].tolist())
        if infer:
            save_grid(folder / f"{i}.png", pred[0])
        else:
            target = rgb[0, n:]
            mse = (pred[0] - target).square().mean((1, 2, 3))
            row["psnr"] = (-10 * mse.clamp_min(1e-12).log10()).tolist()
            if i == start:
                refs = rgb[0, :n].expand_as(target)
                save_grid(folder / f"{i}.png", torch.cat((refs, target, pred[0]), dim=2))
        records.append(row)
    report = dict(model=args.model, stage=args.stage, views=args.views, split=split,
                  step=step, sequences=len(records), seed=args.seed, index=start,
                  checkpoint="in-memory" if args.action == "train" else str(args.checkpoint or "release"),
                  rae=str(args.rae) if args.rae else None)
    if not infer:
        scores = [s for row in records for s in row["psnr"]]
        report.update(psnr=sum(scores) / len(scores), frames=len(scores))
    print(json.dumps(report))
    write_json(folder / "metrics.json", dict(**report, records=records))
    return report.get("psnr")


def train(args, backend: Backend, saved, config, device):
    data = dataset(args, "train")
    config.update(train_sha256=digest(data.index),
                  seed=args.seed, lpips_start=args.lpips_start, val_limit=args.limit)
    if args.val_every or (saved and "val_sha256" in saved["config"]):
        config["val_sha256"] = digest(dataset(args, "val").index)
    # A run with no prior validation may choose its first validation subset on resume.
    ignored = {"rae_path"}
    if saved and "val_sha256" not in saved["config"]:
        ignored.add("val_limit")
    if saved and any(config[k] != v for k, v in saved["config"].items() if k not in ignored):
        raise ValueError("Training manifest or run configuration changed")
    step = saved["step"] if saved else 0
    best = saved["best"] if saved and args.checkpoint.parent.resolve() == args.out.resolve() else None
    if step >= args.steps:
        raise ValueError("--steps must exceed the checkpoint step")
    opt = torch.optim.AdamW(backend.parameter_groups(), lr=config["lr"],
                            betas=(0.9, 0.95), weight_decay=0)
    if saved:
        opt.load_state_dict(saved["optimizer"])
    params = [p for group in opt.param_groups for p in group["params"]]
    write_json(args.out / "config.json", dict(**config, root=args.root, steps=args.steps,
                                               save_every=args.save_every, val_every=args.val_every))
    loader = DataLoader(data, batch_size=1, sampler=order(len(data), step, args.steps, args.seed))
    for batch in loader:
        torch.manual_seed(args.seed + 17000 + step)
        batch = prepare(batch, args, device)
        opt.zero_grad(set_to_none=True)
        loss, prediction = backend.forward(batch, training=True, use_lpips=step >= args.lpips_start)
        del prediction
        if loss.numel() != 1 or not torch.isfinite(loss):
            raise ValueError("Non-finite or non-scalar training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if norm.item() == 0:
            raise RuntimeError("No gradient reached the optimizer")
        opt.step()
        step += 1
        record = dict(step=step, sample=batch["name"][0], loss=loss.item(), grad=norm.item(),
                      lr=opt.param_groups[0]["lr"])
        print(json.dumps(record))
        with (args.out / "train.jsonl").open("a") as log:
            log.write(json.dumps(record, allow_nan=False) + "\n")
        validate = args.val_every and (step % args.val_every == 0 or step == args.steps)
        if validate:
            score = evaluate(args, backend, step, "val", device)
            if best is None or score > best:
                best = score
                save(args.out / "best.pt", backend, opt, config, step, best)
        if validate or step % args.save_every == 0 or step == args.steps:
            save(args.out / "last.pt", backend, opt, config, step, best)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "train" and (args.out / "last.pt").exists():
            if not args.checkpoint or not args.checkpoint.samefile(args.out / "last.pt"):
                raise FileExistsError("Use a new output directory or resume its last.pt")
        saved = None
        config = dict(version=1, model=args.model, stage=args.stage, views=args.views)
        if args.checkpoint:
            saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
            if any(saved["config"][k] != v for k, v in config.items()):
                raise ValueError("Checkpoint version, model, stage or views mismatch")
            args.scratch = saved["config"]["scratch"]
        previous = saved["config"] if saved else {}
        if args.seed is None:
            args.seed = previous.get("seed", 42)
        if args.lpips_start is None:
            args.lpips_start = previous.get("lpips_start", 20 if args.model == "oneworld" else 0)
        if args.limit is None and args.action == "train":
            args.limit = previous.get("val_limit")
        if "rae_path" in previous and not args.rae:
            args.rae = Path(previous["rae_path"])
        if args.rae:
            config.update(rae_path=str(args.rae.resolve()), rae_sha256=digest(args.rae))
            if saved and config["rae_sha256"] != previous.get("rae_sha256"):
                raise ValueError("Stage 2 checkpoint requires its original RAE")
        torch.manual_seed(args.seed)
        device = torch.device("cuda")
        name = "threedrae" if args.model == "3drae" else "oneworld"
        if args.stage == 2:
            name += "_dit"
        backend = import_module(f".{name}", __package__).Backend(device, pretrained=not args.scratch)
        if args.rae:
            load_rae(backend, args.rae, config)
        if saved:
            restore(backend.model, saved["model"])
        if args.action == "train":
            default_lr = 1e-6 if args.model == "3drae" else (5e-6 if args.stage == 1 else 2e-6)
            config.update(scratch=args.scratch, lr=args.lr or (saved["config"]["lr"] if saved else default_lr))
            train(args, backend, saved, config, device)
        else:
            split = (args.split or "test") if args.action == "infer" else args.action
            evaluate(args, backend, saved["step"] if saved else 0, split, device)
