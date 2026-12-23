"""Inspect native distributed acceptance runs without loading GPU state."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open


def check_reports(folder, info, stage, step, root):
    reports = []
    for split in ("val", "test", "infer_test"):
        path = folder / f"{split}_{step}/metrics.json"
        report = json.loads(path.read_text())
        expected = dict(model=info["model"], views=info["views"], stage=stage, step=step,
                        split=split.removeprefix("infer_"), sequences=1)
        if any(report.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Wrong evaluation identity in {path}")
        row, = report["records"]
        if len(set(row["cameras"])) != info["views"]:
            raise ValueError(f"Wrong camera count in {path}")
        if root is not None:
            from uni3d.multiview.data import manifest_path
            from itertools import islice
            index = manifest_path(root, info["views"], expected["split"])
            with index.open() as stream:
                sample = json.loads(next(islice(stream, report["index"], None)))
            views = sample["views"]
            if info["model"] == "3drae" and stage == 2:
                views = sorted(views, key=lambda view: view["frame"])
            name = f"{sample['scene']}_{sample['tile']}_{sample['object']}"
            if row["name"] != name or row["cameras"] != [v["camera"] for v in views]:
                raise ValueError(f"Sample or camera order differs from {index} in {path}")
        if split != "val":
            reports.append((row["name"], row["cameras"], report["checkpoint"], report["seed"],
                            report.get("rae"), report.get("sigmas")))
    if reports[0] != reports[1]:
        raise ValueError(f"Test and inference inputs differ in {folder}")


def check(out, root=None):
    info = json.loads((out / "experiment.json").read_text())
    if root is not None:
        from uni3d.multiview.data import manifest_path
        index = manifest_path(root, info["views"], "train")
        if hashlib.sha256(index.read_bytes()).hexdigest() != info["train_sha256"]:
            raise ValueError(f"Training manifest mismatch in {out}")
    if info["model"] == "oneworld":
        return check_ow(out, info, root)
    if info["model"] != "3drae":
        raise ValueError("Expected a 3DRAE experiment")
    with safe_open(out / "stage1/stats.safetensors", framework="pt") as archive:
        samples = int(archive.metadata()["samples"])
        if samples < 2 or not all(torch.isfinite(archive.get_tensor(k)).all() for k in ("mean", "var")):
            raise ValueError("Invalid statistics")
        info["stats_samples"] = samples
    for stage in (1, 2):
        folder = out / f"stage{stage}"
        def load(step):
            path = folder / "checkpoints" / f"step-{step:08d}.pt"
            return torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        first, second = load(1), load(2)
        check_reports(folder, info, stage, 2, root)
        for state in (first, second):
            if "uni3d_data" not in state:  # Legacy V3 checkpoints predate the data contract.
                continue
            data = state["uni3d_data"]
            if any(data[k] != info[k] for k in ("train_sha256", "views", "seed")) or (
                    data["world_size"] != int((folder / "world_size").read_text())):
                raise ValueError(f"Checkpoint data mismatch in {folder}")
        if first["step"] != 1 or second["step"] != 2 or not second["optimizer"]["state"] or not second["scheduler"]:
            raise ValueError("Missing native training state")
        if stage == 1 and not second["discriminator_optimizer"]["state"]:
            raise ValueError("Discriminator was not updated")
        for field in ("model", "ema"):
            if not any(not torch.equal(t, second[field][name]) for name, t in first[field].items()):
                raise ValueError(f"Stage {stage} {field} unchanged")
        result = {"world_size": int((folder / "world_size").read_text())}
        if result["world_size"] < 2:
            raise ValueError("Expected a multi-rank run")
        for split in ("val", "test"):
            metrics = json.loads((folder / f"{split}_2/metrics.json").read_text())
            if not math.isfinite(metrics["psnr"]) or metrics["frames"] != (
                    info["views"] // 2 if stage == 1 else info["views"] - 1):
                raise ValueError("Invalid evaluation results")
            result[split] = metrics["psnr"]
        prediction = np.array(Image.open(folder / "test_2/0.png")).astype(float)
        inference = np.array(Image.open(folder / "infer_test_2/0.png"))
        error = np.abs(np.split(prediction, 3, axis=0)[-1] - inference)
        result["max_pixel_error"] = int(error.max())
        if error.mean() > 0.1:
            raise ValueError("Context-only inference differs from test")
        info[f"stage{stage}"] = result
    return info



def check_ow(out, info, root):
    def read(path):
        return torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    rae = read(out / "stage1/final.pt")
    stats = read(out / "stage1/stats.pt")
    if stats["rae_step"] != rae["step"] or not rae["optimizer"]["state"]:
        raise ValueError("RAE training state and normalization mismatch")
    info["stats_samples"] = stats["samples"]
    for key in ("ref_mean", "ref_std", "target_mean", "target_std"):
        values = stats["by_resolution"]["224x448"][key]
        if values.numel() != 1056 or not torch.isfinite(values).all():
            raise ValueError(f"Invalid OneWorld latent statistics: {key}")
    for stage in range(1, 5):
        folder = out / f"stage{stage}"
        if stage == 1:
            world, step = rae["world_size"], rae["step"]
        else:
            slot, step = (folder / "latest.txt").read_text().split()
            step = int(step)
            checkpoint = folder / "checkpoints" / f"slot{slot}"
            contract = json.loads((checkpoint / "contract.json").read_text())
            world = contract["world_size"]
            if contract["step"] != step or contract["views"] != info["views"] // 2:
                raise ValueError("Wrong native FSDP contract")
            for rank in range(world):
                shard = read(checkpoint / f"rank{rank:05d}.pt")
                if (shard["step"], shard["rank"], shard["world_size"]) != (step, rank, world):
                    raise ValueError("Incorrect rank shard")
                required = {2: ("model", "ema"), 3: ("model", "ema", "decoder"),
                            4: ("model", "fake_score", "decoder_ema")}[stage]
                if not all(shard.get(k) for k in required):
                    raise ValueError("Incomplete FSDP checkpoint")
                if not all(torch.isfinite(t).all() for t in shard["fingerprints"].values()):
                    raise ValueError("Nonfinite FSDP parameters")
            if stage == 3:
                source_slot = checkpoint.name
            if stage == 4:
                progress = json.loads((folder / "progress.json").read_text())
                if (progress["generator_updates"], progress["fake_score_updates"]) != (step // 5, 4 * step // 5):
                    raise ValueError("Distillation progress disagrees with checkpoint")
                if (contract["source_step"] != info["stage3"]["step"] or
                        Path(contract["source_checkpoint"]).name != source_slot):
                    raise ValueError("Distillation source does not match MDF")
                dmd = contract["dmd2"]
                if (dmd["generator_updates"], dmd["fake_score_updates"]) != (step // 5, 4 * step // 5):
                    raise ValueError("Incomplete distillation cycle")
        check_reports(folder, info, stage, step, root)
        result = {"world_size": world, "step": step}
        if world < 2:
            raise ValueError("Expected distributed training")
        for split in ("val", "test"):
            record = json.loads((folder / f"{split}_{step}/metrics.json").read_text())
            if (not math.isfinite(record["psnr"]) or record["frames"] !=
                    (info["views"] // 2 if stage == 1 else info["views"] - 1)):
                raise ValueError(f"Unexpected {split} report for stage {stage}")
            result[split] = record["psnr"]
        test = np.asarray(Image.open(folder / f"test_{step}/0.png")).astype(float)
        pred = np.asarray(Image.open(folder / f"infer_test_{step}/0.png"))
        error = np.abs(np.split(test, 3, axis=0)[-1] - pred)
        if error.mean() > 0.1:
            raise ValueError("Predictions differ between test and inference")
        result["max_pixel_error"] = int(error.max())
        info[f"stage{stage}"] = result
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--root", type=Path, help="Verify the training manifest against this dataset")
    args = parser.parse_args()
    if args.root:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    print(json.dumps([check(folder, args.root) for folder in args.folders], indent=2))
