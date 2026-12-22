"""Inspect native distributed acceptance runs without loading GPU state."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open


def check(out):
    info = json.loads((out / "experiment.json").read_text())
    if info["model"] == "oneworld":
        return check_ow(out, info)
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
        if second["step"] != 2 or not second["optimizer"]["state"] or not second["scheduler"]:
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



def check_ow(out, info):
    def read(path):
        return torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    rae = read(out / "stage1/final.pt")
    stats = read(out / "stage1/stats.pt")
    if stats["rae_step"] != rae["step"] or not rae["optimizer"]["state"]:
        raise ValueError("RAE training state and normalization mismatch")
    info["stats_samples"] = stats["samples"]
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
            if stage == 4:
                dmd = contract["dmd2"]
                if (dmd["generator_updates"], dmd["fake_score_updates"]) != (step // 5, 4 * step // 5):
                    raise ValueError("Incomplete distillation cycle")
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
    print(json.dumps([check(Path(folder)) for folder in sys.argv[1:]], indent=2))
