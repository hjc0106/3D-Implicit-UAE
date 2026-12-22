"""Check one verify_mv.sh run or a complete two-model acceptance matrix."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def check(folder):
    config = json.loads((folder / "config.json").read_text())
    steps = [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
    if [row["step"] for row in steps] != [1, 2] or not (folder / "last.pt").is_file():
        raise ValueError(f"{folder}: expected two updates and last.pt")
    for row in steps:
        if not math.isfinite(row["loss"]) or not 0 < row["grad"] < math.inf:
            raise ValueError(f"{folder}: invalid optimizer step")
    n = config["views"]
    targets = n - (1 if config["stage"] == 2 else n // 2)
    result = dict(model=config["model"], stage=config["stage"], views=n,
                  loss=steps[-1]["loss"], targets=targets)
    for split in ("val", "test", "infer_test"):
        path = folder / f"{split}_2"
        data = json.loads((path / "metrics.json").read_text())
        if data["step"] != 2 or data["sequences"] != 1 or any(
            data[k] != config[k] for k in ("model", "stage", "views")
        ):
            raise ValueError(f"{path}: configuration mismatch")
        with Image.open(path / "0.png") as image:
            pixels = np.asarray(image)
        if split == "infer_test":
            if data["records"][0]["cameras"] != cameras or pixels.shape != prediction.shape:
                raise ValueError(f"{path}: camera or output shape mismatch")
            error = np.abs(prediction.astype(np.int16) - pixels)
            result.update(max_pixel_error=int(error.max()), mean_pixel_error=float(error.mean()))
            if error.mean() > 0.1:
                raise ValueError(f"{path}: test and context-only inference disagree: {error.mean()}")
        else:
            if data["frames"] != targets or not math.isfinite(data["psnr"]):
                raise ValueError(f"{path}: invalid metrics")
            result[split + "_psnr"] = data["psnr"]
            cameras = data["records"][0]["cameras"]
            prediction = np.split(pixels, 3, axis=0)[-1]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    folders = [root] if (root / "config.json").exists() else [
        root / model / f"stage{stage}" / f"mv{views}"
        for model in ("3drae", "oneworld") for stage in (1, 2) for views in (8, 16)
    ]
    print(json.dumps([check(folder) for folder in folders], indent=2))
