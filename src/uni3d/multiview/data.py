"""Read the V3 and V4 manifests without depending on the producing repository."""

import json
import stat
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

SOURCE_SIZES = {
    "matrixcity": (1920, 1080),
    "rubble": (4591, 3436),
    "sciart": (4864, 3648),
    "whu_omvs": (768, 384),
}
SPLITS = ("train", "val", "test")


def manifest_path(root, views, split):
    subsets = Path(root) / "subsets"
    nested = subsets / f"mv{views}"
    if nested.is_dir():
        return nested / f"{split}.jsonl"
    return subsets / f"mv{views}_{split}.jsonl"


def _image(root, filename):
    path = Path(filename)
    if path.parts[:2] == ("data", "nvs_dataset_v3"):
        path = path.relative_to("data/nvs_dataset_v3")
    pools = (("subsets", "mv8", "images"), ("subsets", "mv16", "images"))
    if ".." in path.parts or (path.parts[:1] != ("images",) and path.parts[:3] not in pools):
        raise ValueError(f"Invalid image path {filename}")
    return root / path


class MultiView(Dataset):
    """Preserve manifest order. Input images are already cropped to 512 square."""

    def __init__(
        self, root: Path, views: int, split: str, size: int, *,
        chronological: bool = False, context_only: bool = False,
    ):
        if views not in (8, 16) or split not in SPLITS or size <= 0:
            raise ValueError((views, split, size))
        self.root = Path(root)
        self.chronological = chronological
        context = 1 if chronological else views // 2
        self.rgb_count = context if context_only else views
        self.views, self.split, self.size = views, split, size
        self.index = manifest_path(self.root, views, split)
        # Keep only byte offsets in memory, including in spawned loader workers.
        self.offsets = []
        with self.index.open("rb") as stream:
            while True:
                offset = stream.tell()
                if not stream.readline():
                    break
                self.offsets.append(offset)
        if not self.offsets:
            raise ValueError(f"Empty manifest {self.index}")

    def __len__(self):
        return len(self.offsets)

    def _row(self, line):
        row = json.loads(line)
        frames = row["views"]
        if row["split"] != self.split or len(frames) != self.views:
            raise ValueError(f"Wrong split or view count in {self.index}")
        expected = dict(num_views=self.views, num_references=self.views // 2,
                        num_targets=self.views // 2, coordinate_system="opencv", meters_per_unit=1)
        if any(row.get(key, value) != value for key, value in expected.items()):
            raise ValueError(f"Unsupported view layout or camera convention in {self.index}")
        if len({v["camera"] for v in frames}) != self.views:
            raise ValueError(f"Repeated camera in {self.index}")
        if len({v["frame"] for v in frames}) != self.views:
            raise ValueError(f"Invalid frame ordering in {self.index}")
        return row

    def __getitem__(self, i):
        with self.index.open("rb") as stream:
            stream.seek(self.offsets[i])
            row = self._row(stream.readline())
        frames = row["views"]
        if self.chronological:
            frames = sorted(frames, key=lambda view: view["frame"])
        images = []
        for view in frames[:self.rgb_count]:
            with Image.open(_image(self.root, view["image"])) as im:
                if im.size != (512, 512):
                    raise ValueError(f"Expected a 512 square crop at {im.filename}")
                resized = im.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
                images.append(np.asarray(resized))
        rgb = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
        K = torch.tensor([v["K"] for v in frames], dtype=torch.float32)
        scale = self.size / 512
        K[:, :2] *= scale
        K[:, :2, 2] += (scale - 1) / 2  # Resize about pixel centers.
        sample = {
            "rgb": rgb.float().div_(255),
            "K": K,
            "c2w": torch.tensor([v["c2w"] for v in frames], dtype=torch.float64),
            "ids": torch.tensor([v["camera"] for v in frames], dtype=torch.int64),
            "name": f"{row['scene']}_{row['tile']}_{row['object']}",
        }
        if self.chronological:
            # Match Stage 1's pose normalization even after temporal sorting.
            reference = row["views"][:self.views // 2]
            sample["ray_reference"] = torch.tensor([v["c2w"] for v in reference], dtype=torch.float64)
        return sample


def _geometry(row):
    frames = row["views"]
    k, c, w = (np.asarray([v[key] for v in frames], dtype=np.float64)
               for key in ("K", "c2w", "w2c"))
    n = len(frames)
    r = c[:, :3, :3]
    if not (
        k.shape == (n, 3, 3) and c.shape == w.shape == (n, 4, 4)
        and all(np.isfinite(a).all() for a in (k, c, w))
        and (k[:, (0, 1), (0, 1)] > 0).all()
        and np.allclose(k[:, 2], [0, 0, 1])
        and np.allclose(c[:, 3], [0, 0, 0, 1])
        and np.allclose(c @ w, np.eye(4), atol=1e-3)
        and np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=3e-4)
        and (np.linalg.det(r) > 0).all()
    ):
        raise ValueError("Invalid camera geometry")
    if row["scene"].startswith("whu_area"):
        if len(np.unique(c[:, :3, 3], axis=0)) != n:
            raise ValueError("Shared optical center")
        if not 0.2 <= row["min_overlap"] <= 1:
            raise ValueError("Invalid overlap")
        pixels = (k @ (w @ np.r_[row["center"], 1])[:, :3, None])[:, :, 0]
        depth = pixels[:, 2:]
        xy = pixels[:, :2]
        if not ((depth > 0) & (xy >= 0) & (xy < 512 * depth)).all():
            raise ValueError("Projected anchor outside crop")


def audit(root: Path) -> dict:
    """Check every manifest row and image path, decoding one sample per split and view count."""
    owners, counts = {}, {}
    for n in (8, 16):
        for split in SPLITS:
            data = MultiView(root, n, split, 224)
            counts[f"mv{n}_{split}"] = len(data)
            with data.index.open("rb") as stream:
                for line_no, line in enumerate(stream, 1):
                    try:
                        row = data._row(line)
                        keys = [("tile", row["tile"])]
                        source = row.get("dataset", row["scene"])
                        if source.startswith("whu_area"):
                            source = "whu_omvs"
                        for v in row["views"]:
                            path = _image(data.root, v["image"])
                            info = path.stat()
                            if not stat.S_ISREG(info.st_mode):
                                raise FileNotFoundError(path)
                            keys.append(("camera", v["camera"]))
                            # MV-16 and MV-8 can alias the same file through a directory symlink.
                            if owners.setdefault(("image", info.st_dev, info.st_ino), split) != split:
                                raise ValueError(f"Split leakage {path}")
                            if "original" in v:
                                keys.append(("original", v["original"]))
                            if "crop" in v:
                                x, y, side = v["crop"]
                                width, height = SOURCE_SIZES.get(source, (768, 384))
                                if min(x, y) < 0 or side <= 0 or x + side > width or y + side > height:
                                    raise ValueError("Crop out of bounds")
                        for kind, value in keys:
                            key = (row["scene"], kind, value)
                            if owners.setdefault(key, split) != split:
                                raise ValueError(f"Split leakage {key}")
                        _geometry(row)
                    except (KeyError, TypeError, ValueError, IndexError) as error:
                        raise ValueError(f"{data.index}:{line_no} {error}") from error
            data[0]
    return counts
