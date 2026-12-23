import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from uni3d.multiview.data import MultiView, audit


class MultiViewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "subsets").mkdir()
        (self.root / "images").mkdir()
        for i, split in enumerate(("train", "val", "test")):
            Image.new("RGB", (512, 512), (255, 0, 51)).save(self.root / "images" / f"{split}.png")
            frames = []
            for j in range(16):
                pose = torch.eye(4, dtype=torch.float64)
                pose[0, 3] = j + 0.000000001
                frames.append(dict(
                    frame=15 - j, camera=100 * i + 15 - j, original=f"{split}/{j}",
                    image=f"data/nvs_dataset_v3/images/{split}.png",
                    K=[[10, 0, 255.5], [0, 10, 255.5], [0, 0, 1]],
                    c2w=pose.tolist(), w2c=torch.linalg.inv(pose).tolist(), crop=[0, 0, 384],
                ))
            for n in (8, 16):
                row = dict(scene="whu_area1", tile=split, object=1, split=split,
                           center=[0, 0, 10], min_overlap=0.5, views=frames[:n])
                index = self.root / "subsets" / f"mv{n}_{split}.jsonl"
                index.write_text(json.dumps(row) + "\n")

    def test_load(self):
        sample = MultiView(self.root, 8, "train", 128)[0]
        self.assertEqual(sample["name"], "whu_area1_train_1")
        self.assertEqual(sample["rgb"].shape, (8, 3, 128, 128))
        torch.testing.assert_close(sample["rgb"][0, :, 0, 0], torch.tensor([1., 0., 0.2]))
        torch.testing.assert_close(sample["ids"], torch.arange(15, 7, -1))
        torch.testing.assert_close(sample["K"][0], torch.tensor([
            [2.5, 0., 63.5], [0., 2.5, 63.5], [0., 0., 1.],
        ]))
        self.assertEqual(sample["c2w"].dtype, torch.float64)
        self.assertEqual(sample["c2w"][1, 0, 3].item(), 1.000000001)

    def test_audit(self):
        self.assertEqual(sum(audit(self.root).values()), 6)

    def test_cross_manifest_leakage(self):
        index = self.root / "subsets/mv16_train.jsonl"
        row = json.loads(index.read_text())
        row["views"][-1]["original"] = "test/0"
        index.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "Split leakage"):
            audit(self.root)

    def test_bad_pose(self):
        index = self.root / "subsets/mv8_train.jsonl"
        row = json.loads(index.read_text())
        row["views"][0]["w2c"][0][3] = 5
        index.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "Invalid camera"):
            audit(self.root)

    def test_inference_never_opens_target_images(self):
        index = self.root / "subsets/mv8_test.jsonl"
        for chronological in (False, True):
            row = json.loads(index.read_text())
            for i, view in enumerate(row["views"]):
                context = i == 7 if chronological else i < 4
                view["image"] = "images/test.png" if context else "images/missing.png"
            index.write_text(json.dumps(row))
            data = MultiView(self.root, 8, "test", 32, chronological=chronological, context_only=True)
            sample = data[0]
            self.assertEqual(len(sample["rgb"]), 1 if chronological else 4)
            self.assertEqual(len(sample["c2w"]), 8)
            self.assertEqual(len(sample["K"]), 8)
            ids = torch.arange(208, 216)
            torch.testing.assert_close(sample["ids"], ids if chronological else ids.flip(0))

    def test_chronological_preserves_ray_reference(self):
        for n in (8, 16):
            original = MultiView(self.root, n, "val", 32)[0]
            self.assertNotIn("ray_reference", original)
            for context_only in (True, False):
                sample = MultiView(self.root, n, "val", 32, chronological=True,
                                   context_only=context_only)[0]
                torch.testing.assert_close(sample["c2w"], original["c2w"].flip(0))
                torch.testing.assert_close(sample["ray_reference"], original["c2w"][:n // 2],
                                           atol=0, rtol=0)

    def make_v4(self):
        subsets = self.root / "subsets"
        for n in (8, 16):
            folder = subsets / f"mv{n}"
            folder.mkdir()
            if n == 8:
                (self.root / "images").rename(folder / "images")
            else:
                (folder / "images").symlink_to("../mv8/images", target_is_directory=True)
            for split in ("train", "val", "test"):
                old = subsets / f"mv{n}_{split}.jsonl"
                row = json.loads(old.read_text())
                row.update(scene="matrixcity", dataset="matrixcity", num_views=n,
                           num_references=n // 2, num_targets=n // 2,
                           coordinate_system="opencv", meters_per_unit=1)
                for view in row["views"]:
                    view.update(image=f"subsets/mv{n}/images/{split}.png", crop=[1105, 332, 479])
                (folder / f"{split}.jsonl").write_text(json.dumps(row))
                old.unlink()

    def test_v4_shared_pool(self):
        self.make_v4()
        self.assertEqual(audit(self.root), {
            f"mv{n}_{split}": 1 for n in (8, 16) for split in ("train", "val", "test")
        })
        index = self.root / "subsets/mv16/test.jsonl"
        index.write_text(index.read_text().replace("images/test.png", "images/train.png"))
        with self.assertRaisesRegex(ValueError, "Split leakage"):
            audit(self.root)

    def test_v4_validation(self):
        self.make_v4()
        index = self.root / "subsets/mv8/train.jsonl"
        original = json.loads(index.read_text())
        for key, value in (("coordinate_system", "opengl"), ("meters_per_unit", 100),
                           ("num_references", 1)):
            index.write_text(json.dumps(dict(original, **{key: value})))
            with self.assertRaisesRegex(ValueError, "Unsupported view layout"):
                audit(self.root)
        original["views"][0]["crop"] = [1800, 0, 200]
        index.write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError, "Crop out of bounds"):
            audit(self.root)
        original["views"][0]["image"] = "subsets/mv8/images/../train.png"
        index.write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError, "Invalid image path"):
            MultiView(self.root, 8, "train", 32)[0]
