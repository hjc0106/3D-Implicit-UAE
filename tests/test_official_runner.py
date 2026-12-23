import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from uni3d import paths
from uni3d.official.__main__ import parse
from uni3d.official.oneworld import latest, native_module


class OfficialTest(unittest.TestCase):
    def test_cli(self):
        common = ["--out", "unused", "--views", "8"]
        for prefix in (["3drae", "train", "--stage", "3"],
                       ["oneworld", "train", "--stage", "2", "--gpus", "3"],
                       ["oneworld", "train", "--stage", "4", "--steps", "4"],
                       ["3drae", "stats", "--stage", "1"]):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                parse(prefix + common)

    def test_slot(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            slot = folder / "checkpoints/slotresume"
            slot.mkdir(parents=True)
            (folder / "latest.txt").write_text("resume 5")
            (slot / "contract.json").write_text(json.dumps({"step": 5}))
            self.assertEqual(latest(folder), (slot, 5))
            (folder / "latest.txt").write_text("resume 10")
            with self.assertRaises(ValueError):
                latest(folder)

    @unittest.skipUnless((paths.REPO_ROOTS["oneworld"] / "train/train_dit.py").exists(), "requires OneWorld")
    def test_native_contract(self):
        for v in (4, 8):
            with tempfile.TemporaryDirectory() as tmp:
                manifest = Path(tmp) / ("subsets/mv8_train.jsonl" if v == 4 else "subsets/mv16/train.jsonl")
                manifest.parent.mkdir(parents=True)
                manifest.touch()
                args = SimpleNamespace(root=Path(tmp), views=2*v, seed=42, pretrained=False)
                dit = native_module(args, "train_dit")
                with patch.dict(sys.modules, {"train_dit": dit}):
                    distill = native_module(args, "train_distill", 7)
            self.assertEqual(dit.dataset_version, 3 if v == 4 else 4)
            self.assertEqual((dit.VIEWS, distill.VIEWS, distill.SOURCE_STEP), (v, v, 7))
            self.assertEqual(distill.completed_update_counts(5), (1, 4))
            images = torch.rand(1, v, 3, 8, 8)
            cameras = torch.eye(4).expand(1, 2*v, -1, -1).clone()
            cameras[0, :, 0, 3] = torch.arange(2*v)
            K = torch.eye(3).expand(1, 2*v, -1, -1)
            def canonical(poses, reference_index, scale_view_count, strict):
                self.assertEqual(scale_view_count, v)
                return SimpleNamespace(c2w=poses)
            slots = torch.zeros(1, dtype=torch.long)
            batch = dit.prepare_camera_batch(images, cameras, K[:, :v], slots, canonical)
            torch.testing.assert_close(batch[1], cameras[:, :v])
            dmd = distill.prepare_dmd_camera_batch(images, cameras, K, slots, canonical)
            torch.testing.assert_close(dmd[3], cameras[:, v:])
