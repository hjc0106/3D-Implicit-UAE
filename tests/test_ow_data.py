import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from uni3d import paths
from uni3d.multiview.data import MultiView
from uni3d.official.ow_data import RESOLUTIONS, WEIGHTS, loader, prepare_assets

ROOT = Path(os.environ.get("UNI3D_TEST_ROOT", paths.CODES / "matrixcity-gs-standard/data/nvs_dataset_v3"))


@unittest.skipUnless(ROOT.is_dir(), "requires NVS data")
class NativeLoaderTest(unittest.TestCase):
    def args(self, stage, views=8):
        return SimpleNamespace(root=ROOT, stage=stage, views=views, seed=42, workers=0,
                               text_store=None, input_align=None)

    def test_schedule(self):
        a = self.args("1")
        ranks = [loader(a, 0, 4, rank, 2) for rank in range(2)]
        shapes, keys = [], []
        for left, right in zip(*ranks):
            self.assertEqual(len(left), 8)
            self.assertEqual(left[0].shape, right[0].shape)
            self.assertEqual(left[0].shape[-2:], RESOLUTIONS[left[5].item()])
            self.assertNotEqual(left[6], right[6])
            shapes.append(tuple(left[0].shape[-2:]))
            keys.append(left[6])
        self.assertCountEqual(shapes, RESOLUTIONS)
        resumed = next(iter(loader(a, 3, 1, 0, 2)))
        self.assertEqual(resumed[6], keys[-1])
        self.assertEqual(resumed[0].shape[-2:], shapes[-1])

    def test_stats(self):
        a = self.args("stats", 16)
        data = MultiView(a.root, a.views, "train", 448)
        ranks = [loader(a, 0, len(data), rank, 3, 2) for rank in range(3)]
        self.assertEqual(sum(len(r.dataset) for r in ranks), len(data))
        images, poses, k, ids, _, _, keys, _ = next(iter(ranks[1]))
        self.assertEqual(images.shape, (2, 16, 3, 224, 448))
        for i, index in enumerate((1, 4)):
            row = data[index]
            self.assertEqual(keys[i], row["name"])
            torch.testing.assert_close(row["ids"], ids[i])
            torch.testing.assert_close(row["rgb"][..., 112:336, :], images[i])
            row["K"][:, 1, 2] -= 112
            torch.testing.assert_close(row["K"], k[i])
            origin = row["c2w"][0, :3, 3].clone()
            torch.testing.assert_close((row["c2w"][:, :3, 3] - origin).float(), poses[i, :, :3, 3])

    @unittest.skipUnless((WEIGHTS / "OneWorld/model.safetensors").exists(), "requires OneWorld")
    def test_store(self):
        a = self.args("2")
        paths.add("oneworld")
        from oneworld.rae.text_condition import WanTextEmbeddingStore

        def encode(prompts):
            return [torch.full((i + 1, 4096), float(i)) for i in range(len(prompts))], "test", "test"

        with tempfile.TemporaryDirectory() as tmp, patch("uni3d.official.ow_data._encode", encode):
            a.out = Path(tmp)
            prepare_assets(a)
            folder = a.out / "assets"
            store = WanTextEmbeddingStore(folder / "text.json")
            key = next(iter(loader(a, 0, 1, 0, 1)))[6][0]
            _, lens = store.load_batch([key] * 3, ["short_caption", "long_caption", "short_caption"],
                                       [True, True, False])
            self.assertEqual(lens[1], lens[0] + 1)
            self.assertEqual(lens[2], 1)
            denorm = torch.load(folder / "denorm.pt", weights_only=True)
            self.assertTrue((denorm["scale"] > 0).all())
            align = torch.load(folder / "align.pt", weights_only=True)
            self.assertEqual(align["input_projection"]["weight"].shape, (1536, 1056))
