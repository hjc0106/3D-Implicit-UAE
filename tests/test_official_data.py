import os
from pathlib import Path
import unittest

import torch

from uni3d import paths
from uni3d.multiview.data import MultiView
from uni3d.official.data import _Shard, build_loader


class ShardTest(unittest.TestCase):
    def shard(self, rank=0, stats=False, start=0):
        return _Shard({}, 11, rank, 3, 42, stats, start)

    def test_partition(self):
        for stats, count in ((True, 11), (False, 9)):
            indices = [i for rank in range(3) for i, _ in self.shard(rank, stats)]
            self.assertEqual(len(indices), count)
            self.assertEqual(len(set(indices)), count)
            if stats:
                self.assertEqual(sorted(indices), list(range(11)))

    def test_resume_at_and_between_epoch_boundaries(self):
        for rank in range(3):
            sampler = self.shard(rank)
            stream = []
            for epoch in range(4):
                sampler.set_epoch(epoch)
                stream.extend(sampler)
            for start in (0, 1, 3, 7):
                restored = self.shard(rank, start=start)
                epoch = max(0, start - 1) // 3
                restored.set_epoch(epoch)
                remaining = list(restored)
                self.assertEqual(len(remaining), 3 - start % 3)
                restored.set_epoch(epoch + 1)
                remaining.extend(restored)
                self.assertEqual(remaining, stream[start:start + len(remaining)])


ROOT = Path(os.environ.get("UNI3D_TEST_ROOT", paths.CODES / "matrixcity-gs-standard/data/nvs_dataset_v3"))


@unittest.skipUnless(ROOT.is_dir() and paths.REPO_ROOTS["3drae"].is_dir(), "requires NVS data and 3DRAE")
class RealBatchTest(unittest.TestCase):
    def loader(self, stage, views=8, start=0):
        return build_loader({}, 0, 3, 17, 0, root=ROOT, views=views, stage=stage, start_step=start)[0]

    def test_training(self):
        state = torch.get_rng_state()
        iterator = iter(self.loader("1"))
        first = next(iterator)
        self.assertEqual(first["images"].shape, (1, 4, 3, 224, 224))
        self.assertEqual(first["target_rays"].shape, (1, 4, 224, 224, 6))
        self.assertEqual(first["visible_ids"].tolist(), [[0, 1, 2, 3]])
        second = next(iterator)
        resumed = next(iter(self.loader("1", start=1)))
        self.assertEqual(second["scene_name"], resumed["scene_name"])
        self.assertTrue(torch.equal(second["rays"], resumed["rays"]))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

        full = next(iter(self.loader("2")))
        self.assertEqual(full["visible_ids"].tolist(), [[0]])
        ids = torch.cat([first["frame_ids"], first["target_frame_ids"]], dim=1)
        order = [ids[0].tolist().index(i) for i in full["frame_ids"][0].tolist()]
        for key in ("images", "rays"):
            joined = torch.cat([first[key], first["target_" + key]], dim=1)
            torch.testing.assert_close(joined[:, order], full[key])

    def test_statistics(self):
        sample = next(iter(self.loader("stats", 16)))
        self.assertEqual(sample["visible_ids"].tolist(), [list(range(16))])
        expected = MultiView(ROOT, 16, "train", 224, chronological=True)[0]
        torch.testing.assert_close(sample["images"][0], expected["rgb"])
        self.assertTrue(torch.isfinite(sample["rays"]).all())
