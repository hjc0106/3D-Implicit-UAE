import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from uni3d.multiview.engine import order, prepare, restore, save, train_state


class EngineTest(unittest.TestCase):
    def test_resume_order(self):
        full = list(order(5, 0, 13, 42))
        self.assertEqual(sorted(full[:5]), list(range(5)))
        for step in range(14):
            self.assertEqual(list(order(5, step, 13, 42)), full[step:])

    def test_flow_intrinsics(self):
        rgb = torch.rand(1, 1, 3, 448, 448)
        K = torch.eye(3).repeat(1, 8, 1, 1)
        K[..., :2, 2] = 224
        batch = prepare(dict(rgb=rgb, K=K), SimpleNamespace(model="oneworld", stage=2), "cpu")
        torch.testing.assert_close(batch["rgb"], rgb[..., 112:336, :])
        self.assertTrue((batch["K"][..., 1, 2] == 112).all())
        self.assertTrue((batch["K"][..., 0, 2] == 224).all())

    def test_resume_update(self):
        model = torch.nn.Linear(2, 1)
        model.bias.requires_grad_(False)
        model.register_buffer("scale", torch.ones(1))
        opt = torch.optim.AdamW([model.weight])
        def step():
            opt.zero_grad()
            model(torch.ones(1, 2)).sum().backward()
            opt.step()
        step()
        self.assertEqual(set(train_state(model)), {"weight", "scale"})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "last.pt"
            save(path, SimpleNamespace(model=model), opt, {}, 1, None)
            step()
            expected = model.weight.detach().clone()
            model.scale.zero_()
            saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            restore(model, saved["model"])
            opt.load_state_dict(saved["optimizer"])
            step()
            torch.testing.assert_close(model.weight, expected, rtol=0, atol=0)
            self.assertEqual(model.scale.item(), 1)
            with self.assertRaises(ValueError):
                restore(model, {})
