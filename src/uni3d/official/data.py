"""NVS batches for the released 3DRAE training and latent statistics scripts."""

import torch
from torch.utils.data import DataLoader, Sampler, default_collate

from uni3d import paths
from uni3d.multiview.data import MultiView
from uni3d.multiview.threedrae import camera_rays


class _Scenes(MultiView):
    def __init__(self, root, views, stage):
        super().__init__(root, views, "train", 224, chronological=stage != "1")
        self.stage = stage

    def __getitem__(self, key):
        index, seed = key
        batch = default_collate([super().__getitem__(index)])
        # Reproduce augmentation independently of worker scheduling and avoid
        # advancing the model RNG when loading on the training process.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            rays = camera_rays(batch, training=self.stage != "stats")
        visible = {"1": self.views // 2, "2": 1, "stats": self.views}[self.stage]
        result = dict(scene_name=batch["name"], visible_ids=torch.arange(visible)[None])
        for name, tensor in (("images", batch["rgb"]), ("rays", rays), ("frame_ids", batch["ids"])):
            if self.stage == "1":
                result["target_" + name] = tensor[:, visible:]
                tensor = tensor[:, :visible]
            result[name] = tensor
        return result


class _Shard(Sampler):
    """One scene per rank per step. Only synchronized training drops the tail."""

    def __init__(self, config, size, rank, world_size, seed, stats, start_step):
        if not 0 <= rank < world_size <= size or start_step < 0:
            raise ValueError((size, rank, world_size, start_step))
        self.config = config  # Stage 1 updates ScanNet token limits at GAN startup.
        self.size, self.rank, self.world_size = size, rank, world_size
        self.seed, self.stats = seed, stats
        self.steps = len(range(rank, size, world_size)) if stats else size // world_size
        self.epoch, self.offset = divmod(start_step, self.steps)
        self._reported_epoch = None

    def set_epoch(self, epoch):
        # At an exact boundary the official checkpoint still reports the
        # previous epoch. Anchor the first call to the consumed microbatch count.
        if self._reported_epoch is None:
            self._reported_epoch = epoch if self.epoch or self.offset else 0
        if epoch != self._reported_epoch:
            self.epoch += epoch - self._reported_epoch
            self.offset = 0
            self._reported_epoch = epoch

    def __len__(self):
        return self.steps - self.offset

    def __iter__(self):
        if self.stats:
            order = range(self.size)
        else:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(self.size, generator=generator).tolist()
        for step in range(self.offset, self.steps):
            index = order[step * self.world_size + self.rank]
            yield index, self.seed + self.epoch * self.size + index


def build_loader(config, rank, world_size, seed, workers, *, root, views, stage, start_step=0):
    if stage not in ("1", "2", "stats"):
        raise ValueError(stage)
    paths.add("3drae")
    dataset = _Scenes(root, views, stage)
    sampler = _Shard(config, len(dataset), rank, world_size, seed, stage == "stats", start_step)
    loader = DataLoader(
        dataset, sampler=sampler, batch_size=None, num_workers=workers,
        generator=torch.Generator().manual_seed(seed + rank),
    )
    return loader, sampler
