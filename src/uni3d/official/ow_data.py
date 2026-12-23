"""NVS scenes and native OneWorld training assets."""

import hashlib
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from uni3d import paths
from uni3d.multiview.data import MultiView, manifest_path

WEIGHTS = paths.REPO_ROOTS["oneworld"] / "weights"
RESOLUTIONS = ((224, 448), (448, 448), (252, 448), (336, 448))


def _extract(folder, align):
    from safetensors import safe_open

    folder.mkdir(parents=True, exist_ok=True)
    with safe_open(WEIGHTS / "OneWorld/model.safetensors", framework="pt") as tensors:
        if not (folder / "denorm.pt").exists():
            values = {key: tensors.get_tensor("rae.decoder_denorm_" + key).flatten().clone()
                      for key in ("scale", "bias")}
            torch.save(dict(format="pi3-v19-ln-to-raw-channel-affine-v1",
                            channels=values["scale"].numel(), **values), folder / "denorm.pt")
        if align and not (folder / "align.pt").exists():
            projection = {key: tensors.get_tensor("generator.main_latent_input." + key).clone()
                          for key in ("weight", "bias")}
            out_dim, in_dim = projection["weight"].shape
            torch.save(dict(format="pi3-v19-dc-videogen-input-align-v1",
                            contract=dict(input_channels=in_dim, output_channels=out_dim),
                            input_projection=projection), folder / "align.pt")


class _Samples(Dataset):
    def __init__(self, a, start_step, length, rank, world_size, batch_size):
        if not 0 <= rank < world_size or min(start_step, length) < 0 or batch_size < 1:
            raise ValueError((start_step, length, rank, world_size, batch_size))
        self.data = MultiView(a.root, a.views, "train", 448)
        self.stage, self.seed = a.stage, a.seed
        self.start, self.batch_size = start_step, batch_size
        self.rank, self.world_size = rank, world_size
        self.length = length
        if self.stage == "stats":
            available = len(range(rank, len(self.data), world_size)) - start_step * batch_size
            self.length = min(length, max(available, 0))
        self._epoch = None

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        step = self.start + index // self.batch_size
        position = (self.start * self.batch_size + index) * self.world_size + self.rank
        resolution = 0
        if self.stage == "1":
            # Match MixedMultiResolutionRAESampler on every rank and after resume.
            cycle, slot = divmod(step, len(RESOLUTIONS))
            rng = np.random.default_rng(self.seed + 7000003 + cycle)
            resolution = int(rng.permutation(len(RESOLUTIONS))[slot])
        if self.stage != "stats":
            epoch, slot = divmod(position, len(self.data))
            if self._epoch != epoch:
                self._order = np.random.default_rng(self.seed + epoch).permutation(len(self.data))
                self._epoch = epoch
            position = int(self._order[slot])
        row = self.data[position]
        height, width = RESOLUTIONS[resolution]
        top = (width - height) // 2
        images = row["rgb"][..., top:top + height, :]
        row["K"][:, 1, 2] -= top
        poses = row["c2w"]
        poses[:, :3, 3] -= poses[0, :3, 3].clone()
        return (images, poses.float(), row["K"], row["ids"], 0, resolution, row["name"], "")


def loader(a, start_step, length, rank, world_size, batch_size=1):
    samples = _Samples(a, start_step, length, rank, world_size, batch_size)
    return DataLoader(samples, batch_size=batch_size, num_workers=a.workers,
                      generator=torch.Generator().manual_seed(a.seed + rank))


def _templates(scene):
    name = scene.replace("whu_area", "WHU area ")
    return (f"Multiple views of {name}.",
            f"A sequence of photographs of the same location in {name}, "
            "captured from different camera positions.")


@torch.inference_mode()
def _encode(prompts):
    from oneworld.models.wan.modules.t5 import T5EncoderModel
    from uni3d.multiview.engine import digest

    wan = WEIGHTS / "Wan2.1-T2V-1.3B"
    checkpoint = wan / "models_t5_umt5-xxl-enc-bf16.pth"
    device = torch.device("cpu")
    encoder = T5EncoderModel(text_len=256, dtype=torch.float32, device=device,
                             checkpoint_path=checkpoint, tokenizer_path=wan / "google/umt5-xxl")
    embeddings = encoder(list(prompts), device)
    return [x.bfloat16().contiguous() for x in embeddings], str(checkpoint), digest(checkpoint)


def prepare_assets(a):
    from safetensors.torch import save_file

    folder = a.out / "assets"
    _extract(folder, not a.input_align)
    if a.stage in ("1", "stats"):
        return
    paths.add("oneworld")
    from oneworld.rae.text_condition import TEXT_STORE_FORMAT, WanTextEmbeddingStore

    scenes = {}
    with manifest_path(a.root, a.views, "train").open() as stream:
        for line in stream:
            row = json.loads(line)
            key = f"{row['scene']}_{row['tile']}_{row['object']}"
            scenes[key] = row["scene"]
    manifest = a.text_store or folder / "text.json"
    if not a.text_store and not manifest.exists():
        templates = {scene: _templates(scene) for scene in sorted(set(scenes.values()))}
        prompts = [""] + [text for pair in templates.values() for text in pair]
        values, checkpoint, sha256 = _encode(tuple(prompts))
        save_file({"embeddings": values[0]}, folder / "null.safetensors")
        save_file({"embeddings": torch.cat(values[1:])}, folder / "text.safetensors")
        fields = ["short_caption", "long_caption"]
        offsets, end = {}, 0
        for text, value in zip(prompts[1:], values[1:]):
            offsets[text] = ["text.safetensors", end, end + len(value)]
            end += len(value)
        entries = {key: dict(zip(fields, (offsets[t] for t in templates[scene])))
                   for key, scene in scenes.items()}
        source = json.dumps([templates, scenes], sort_keys=True).encode()
        metadata = dict(format=TEXT_STORE_FORMAT, embedding_dim=4096, max_length=256,
                        caption_fields=fields, training_mix=dict.fromkeys(fields, 0.5),
                        caption_sha256=hashlib.sha256(source).hexdigest(), templates=templates,
                        t5_checkpoint=checkpoint, t5_sha256=sha256, total_scenes=len(entries),
                        null_embedding="null.safetensors", entries=entries)
        manifest.write_text(json.dumps(metadata))
    store = WanTextEmbeddingStore(manifest)
    store.require_keys(scenes)
    store.null_embedding()
