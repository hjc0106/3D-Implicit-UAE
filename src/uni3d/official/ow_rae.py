"""OneWorld v19 RAE training, latent statistics and held-out rendering."""

import inspect
import os
import sys
from copy import copy
from unittest.mock import patch

import torch
import torch.distributed as dist

from uni3d import paths
from uni3d.multiview.data import manifest_path
from uni3d.multiview import engine, oneworld
from .ow_data import WEIGHTS, loader


def _imports():
    paths.add("oneworld")
    paths.add_pkg("vggt")


def _main(upstream, a, options, local_lpips):
    """Keep the release's optimizer, DDP loop, losses and checkpoint format."""
    source = inspect.getsource(upstream.main)

    def replace(old, new, count=1):
        nonlocal source
        if source.count(old) != count:
            raise RuntimeError(f"Unexpected OneWorld train_rae.py near {old!r}")
        source = source.replace(old, new)

    replace("    from cut3r_data.datasets.realestate10k_torch import RE10K_Torch_Multi", "")
    replace("    from oneworld.losses import LPIPS", "")
    replace("    from oneworld.rae.nvs_refined import MixedMultiResolutionRAESampler, NVSRefined", "")
    first = source.index("    re10k_dataset = ")
    last = source.index("    step = start_step", first)
    source = source[:first] + """    if remaining_steps <= 0:
        raise ValueError("--steps must exceed the checkpoint step")
    loader = v3_loader(experiment, start_step, (remaining_steps + reserve_steps) * args.batch_size,
                       rank, world_size, batch_size=args.batch_size)
""" + source[last:]
    replace("scale_view_count=16", "scale_view_count=experiment.views")
    replace("[:, :8]", "[:, :args.v3_context_views]", 3)
    replace("[:, 8:]", "[:, args.v3_context_views:]", 3)
    if a.pretrained:
        first = source.index("    model = RAE(")
        last = source.index("    denorm = ", first)
        source = source[:first] + """    from oneworld.rae.checkpoint import load_rae_model
    model, _ = load_rae_model(pi3x, str(release), device)
    model.appearance_identity = False
""" + source[last:]
    replace('    if main_process:\n        save_checkpoint(output_dir / "final.pt"',
            '    if step != args.steps:\n        raise RuntimeError("RAE loader exhausted before requested step")\n'
            '    if main_process:\n        save_checkpoint(output_dir / "final.pt"')
    namespace = dict(vars(upstream), parse_args=lambda: options, LPIPS=local_lpips,
                     experiment=a, v3_loader=loader, release=WEIGHTS / "OneWorld/rae.json")
    exec(compile(source, "<OneWorld train_rae.main adapted for NVS>", "exec"), namespace)
    return namespace["main"]


def train(a):
    _imports()
    from train import train_rae
    from .native import local_lpips

    if a.resume and not a.resume.is_file():
        raise FileNotFoundError(a.resume)
    argv = [
        "train_rae.py", "--data-root", str(a.root), "--re10k-root", str(a.root),
        "--pi3", str(WEIGHTS / "Pi3X"), "--out", str(a.out / "stage1"),
        "--decoder-denorm-stats", str(a.out / "assets/denorm.pt"),
        "--seed", str(a.seed), "--workers", str(a.workers), "--batch-size", "1",
        "--resume", str(a.resume or ""), "--log-every", "1",
    ]
    if a.steps:
        argv.extend(["--steps", str(a.steps)])
    if a.save_every:
        argv.extend(["--checkpoint-every", str(a.save_every)])
    with patch.object(sys, "argv", argv):
        options = train_rae.parse_args()
    # The native contract advertises model capacity (8+8) to both v19 readers.
    options.v3_context_views = options.v3_heldout_views = a.views // 2
    options.v3_train_sha256 = engine.digest(manifest_path(a.root, a.views, "train"))
    if a.resume:
        previous = torch.load(a.resume, map_location="meta", mmap=True, weights_only=True)
        for key in ("v3_context_views", "v3_train_sha256", "seed", "batch_size"):
            if previous["args"].get(key) != vars(options)[key]:
                raise ValueError(f"RAE checkpoint mismatch for {key}")
        if previous["world_size"] != int(os.environ.get("WORLD_SIZE", "1")):
            raise ValueError("Resume RAE training with the same world size")
    _main(train_rae, a, options, local_lpips)()


def _statistics(moments, views, step):
    values = {}
    for prefix, (total, squared, counts) in zip(("target", "ref"), moments):
        if not bool((counts > 0).all()):
            raise ValueError("No latent samples collected")
        mean = total / counts
        std = (squared / counts - mean.square()).clamp_min(0).sqrt()
        if not bool(torch.isfinite(mean).all() and torch.isfinite(std).all()):
            raise ValueError("Non-finite OneWorld latent statistics")
        values[prefix + "_mean"] = mean.float().cpu()
        values[prefix + "_std"] = std.float().cpu()
    contract = dict(
        name="v19_ln_z18_concat_ln_rgb32", rae_contract_version=19,
        channels=1056, geometry_channels=1024, appearance_channels=32,
        boundary_block_zero_based=17, resolutions_hw=[[224, 448]],
        target_views=views, reference_views=1,
        camera=f"pi3_native_ref0_context{views}_mean_baseline_scale;heldout_NVS_poses_excluded",
    )
    return dict(format="pi3-v19-separate-ln-channel-stats-v1", rae_step=step,
                latent_contract=contract, by_resolution={"224x448": values},
                samples=int(moments[1, 2, 0].item()) // (16 * 32))


@torch.no_grad()
def stats(a):
    _imports()
    from pi3.models.pi3x import Pi3X
    from oneworld.rae.camera import canonicalize_pi3_cameras
    from oneworld.rae.checkpoint import load_latent_encoder
    from oneworld.rae.model import RAELatentEncoder

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    device = torch.device("cuda", torch.cuda.current_device())
    folder = a.out / "stage1"
    views = a.views // 2
    pi3x = Pi3X.from_pretrained(str(WEIGHTS / "Pi3X")).to(device).eval()
    encoder = RAELatentEncoder(pi3x, max_views=8).to(device).eval().requires_grad_(False)
    info = load_latent_encoder(encoder, str(folder / "final.pt"))
    moments = torch.zeros(2, 3, 1056, dtype=torch.float64, device=device)
    for batch in loader(a, 0, a.steps or sys.maxsize, rank, world):
        images, cameras, intrinsics = (x[:, :views].to(device) for x in batch[:3])
        poses = canonicalize_pi3_cameras(cameras, scale_view_count=views).c2w
        for i, n in enumerate((views, 1)):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                latent = encoder.encode_latent(images[:, :n], poses[:, :n], intrinsics[:, :n])["latent"]
            if latent.shape[1:] != (n, 1056, 16, 32):
                raise ValueError(f"Unexpected OneWorld latent shape {latent.shape}")
            latent = latent.double()
            moments[i, 0] += latent.sum((0, 1, 3, 4))
            moments[i, 1] += latent.square().sum((0, 1, 3, 4))
            moments[i, 2] += latent.numel() // 1056
    if world > 1:
        dist.all_reduce(moments)
    if rank == 0:
        payload = _statistics(moments, views, info["step"])
        torch.save(payload, folder / "stats.pt.tmp")
        (folder / "stats.pt.tmp").replace(folder / "stats.pt")
        print(f"Saved OneWorld latent statistics for {payload['samples']} scenes", flush=True)
    if world > 1:
        dist.destroy_process_group()


def evaluate(a):
    _imports()
    from pi3.models.pi3x import Pi3X
    from oneworld.rae.checkpoint import load_rae_model

    a = copy(a)
    a.stage, a.rae = 1, None
    a.out = a.out / "stage1"
    a.checkpoint = a.out / "final.pt"
    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    pi3x = Pi3X.from_pretrained(str(WEIGHTS / "Pi3X")).to(device)
    backend = oneworld.Backend.__new__(oneworld.Backend)
    backend.model, info = load_rae_model(pi3x, str(a.checkpoint), device)
    backend.model.eval().requires_grad_(False)
    actions = ("val", "test", "infer") if a.action == "verify" else (a.action,)
    for action in actions:
        a.action = action
        split = (a.split or "test") if action == "infer" else action
        engine.evaluate(a, backend, info["step"], split, device)
