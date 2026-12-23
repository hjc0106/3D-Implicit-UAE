"""Distributed NVS inference from native OneWorld DiT and distillation shards."""

import json
import os
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    BackwardPrefetch, FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from uni3d import paths
from uni3d.multiview.data import MultiView
from uni3d.multiview.engine import save_grid, write_json
from .ow_data import WEIGHTS
from .native import wrap_decoder


def _checkpoint(a, world):
    folder = a.out / f"stage{a.stage}"
    slot, step = (folder / "latest.txt").read_text().split()
    slot = slot if slot == "resume" else int(slot)
    step = int(step)
    checkpoint = folder / "checkpoints" / f"slot{slot}"
    contract = json.loads((checkpoint / "contract.json").read_text())
    expected = dict(step=step, slot=slot, views=a.views // 2, world_size=world,
                    condition_views=1, prediction="direct_x0", prediction_channels_per_token=1056)
    for key, value in expected.items():
        if contract.get(key) != value:
            raise ValueError(f"{checkpoint}: expected {key}={value}, got {contract.get(key)}")
    return checkpoint, contract


def _load(a, checkpoint, contract, device):
    from infer import infer
    from oneworld.models.wan.modules.model import WanAttentionBlock
    from oneworld.rae.checkpoint import load_rae_model, set_rae_inference
    from oneworld.rae.text_condition import WanTextEmbeddingStore
    from oneworld.rae.wan_flow import DecoupledHeadBlock, WanPi3Flow, dynamic_timestep_shift
    from pi3.models.pi3x import Pi3X
    from train.train_dit import (
        _copy_parameter_shards, _copy_tensor_shards, _tensor_fingerprint, _verify_fingerprints,
    )
    from train.train_distill import build_student_sigmas, DISTILL_CHECKPOINT_FORMAT

    views = a.views // 2
    student = a.stage == "4"
    rank = dist.get_rank()
    payload = torch.load(checkpoint / f"rank{rank:05d}.pt", mmap=True, map_location="cpu",
                         weights_only=True)
    expected = dict(rank=rank, world_size=dist.get_world_size(), step=contract["step"],
                    format=DISTILL_CHECKPOINT_FORMAT if student else "rank-local-fsdp-weights-ema-v2")
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unexpected stage {a.stage} shard at {checkpoint}, rank {rank}")

    stats_file = a.out / "stage1/stats.pt"
    stats_contract = torch.load(stats_file, map_location="cpu", weights_only=True)["latent_contract"]
    camera = f"pi3_native_ref0_context{views}_mean_baseline_scale;heldout_NVS_poses_excluded"
    if stats_contract["target_views"] != views or stats_contract["camera"] != camera:
        raise ValueError(f"Incompatible latent statistics at {stats_file}")
    stats = infer.load_statistics(stats_file, device)
    if student:
        sigmas = contract["dmd2"]["student_sigmas"]
    else:
        shift = dynamic_timestep_shift(16, 32, views, 1056, contract["timestep_sampling"]["shift_base"])
        sigmas = build_student_sigmas(shift).tolist()
    sigmas = [*sigmas, 0.0]
    if len(sigmas) != 5 or not all(x > y for x, y in zip(sigmas, sigmas[1:])):
        raise ValueError(f"Invalid sampling schedule {sigmas}")

    align = a.input_align or a.out / "assets/align.pt"
    model, projector = WanPi3Flow.from_pretrained_with_text_projector(
        str(WEIGHTS / "Wan2.1-T2V-1.3B"), max_views=views, head_depth=2,
        latent_dim=1056, input_alignment=str(align))
    projector = projector.float().eval().requires_grad_(False)
    infer.load_text_projector(checkpoint, projector)
    manifest = a.text_store or a.out / "assets/text.json"
    if not a.text_store and not manifest.exists():
        manifest = contract["text_condition"]["manifest"]
    raw = WanTextEmbeddingStore(str(manifest)).null_embedding()
    lengths = torch.tensor([len(raw)], device=device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        text = projector.to(device)(raw[None].to(device).float()).float()
    del projector

    kwargs = dict(
        sharding_strategy=ShardingStrategy.FULL_SHARD, device_id=device, sync_module_states=True,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE, limit_all_gathers=True, use_orig_params=False,
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16,
                                       buffer_dtype=torch.bfloat16, cast_forward_inputs=False))
    wrap = partial(transformer_auto_wrap_policy, transformer_layer_cls={WanAttentionBlock, DecoupledHeadBlock})
    model = FSDP(model.float().requires_grad_(False), auto_wrap_policy=wrap, **kwargs).eval()
    field = "model" if student else "ema"
    _copy_parameter_shards(model, payload[field], field)
    _verify_fingerprints({field: payload["fingerprints"][field]},
                         {field: _tensor_fingerprint(model.parameters(), device)})

    pi3x = Pi3X.from_pretrained(str(WEIGHTS / "Pi3X")).to(device).eval()
    rae, _ = load_rae_model(pi3x, str(a.out / "stage1/final.pt"), device)
    rae.encoder.max_views = views
    decoder = "decoder_ema" if student else "decoder"
    if decoder in payload or student or contract["mdf"]["enabled"]:
        # Training saves these extra decoder shards without a separate fingerprint.
        _, parameters = wrap_decoder(rae, kwargs)
        _copy_tensor_shards(parameters, payload[decoder], decoder)
    set_rae_inference(rae)
    return model, rae, stats, sigmas, text, lengths


@torch.inference_mode()
def _render(bundle, source, poses, intrinsics, seed):
    from infer import infer
    from oneworld.rae.camera import canonicalize_pi3_cameras
    from pi3.utils.geometry import opencv_camera_to_plucker
    from train.train_dit import latent_plucker

    model, rae, stats, sigmas, text, lengths = bundle
    views = poses.shape[0] // 2
    # Subtract the world origin in double precision, as in the training loader.
    poses[:, :3, 3] -= poses[0, :3, 3].clone()
    cameras = canonicalize_pi3_cameras(poses[None], scale_view_count=views).c2w
    c2w, K = cameras[:, :views], intrinsics[None, :views]
    rays = latent_plucker(c2w, K, 16, 32, 224, 448, opencv_camera_to_plucker).float()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        raw = rae.encode_latent(source[None], c2w[:, :1], K[:, :1])["latent"].float()
    condition = raw.new_zeros(1, views, 1056, 16, 32)
    condition[:, :1] = (raw - stats["ref_mean"]) / stats["ref_std"]
    mask = torch.zeros_like(condition[:, :, :1])
    mask[:, :1] = 1
    z = infer.sample(model, rae, condition, rays, mask, text, lengths, c2w, K, stats, sigmas, seed)
    latent = z * stats["target_std"] + stats["target_mean"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        decoded = rae.decode_generated_latent(
            latent, c2w, K, 224, 448, normalized=True, want=("depth", "gs"),
            renders=[dict(c2w=cameras[:, 1:], K=intrinsics[None, 1:], random_background=False)],
            random_background=False)
    if not decoded["gs_ok"]:
        raise RuntimeError("Invalid generated 3D Gaussians")
    pred = decoded["renders"][0]["rgb"][0].float()
    if pred.shape != (2 * views - 1, 3, 224, 448) or not torch.isfinite(pred).all():
        raise ValueError(f"Invalid render, shape {pred.shape}")
    return pred.clamp(0, 1)


def _run(a, rank, world, device, checkpoint, contract, bundle):
    step = contract["step"]
    infer = a.action == "infer"
    split = (a.split or "test") if infer else a.action
    data = MultiView(a.root, a.views, split, 448)
    if infer:
        data.rgb_count = 1
    if not 0 <= a.index < len(data):
        raise IndexError(f"Index {a.index} outside {split} of size {len(data)}")
    stop = min(len(data), a.index + (a.limit or (1 if infer else len(data))))
    folder = a.out / f"stage{a.stage}" / (f"infer_{split}_{step}" if infer else f"{split}_{step}")
    folder.mkdir(exist_ok=True)
    records = []
    for start in range(a.index, stop, world):
        # FSDP requires the same number of forwards on every rank.
        i = min(start + rank, stop - 1)
        row = data[i]
        rgb = row["rgb"][..., 112:336, :]
        row["K"][:, 1, 2] -= 112
        # Use identical input strides and RNG state for standalone and batched evaluation.
        torch.manual_seed(a.seed + i)
        pred = _render(bundle, rgb[:1].contiguous().to(device), row["c2w"].to(device),
                       row["K"].to(device), a.seed + i)
        if start + rank >= stop:
            continue
        record = dict(index=i, name=row["name"], cameras=row["ids"].tolist())
        if infer:
            save_grid(folder / f"{i}.png", pred)
        else:
            target = rgb[1:].to(device)
            mse = (pred - target).square().mean((1, 2, 3))
            record["psnr"] = (-10 * mse.clamp_min(1e-12).log10()).tolist()
            if i == a.index:
                refs = rgb[:1].to(device).expand_as(target)
                save_grid(folder / f"{i}.png", torch.cat((refs, target, pred), dim=2))
        records.append(record)
    gathered = [None] * world if rank == 0 else None
    dist.gather_object(records, gathered, dst=0)
    if rank == 0:
        rows = sorted((row for part in gathered for row in part), key=lambda row: row["index"])
        report = dict(model="oneworld", stage=int(a.stage), views=a.views, split=split, step=step,
                      sequences=len(rows), seed=a.seed, index=a.index, checkpoint=str(checkpoint),
                      rae=str(a.out / "stage1/final.pt"), sigmas=bundle[3])
        if not infer:
            scores = [score for row in rows for score in row["psnr"]]
            heldout = [score for row in rows for score in row["psnr"][a.views // 2 - 1:]]
            report.update(psnr=sum(scores) / len(scores), frames=len(scores),
                          heldout_psnr=sum(heldout) / len(heldout), heldout_frames=len(heldout))
        write_json(folder / "metrics.json", dict(**report, records=rows))
        print(json.dumps(report), flush=True)
        return report.get("psnr")


def evaluate(a):
    paths.add("oneworld")
    paths.add_pkg("vggt")
    from infer import infer

    # The feedback loop amplifies small numerical differences between renders.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    rank, world, device = infer.initialize_distributed()
    try:
        checkpoint, contract = _checkpoint(a, world)
        bundle = _load(a, checkpoint, contract, device)
        actions = ("val", "test", "infer") if a.action == "verify" else (a.action,)
        for action in actions:
            a.action = action
            _run(a, rank, world, device, checkpoint, contract, bundle)
    finally:
        dist.destroy_process_group()
