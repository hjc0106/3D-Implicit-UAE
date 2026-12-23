"""Train, evaluate or run inference on the official V3/V4 multi-view subsets."""

import argparse
import json
from pathlib import Path

from uni3d.paths import CODES
from .data import audit
from .engine import run


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="model", required=True)
    for model in ("audit", "oneworld", "3drae"):
        p = commands.add_parser(model)
        p.add_argument("--root", type=Path, default=CODES / "matrixcity-gs-standard/data/nvs_dataset_v3")
        if model == "audit":
            continue
        p.add_argument("action", choices=("train", "val", "test", "infer"))
        p.add_argument("--stage", type=int, choices=(1, 2), default=1)
        p.add_argument("--views", type=int, choices=(8, 16), required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--checkpoint", type=Path, help="Resume training or evaluate a unified checkpoint")
        p.add_argument("--rae", type=Path, help="Freeze a fine-tuned Stage 1 checkpoint in Stage 2")
        p.add_argument("--scratch", action="store_true", help="Initialize Stage 1 without RAE weights")
        p.add_argument("--seed", type=int)
        p.add_argument("--steps", type=positive, help="Total optimizer steps including previous steps")
        p.add_argument("--lr", type=float)
        p.add_argument("--save-every", type=positive, default=100)
        p.add_argument("--val-every", type=positive)
        p.add_argument("--lpips-start", type=int)
        p.add_argument("--limit", type=positive, help="Sequence count for val/test (default all) or infer (default 1)")
        p.add_argument("--index", type=int, default=0, help="First sequence for standalone evaluation/inference")
        p.add_argument("--split", choices=("train", "val", "test"), help="Inference split (default test)")
    args = parser.parse_args()
    if args.model == "audit":
        print(json.dumps(audit(args.root), indent=2))
        return
    if args.action == "train" and not args.steps:
        parser.error("train requires --steps")
    if args.action != "train" and (args.steps or args.val_every or args.lr is not None):
        parser.error("--steps, --val-every and --lr are training options")
    if args.split and args.action != "infer":
        parser.error("--split is only for infer")
    if args.index < 0 or (args.action == "train" and args.index):
        parser.error("use a nonnegative evaluation index and start training at zero")
    if args.rae and args.stage != 2:
        parser.error("--rae is for Stage 2 only")
    if args.lpips_start is not None and (args.stage != 1 or args.lpips_start < 0 or args.action != "train"):
        parser.error("--lpips-start must be nonnegative and applies to Stage 1 training")
    if args.scratch and (args.stage != 1 or args.checkpoint or args.action != 'train'):
        parser.error("--scratch is only for a new Stage 1 training run")
    if args.lr is not None and not 0 < args.lr < float("inf"):
        parser.error("invalid learning rate")
    run(args)


if __name__ == "__main__":
    main()
