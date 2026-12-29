"""Train full-grid scan controls on shared frozen backbone features."""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import torch

from SSMProbe.backbone import build_backbone
from SSMProbe.dataset import FeatureExtractor, seed_everything
from SSMProbe.experiments.settings import (
    BACKBONES, BACKBONE_SCAN_ROOT, DATA, HEADS, MAE_SCAN_ROOT, SCAN_HEADS, SEEDS,
    fullscan_config,
)
from SSMProbe.head import make_multiscan_perms
from SSMProbe.trainer import Trainer


def check_paths(cfg, patch_count):
    """Require one visit to every source patch on each of the four paths."""
    expected = 256 if cfg.backbone.name == "dinov2" else 196
    if patch_count != expected:
        raise ValueError(f"{cfg.backbone.name} requires {expected} patches, got {patch_count}")
    grid = torch.arange(expected)
    for head in cfg.heads:
        if head.head_type == "s4_multiscan":
            paths = make_multiscan_perms(patch_count, head.order_mode)
            if len(paths) != 4 or any(not torch.equal(p.sort().values, grid) for p in paths):
                raise ValueError(f"{head.name} requires four complete source-grid paths")
            print(f"PATH CHECK {cfg.backbone.name} {head.name}: {[p.numel() for p in paths]}", flush=True)


def train_one(cfg, dataset):
    seed = cfg.training.seed
    backbone_name = cfg.backbone.name
    output = Path(cfg.output_dir)
    source_order = "ids_restore_row_major_v1" if backbone_name == "vit-mae" else "native_row_major_patch_grid"
    protocol = {
        "source_order": source_order,
        "scans": "four_full_grid_permutations_v1",
        "checkpoint_selection": "final",
        "config": dataclasses.asdict(cfg),
    }
    record = output / "protocol.json"
    completed = output / "completed.json"
    if completed.exists():
        if not record.is_file() or json.loads(record.read_text()) != protocol:
            raise RuntimeError(f"Different protocol at {output}. Choose a fresh output root.")
        print(f"Skipping completed {dataset} seed {seed}", flush=True)
        return
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Incomplete run at {output}. Choose a fresh output root.")
    output.mkdir(parents=True, exist_ok=True)
    with record.open("x") as stream:
        json.dump(protocol, stream, indent=2)

    print(f"START {dataset} seed={seed}, heads={[h.name for h in cfg.heads]}, epochs={cfg.training.epochs}", flush=True)
    seed_everything(seed)
    started = time.time()
    backbone = build_backbone(cfg.backbone)
    extractor = FeatureExtractor(cfg.dataset, backbone, shuffle=True, seed=seed)
    trainer = Trainer(cfg, backbone, extractor)
    check_paths(cfg, trainer.patch_count)
    trainer.train()
    metrics = trainer.evaluate()
    result = {
        "dataset": dataset, "backbone": backbone_name, "patch_count": trainer.patch_count,
        "seed": seed, "elapsed_seconds": time.time() - started, "metrics": metrics,
    }
    completed.write_text(json.dumps(result, indent=2))
    print(f"DONE {dataset} seed={seed}: {metrics}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATA, required=True)
    parser.add_argument("--backbone", choices=BACKBONES, default="vit-mae")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-root", help="Parent directory for dataset/backbone and seed directories")
    parser.add_argument("--heads", help=f"Comma-separated names from {', '.join(sorted(HEADS))}")
    args = parser.parse_args()
    is_mae = args.backbone == "vit-mae"
    heads = HEADS if is_mae else SCAN_HEADS
    if args.heads is not None:
        heads = {name.strip() for name in args.heads.split(",")}
        if not heads or heads - HEADS:
            parser.error(f"Choose heads from {sorted(HEADS)}")
    root = args.output_root or (MAE_SCAN_ROOT if is_mae else BACKBONE_SCAN_ROOT)
    try:
        seeds = [int(value) for value in args.seeds.split(",")]
    except ValueError:
        parser.error("--seeds must contain comma-separated integers")
    if args.workers < 0:
        parser.error("--workers must be nonnegative")

    torch.set_num_threads(4)
    for seed in seeds:
        cfg = fullscan_config(args.dataset, args.backbone, seed, heads, root, args.workers)
        train_one(cfg, args.dataset)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
