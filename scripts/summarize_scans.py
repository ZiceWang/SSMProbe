"""Summarize the five final evaluations for each full-grid scan head."""

import argparse
import json
import math
import statistics
from pathlib import Path


def summarize(root, dataset, backbone):
    patch_count = 256 if backbone == "dinov2" else 196
    sample_count = {"cub": 5794, "cars": 8041, "imagenet": 50000}[dataset]
    heads = ["vmamba_4dir", "diag_4dir", "snake_4dir"]
    if backbone == "vit-mae":
        heads += ["raster", "random_fixed_perm", "random_dynamic_perm", "bidirectional_gru"]
    rows = {name: [] for name in heads}
    for seed in range(42, 47):
        path = root / f"{dataset}_{backbone}" / f"s{seed}"
        protocol = json.loads((path / "protocol.json").read_text())
        run = json.loads((path / "completed.json").read_text())
        cfg = protocol["config"]
        modes = {h["name"]: h["order_mode"] for h in cfg["heads"]}
        if (
            protocol["checkpoint_selection"] != "final"
            or protocol["scans"] != "four_full_grid_permutations_v1"
            or cfg["training"]["seed"] != seed
            or run["seed"] != seed
            or cfg["backbone"]["name"] != backbone
            or run["dataset"] != dataset
            or run.get("patch_count", patch_count) != patch_count
            or set(modes) != set(heads)
            or set(run["metrics"]) != set(heads)
            or any(modes[name] != name + "_full" for name in heads[:3])
        ):
            raise ValueError(f"Unexpected scan protocol in {path}")
        for name, entries in rows.items():
            metric = run["metrics"][name]
            if metric["samples"] != sample_count:
                raise ValueError(f"Unexpected sample count for {path / name}")
            valid = math.isfinite(metric["loss"]) and math.isfinite(metric["accuracy"])
            entries.append(
                {
                    "seed": seed,
                    "source": str(path / "completed.json"),
                    "valid": valid,
                    "loss": metric["loss"] if valid else None,
                    "accuracy": metric["accuracy"] if valid else None,
                    "elapsed_seconds": run["elapsed_seconds"],
                }
            )
    for name, entries in rows.items():
        values = [100 * row["accuracy"] for row in entries if row["valid"]]
        yield {
            "dataset": dataset,
            "backbone": backbone,
            "head": name,
            "mean_percent": statistics.mean(values) if values else None,
            "sample_std_percent": statistics.stdev(values) if len(values) > 1 else None,
            "valid_runs": len(values),
            "failed_runs": len(entries) - len(values),
            "seeds": entries,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mae", action="store_true", help="Summarize the seven MAE controls")
    parser.add_argument("--root", type=Path, help="Training output root")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mae:
        root = args.root or Path("checkpoints_mae_order_fullscan_7head")
        groups = [(ds, "vit-mae") for ds in ("cub", "cars", "imagenet")]
        out = args.out or Path("results/mae_fullscan_summary.json")
    else:
        root = args.root or Path("checkpoints_backbone_fullscan_3head")
        groups = [(ds, bb) for ds in ("cub", "cars") for bb in ("beit", "vit", "dinov2")]
        out = args.out or Path("results/fullscan_summary.json")
    records = [row for ds, bb in groups for row in summarize(root, ds, bb)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
