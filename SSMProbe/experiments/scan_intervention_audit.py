"""Evaluate permutations and source-patch removal on final checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import torch
from SSMProbe.experiments.evidence_geometry_audit import extract_features, infer_out_dim
from SSMProbe.experiments.token_sensitivity import load_head, _batch_eval, _precompute_drop_masks
from SSMProbe.head import reorder_tokens


def evaluate(head, tok, cls, labels, keep=None):
    torch.manual_seed(42)
    return _batch_eval(head, tok, cls, labels, bs=64, keep_mask=keep)


def checkpoint_record(path):
    state = torch.load(path / "head_model.pt", map_location="cpu", weights_only=True)
    return {
        "path": str(path),
        "sha256": hashlib.sha256((path / "head_model.pt").read_bytes()).hexdigest(),
        "epoch": state.get("epoch"),
        "step": state.get("global_step", state.get("step")),
        "config": json.loads((path / "config.json").read_text()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["scan", "imagenet"], required=True)
    p.add_argument("--dataset", choices=["cub", "cars"], default="cub")
    p.add_argument("--backbone", choices=["beit", "vit", "dinov2"], default="beit")
    p.add_argument("--samples", type=int, default=2048)
    p.add_argument("--out-dir", type=Path, default=Path("results/scan_interventions"))
    p.add_argument("--checkpoints-json", type=Path, help="Optional mapping from head names to directories")
    a = p.parse_args()
    if a.samples < 1:
        p.error("--samples must be positive")
    dest = a.out_dir
    torch.set_num_threads(4)
    torch.manual_seed(42)
    dest.mkdir(parents=True, exist_ok=True)
    if a.mode == "scan":
        root = Path(f"checkpoints_backbone_fullscan_3head/{a.dataset}_{a.backbone}/s42")
        paths = {h: root / h for h in ("vmamba_4dir", "diag_4dir", "snake_4dir")}
        dataset, count = a.dataset, 256
        key = f"{dataset}_{a.backbone}"
    else:
        root = Path("checkpoints_mae_order_fullscan_7head/imagenet_vit-mae/s42")
        paths = {
            h: root / h
            for h in (
                "raster",
                "vmamba_4dir",
                "diag_4dir",
                "snake_4dir",
                "random_fixed_perm",
                "random_dynamic_perm",
                "bidirectional_gru",
            )
        }
        paths.update(
            {
                "sinkhorn": Path("checkpoints_mae/s42/sinkhorn"),
                "gap": Path("checkpoints_mae/s42/gap"),
                "matched_transformer": Path(
                    "checkpoints_matched_transformer/imagenet_vit-mae/s42/matched_transformer"
                ),
            }
        )
        dataset, count, key = "imagenet", a.samples, "mae_imagenet_seed42"
    if a.checkpoints_json:
        overrides = json.loads(a.checkpoints_json.read_text())
        if overrides.keys() - paths.keys():
            p.error("Unknown head in checkpoint mapping")
        paths.update({name: Path(path) for name, path in overrides.items()})
    first = next(iter(paths.values()))
    tok, cls, labels, dim, _, bb, model = extract_features(dataset, first, count, 42, 64)
    n = tok.shape[1]
    assert n == (256 if bb == "dinov2" else 196), (bb, tok.shape)
    scores = torch.nn.functional.cosine_similarity(tok, cls[:, None], dim=-1)
    g = torch.Generator().manual_seed(42)
    transforms = {"shuffle": tok[:, torch.randperm(n, generator=g)], "reverse": tok.flip(1)}
    transforms.update(
        {
            "cls_asc": reorder_tokens(tok, scores.argsort(-1)),
            "cls_desc": reorder_tokens(tok, scores.argsort(-1, descending=True)),
        }
    )
    masks = _precompute_drop_masks(n, scores, [20] if a.mode == "scan" else [5, 10, 20, 50, 100], tok.device)
    masks = {
        (name, k): masks[name, k]
        for k in sorted({k for _, k in masks})
        for name in ("cls_top", "cls_bottom", "random")
    }
    metadata = {
        "dataset": dataset,
        "backbone": bb,
        "model": model,
        "samples": len(tok),
        "image_selection": "first N validation/test images, dataset order",
        "patch_count": n,
        "seed": 42,
        "feature_precision": "bf16",
        "head_precision": "fp32",
        "source_order": "ids_restore row-major" if bb == "vit-mae" else "native row-major",
        "drop_definition": "remove source patches; retain traversal order of remaining patches",
        "random_drop": "per-image seed-42 random subsets, nested in k",
        "checkpoints": {name: checkpoint_record(path) for name, path in paths.items()},
    }
    rows = []
    for name, path in paths.items():
        head, cfg = load_head(path, dim, infer_out_dim(path), n)
        baseline = evaluate(head, tok, cls, labels)
        rows.append(
            {
                "head": name,
                "head_type": cfg["head_type"],
                "intervention": "baseline",
                "method": None,
                "param": None,
                "accuracy": baseline,
                "baseline": baseline,
                "delta": 0.0,
            }
        )
        for kind, x in transforms.items():
            acc = evaluate(head, x, cls, labels)
            rows.append(
                {
                    "head": name,
                    "head_type": cfg["head_type"],
                    "intervention": "permute",
                    "method": kind,
                    "param": None,
                    "accuracy": acc,
                    "baseline": baseline,
                    "delta": acc - baseline,
                }
            )
        for (kind, k), keep in masks.items():
            acc = evaluate(head, tok, cls, labels, keep)
            rows.append(
                {
                    "head": name,
                    "head_type": cfg["head_type"],
                    "intervention": "drop",
                    "method": kind,
                    "param": k,
                    "accuracy": acc,
                    "baseline": baseline,
                    "delta": acc - baseline,
                }
            )
        print(name, "baseline", baseline, "latest", rows[-1], flush=True)
        # Save progress and provenance after each head.
        (dest / f"{key}.json").write_text(json.dumps(rows, indent=2) + "\n")
        (dest / f"{key}_protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
        del head
        torch.cuda.empty_cache()
    (dest / f"{key}_done.json").write_text(
        json.dumps({"heads": len(paths), "rows": len(rows), "samples": len(tok)}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
