"""Source-preserving interventions and head-only costs for MAE CUB/Cars heads."""

import argparse
import json
from pathlib import Path
import time
import platform
import statistics
import torch
from SSMProbe.experiments.evidence_geometry_audit import extract_features
from SSMProbe.experiments.token_sensitivity import head_forward, load_head
from SSMProbe.head import reorder_tokens
from SSMProbe.experiments.settings import MAE_SCAN_ROOT


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["cub", "cars"], required=True)
    p.add_argument("--cost-only", action="store_true")
    p.add_argument("--output-root", type=Path, default=Path(MAE_SCAN_ROOT))
    p.add_argument("--out-dir", type=Path, default=Path("results/mae_head_audit"))
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cost_only else "cpu")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    root = a.output_root / f"{a.dataset}_vit-mae/s42"
    if a.cost_only:
        results = {
            "dataset": a.dataset,
            "device": "CPU",
            "processor": platform.processor(),
            "torch": torch.__version__,
            "threads": 4,
            "batch_size": 1,
            "dtype": "float32",
            "warmups": 5,
            "repetitions": 30,
            "heads": {},
        }
        x = torch.randn(1, 196, 768)
        for directory in sorted(root.iterdir()):
            if not (directory / "head_model.pt").exists():
                continue
            head, cfg = load_head(directory, 768, 200 if a.dataset == "cub" else 196, 196, device=device)
            head = head.cpu().eval()
            for _ in range(5):
                head_forward(head, x)
            timings = []
            for _ in range(30):
                start = time.perf_counter()
                head_forward(head, x)
                timings.append((time.perf_counter() - start) * 1000)
            row = {
                "median_ms": statistics.median(timings),
                "mean_ms": statistics.mean(timings),
                "std_ms": statistics.stdev(timings),
                "parameters": sum(p.numel() for p in head.parameters()),
                "patch_tokens_processed": 784 if cfg["head_type"] == "s4_multiscan" else 196,
            }
            results["heads"][directory.name] = row
            print(directory.name, row, flush=True)
        dest = a.out_dir / f"head_cost_{a.dataset}.json"
        dest.write_text(json.dumps(results, indent=2))
        return
    tok, cls, labels, dim, out, _, _ = extract_features(a.dataset, root / "raster", 256, 42, 64)
    tok, cls, labels = tok.to(device), cls.to(device), labels.to(device)
    if tok.shape[:2] != (256, 196):
        raise ValueError("Expected 256 images with 196 MAE patches")
    scores = torch.nn.functional.cosine_similarity(tok, cls[:, None], dim=-1)
    masks = {}
    for kind, ix in (
        ("cls_top20", scores.topk(20).indices),
        ("cls_bottom20", scores.topk(20, largest=False).indices),
        ("random20", torch.rand(256, 196, device=device).argsort(-1)[:, :20]),
    ):
        keep = torch.ones(256, 196, device=device, dtype=torch.bool)
        keep.scatter_(1, ix, False)
        masks[kind] = keep
    transforms = {
        "clean": tok,
        "reverse": tok.flip(1),
        "shuffle": tok[:, torch.randperm(196, device=device)],
        "cls_ascending": reorder_tokens(tok, scores.argsort(-1)),
        "cls_descending": reorder_tokens(tok, scores.argsort(-1, descending=True)),
    }
    results = {
        "dataset": a.dataset,
        "samples": 256,
        "seed": 42,
        "source_order": "ids_restore row-major",
        "heads": {},
    }
    for directory in sorted(root.iterdir()):
        if not (directory / "head_model.pt").exists():
            continue
        head, cfg = load_head(directory, dim, out, 196)
        row = {}
        with torch.no_grad():
            for name, x in transforms.items():
                torch.manual_seed(42)
                pred = torch.cat([head_forward(head, x[i : i + 64]).argmax(-1) for i in range(0, 256, 64)])
                row[name] = float((pred == labels).float().mean())
            for name, keep in masks.items():
                torch.manual_seed(42)
                pred = torch.cat(
                    [
                        head_forward(head, tok[i : i + 64], keep_mask=keep[i : i + 64]).argmax(-1)
                        for i in range(0, 256, 64)
                    ]
                )
                row["drop_" + name] = float((pred == labels).float().mean())
            if device.type == "cuda":
                x = tok[:1]
                for _ in range(5):
                    head_forward(head, x)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(20):
                    head_forward(head, x)
                end.record()
                torch.cuda.synchronize()
                row["head_latency_ms_batch1"] = start.elapsed_time(end) / 20
            row["parameters"] = sum(p.numel() for p in head.parameters())
            row["patch_tokens_processed"] = 784 if cfg["head_type"] == "s4_multiscan" else 196
        results["heads"][directory.name] = row
        print(directory.name, row, flush=True)
    dest = a.out_dir / f"head_audit_{a.dataset}.json"
    dest.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
