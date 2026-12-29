"""Source-aligned permutation audits using a verified fixed-coefficient readout."""

import argparse
import itertools
import json
import math
import time
from pathlib import Path
import torch
from SSMProbe.experiments.evidence_geometry_audit import extract_features
from SSMProbe.experiments.evidence_route_spatial_information import load_head


@torch.no_grad()
def audit(head, tokens, label, small, samples, seed):
    if tokens.ndim != 3 or tokens.size(0) != 1:
        raise ValueError("Expected one image per permutation audit")
    n = tokens.shape[1]
    if (small and n > 9) or (not small and samples <= 0):
        raise ValueError("Use at most nine patches for enumeration or a positive sample count")
    kernel = head.s4.kernel(n, device=tokens.device, dtype=torch.float32).flip(0).clone()
    if head.s4.D is not None:
        kernel[-1] += head.s4.D
    coeff = kernel.double() * head.project.weight[label].double()[None]
    cost = coeff @ tokens[0].double().T
    bias = head.project.bias[label].double()
    routed, _, _ = head.routing_op(tokens)
    logits = head(tokens)
    target = (coeff * routed[0].double()).sum() + bias
    generator = torch.Generator(device=tokens.device).manual_seed(seed)
    verify = torch.rand(32, n, device=tokens.device, generator=generator, dtype=torch.float64).argsort(-1)
    expanded = tokens.expand(32, -1, -1).gather(1, verify[..., None].expand(-1, -1, tokens.shape[-1]))
    actual = head.project(head.s4(expanded)[:, -1])[:, label].double()
    predicted = cost[torch.arange(n, device=tokens.device)[None], verify].sum(-1) + bias
    error = float((predicted - actual).abs().max())
    relative = error / max(float(actual.abs().max()), 1.0)
    soft_error = float((target - logits[0, label].double()).abs())
    if not (relative < 1e-5 and soft_error < 1e-3):
        raise RuntimeError(f"S4 readout verification failed: {error}, {relative}, {soft_error}")
    print("Verified N", n, "max error", error, "relative", relative, flush=True)
    total, better, maximum = 0, 0, -float("inf")
    batch_size = 32768
    stream = iter(itertools.permutations(range(n))) if small else None
    start = time.time()
    count = math.factorial(n) if small else samples
    while total < count:
        size = min(batch_size, count - total)
        if small:
            permutations = torch.tensor(list(itertools.islice(stream, size)), device=tokens.device)
        else:
            permutations = torch.rand(
                size, n, device=tokens.device, dtype=torch.float64, generator=generator
            ).argsort(-1)
        values = cost[torch.arange(n, device=tokens.device)[None], permutations].sum(-1) + bias
        better += int((values > target).sum())
        maximum = max(maximum, float(values.max()))
        total += size
        if total % (batch_size * 20) == 0 or total == count:
            print(
                "N",
                n,
                total,
                "/",
                count,
                "percentile",
                100 * (total - better) / total,
                "elapsed",
                time.time() - start,
                flush=True,
            )
    return {
        "num_patches": n,
        "total_permutations": total,
        "strictly_better": better,
        "rank": better + 1,
        "percentile": 100 * (total - better) / total,
        "sinkhorn_correct": bool(logits.argmax(-1).item() == label),
        "true_label": label,
        "sinkhorn_true_class_logit": float(target),
        "max_hard_permutation_logit": maximum,
        "verification_max_logit_error": error,
        "verification_relative_error": relative,
        "soft_readout_logit_error": soft_error,
        "elapsed_seconds": time.time() - start,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("small", "full"), required=True)
    parser.add_argument("--samples", type=int, default=7200000)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints_mae/s44/sinkhorn"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    checkpoint = args.checkpoint_dir
    tokens, _, labels, dim, _, _, _ = extract_features("imagenet", checkpoint, 5, 42, 5)
    assert tokens.shape == (5, 196, 768)
    small = args.mode == "small"
    indices = [r * 14 + c for r in range(5, 8) for c in range(5, 8)] if small else list(range(196))
    head = load_head(checkpoint, dim).to(device).eval()
    records = []
    for i in range(5):
        print("Image", i, "label", int(labels[i]), flush=True)
        row = audit(
            head, tokens[i : i + 1, indices].to(device).float(), int(labels[i]), small, args.samples, 42 + i
        )
        row.update({"image_index": i, "source_indices": indices})
        records.append(row)
    result = {
        "checkpoint": str(checkpoint),
        "dataset": "ImageNet validation",
        "selection": "first five, before examining routes",
        "source_order": "ids_restore row-major",
        "seed": 42,
        "mode": args.mode,
        "comparison": "soft Sinkhorn true-class logit versus hard-permutation logits at identical sequence length",
        "records": records,
        "mean_percentile": sum(r["percentile"] for r in records) / len(records),
        "aggregate_percentile": 100
        * (1 - sum(r["strictly_better"] for r in records) / sum(r["total_permutations"] for r in records)),
    }
    dest = args.out or Path(f"results/imagenet_permutation_{args.mode}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
