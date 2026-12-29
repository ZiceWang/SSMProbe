"""Post-hoc route stability audit under crop and Gaussian-noise perturbations.

The audit reuses a frozen backbone and a trained Sinkhorn routing head. It performs
no optimization and reports agreement of expected routed positions for the original
image versus two deterministic perturbations.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image, ImageOps

from SSMProbe.backbone import build_backbone
from SSMProbe.config import BackboneConfig
from SSMProbe.experiments._perturbations import add_noise, to_rgb
from SSMProbe.plotting.plot_spatial_routing_heatmap import infer_backbone_type, load_trained_sinkhorn_head


def crop_box(image: Image.Image) -> tuple[int, int, int, int]:
    width, height = image.size
    cw, ch = max(1, int(width * 0.9)), max(1, int(height * 0.9))
    left, top = (width - cw) // 2, (height - ch) // 2
    return left, top, left + cw, top + ch


def center_crop_90(image: Image.Image) -> Image.Image:
    return ImageOps.fit(image.crop(crop_box(image)), image.size)


def align_crop(original, cropped, images):
    """Sample the crop at the interior patch centers of each source image."""
    batch, n = original.shape
    g = math.isqrt(n)
    if g * g != n or g < 4:
        raise ValueError(f"Expected a square patch grid with an interior, got {n} tokens")
    centers = (torch.arange(1, g - 1, device=cropped.device).float() + 0.5) / g
    yy, xx = torch.meshgrid(centers, centers, indexing="ij")
    grids = []
    for image in images:
        w, h = image.size
        left, top, right, bottom = crop_box(image)
        u, v = (xx * w - left) / (right - left), (yy * h - top) / (bottom - top)
        grids.append(torch.stack((2 * u - 1, 2 * v - 1), -1))
    sampled = F.grid_sample(
        cropped.reshape(batch, 1, g, g), torch.stack(grids), mode="bilinear", align_corners=False
    )
    interior = original.reshape(batch, g, g)[:, 1:-1, 1:-1]
    return interior.flatten(1), sampled.flatten(1)


def expected_positions(router, tokens: torch.Tensor) -> torch.Tensor:
    _, assignment, _ = router(tokens)
    positions = torch.arange(assignment.size(-1), device=assignment.device, dtype=assignment.dtype)
    return (assignment * positions.view(1, 1, -1)).sum(dim=-1)


def rank(values: torch.Tensor) -> torch.Tensor:
    return values.argsort(dim=-1).argsort(dim=-1).float()


def agreement(reference: torch.Tensor, perturbed: torch.Tensor, topk: int) -> dict[str, float]:
    if reference.shape != perturbed.shape or not 1 <= topk <= reference.size(-1):
        raise ValueError("Expected equally shaped position fields and a valid top-k")
    if not torch.isfinite(reference).all() or not torch.isfinite(perturbed).all():
        raise ValueError("Expected finite routed positions")
    ref_rank, pert_rank = rank(reference), rank(perturbed)
    ref_centered = ref_rank - ref_rank.mean(dim=-1, keepdim=True)
    pert_centered = pert_rank - pert_rank.mean(dim=-1, keepdim=True)
    spearman = (ref_centered * pert_centered).sum(dim=-1) / (
        ref_centered.norm(dim=-1) * pert_centered.norm(dim=-1) + 1e-12
    )
    ref_top = reference.topk(topk, dim=-1).indices
    pert_top = perturbed.topk(topk, dim=-1).indices
    overlap = torch.stack([torch.isin(a, b).float().mean() for a, b in zip(ref_top, pert_top)])
    displacement = (reference - perturbed).abs().mean(dim=-1) / max(reference.size(-1) - 1, 1)
    return {
        "spearman_mean": float(spearman.mean()),
        "spearman_std": float(spearman.std(unbiased=False)),
        f"top{topk}_overlap_mean": float(overlap.mean()),
        f"top{topk}_overlap_std": float(overlap.std(unbiased=False)),
        "normalized_expected_position_displacement_mean": float(displacement.mean()),
        "normalized_expected_position_displacement_std": float(displacement.std(unbiased=False)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="facebook/vit-mae-base")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--dataset", default="Donghyun99/CUB-200-2011")
    parser.add_argument("--split", default="test")
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--noise-std", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.batch_size <= 0 or args.num_samples <= 0 or not 0 <= args.noise_std < math.inf:
        parser.error("Sample and batch sizes must be positive and noise std finite and nonnegative")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone_name = infer_backbone_type(args.model)
    backbone = build_backbone(
        BackboneConfig(name=backbone_name, model_name=args.model, frozen=True, precision="fp32")
    )
    backbone.eval()
    processor = backbone.processor
    router = load_trained_sinkhorn_head(args.checkpoint_dir).to(device).eval()
    dataset = load_dataset(args.dataset, split=args.split)
    count = min(args.num_samples, len(dataset))
    if not count:
        parser.error("The selected dataset is empty")

    original_all, repeat_all, crop_all, noise_all = [], [], [], []
    aligned_original, aligned_crop = [], []
    noise_generator = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        for start in range(0, count, args.batch_size):
            examples = [
                to_rgb(dataset[index]["image"]) for index in range(start, min(start + args.batch_size, count))
            ]
            cropped = [center_crop_90(image) for image in examples]
            original_pixels = processor(images=examples, return_tensors="pt")["pixel_values"].to(device)
            crop_pixels = processor(images=cropped, return_tensors="pt")["pixel_values"].to(device)
            noise_pixels = add_noise(original_pixels, args.noise_std, noise_generator)
            # Recompute both features and routing for the clean repeat.
            original_all.append(expected_positions(router, backbone(original_pixels)[:, 1:, :]).cpu())
            repeat_all.append(expected_positions(router, backbone(original_pixels)[:, 1:, :]).cpu())
            crop_all.append(expected_positions(router, backbone(crop_pixels)[:, 1:, :]).cpu())
            noise_all.append(expected_positions(router, backbone(noise_pixels)[:, 1:, :]).cpu())
            ref, sampled = align_crop(original_all[-1], crop_all[-1], examples)
            aligned_original.append(ref)
            aligned_crop.append(sampled)

    original = torch.cat(original_all)
    crop = torch.cat(crop_all)
    noise = torch.cat(noise_all)
    result = {
        "dataset": args.dataset,
        "split": args.split,
        "model": args.model,
        "checkpoint_dir": args.checkpoint_dir,
        "num_samples": int(count),
        "topk": args.topk,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "device": device.type,
        "crop": "center crop retaining 90% of each dimension, then resized to the original image size",
        "noise_std": args.noise_std,
        "source_order": (
            "MAE ids_restore; row-major source grid"
            if backbone_name == "vit-mae"
            else "native row-major source grid"
        ),
        "crop_comparison_coordinates": "relative resized-grid positions; crop changes their source-image coordinates",
        "determinism_check": agreement(original, torch.cat(repeat_all), args.topk),
        "crop_agreement": agreement(original, crop, args.topk),
        "noise_agreement": agreement(original, noise, args.topk),
    }
    interior = torch.cat(aligned_original)
    aligned = agreement(interior, torch.cat(aligned_crop), args.topk)
    # Position values remain on the original N-position route scale.
    factor = (interior.size(1) - 1) / (original.size(1) - 1)
    for key in list(aligned):
        if key.startswith("normalized_expected_position_displacement"):
            aligned[key] *= factor
    result["source_aligned_crop_agreement"] = aligned
    g = math.isqrt(original.size(1))
    result["source_aligned_crop_protocol"] = (
        "Bilinear sampling at common interior source-grid patch centers; "
        f"{interior.size(1)} centers on a {g}x{g} grid; top{args.topk} drawn within these centers."
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
