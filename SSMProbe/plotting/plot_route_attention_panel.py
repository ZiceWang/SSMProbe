"""Render route positions and attention rollout on a shared square crop."""
from pathlib import Path
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModel
from PIL import Image, ImageOps

from SSMProbe.experiments.attention_route_agreement import SPECS, maps
from SSMProbe.plotting.plot_spatial_routing_heatmap import load_trained_sinkhorn_head


INPUT_PROTOCOL = "shared-square-input-v1"


def square_input(image, crop_box=None):
    """Crop once, before any backbone-specific normalization or inference."""
    if crop_box is not None:
        left, top, right, bottom = crop_box
        if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
            raise ValueError(f"Crop must lie inside the source image: {crop_box}")
        if right - left != bottom - top:
            raise ValueError(f"The shared input crop must be square: {crop_box}")
        box = tuple(crop_box)
        return image.crop(box), box
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    box = (left, top, left + side, top + side)
    return image.crop(box), box


def draw_overlay(ax, image, heat, extent, display_crop):
    width, height = image.size
    ax.imshow(image, extent=(0, width, height, 0))
    if heat is not None:
        ax.imshow(heat, extent=extent, cmap="magma", vmin=0, vmax=1,
                  alpha=.75, interpolation="nearest")
    left, right, bottom, top = display_crop
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal")
    ax.set_axis_off()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-maps", action="store_true",
                        help="Render the saved maps without loading model checkpoints")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--image", type=Path, help="Use a local image instead of CUB test image 0")
    parser.add_argument("--out-dir", type=Path, help="Directory for figures, inputs, and provenance")
    parser.add_argument("--prefix", default="cub", help="Output filename prefix")
    parser.add_argument("--crop-box", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="Shared square input crop in original-image pixel coordinates")
    parser.add_argument("--checkpoints-json", type=Path,
                        help="JSON mapping backbone names (mae, beit, vit, dinov2) to checkpoint directories")
    args = parser.parse_args()
    checkpoints = json.loads(args.checkpoints_json.read_text()) if args.checkpoints_json else {}
    if args.reuse_maps and checkpoints:
        parser.error("Choose cached maps or supply model checkpoints")
    if args.image is not None and args.out_dir is None:
        parser.error("--image requires --out-dir to keep custom previews separate")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    out = args.out_dir or Path("results/route_attention")
    out.mkdir(parents=True, exist_ok=True)
    def target(suffix):
        return out / f"{args.prefix}_{suffix}"
    if args.image is None:
        source = load_dataset("Donghyun99/CUB-200-2011", split="test")[0]["image"].convert("RGB")
    else:
        with Image.open(args.image) as opened:
            source = ImageOps.exif_transpose(opened).convert("RGB")
    source_hash = hashlib.sha256(np.asarray(source).tobytes()).hexdigest()
    image, crop_box = square_input(source, args.crop_box)
    extent = display_crop = (0, image.width, image.height, 0)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    panels, arrays, metadata, inputs = [], {}, {}, {}
    cache, cached_metadata = None, None
    if args.reuse_maps:
        cached_metadata = json.loads(target("route_attention_panel_metadata.json").read_text())
        if (cached_metadata.get("input_protocol") != INPUT_PROTOCOL
                or cached_metadata.get("source_rgb_sha256") != source_hash
                or cached_metadata.get("source_crop_box_ltrb") != list(crop_box)):
            raise ValueError("Saved maps use different inputs; rerun without --reuse-maps")
        cache = np.load(target("route_attention_panel_maps.npz"))
    for name, (model_id, checkpoint) in SPECS.items():
        checkpoint = checkpoints.get(name, checkpoint)
        print(f"Rendering {name}", flush=True)
        if cache is not None:
            route = cache[f"{name}_route"]
            attention = cache[f"{name}_rollout_normalized"]
            count = route.size
            assert route.shape == attention.shape == ((16, 16) if name == "dinov2" else (14, 14))
            panels.append((name, extent, route, attention))
            metadata[name] = cached_metadata["backbones"][name]
            continue
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, attn_implementation="eager").to(device).eval()
        router = load_trained_sinkhorn_head(checkpoint).to(device).eval()
        # Match the processor resolution used to train the probe. DINOv2's
        # model config lists 518, but this probe uses its 224-pixel processor
        # crop (16x16 patches), just like the quantitative experiments.
        size = (processor.crop_size if getattr(processor, "do_center_crop", False)
                else processor.size)
        if "height" not in size or "width" not in size:
            raise ValueError(f"Cannot determine the probe input resolution: {name}: {size}")
        input_height, input_width = size["height"], size["width"]
        assert input_height == input_width, (name, size)
        resized = image.resize((input_width, input_height), Image.Resampling.BICUBIC)
        processor_kwargs = {"do_resize": False}
        if hasattr(processor, "do_center_crop"):
            processor_kwargs["do_center_crop"] = False
        pixels = processor(images=resized, return_tensors="pt", **processor_kwargs)["pixel_values"].to(device)
        assert tuple(pixels.shape[-2:]) == (input_height, input_width)
        # Verify that normalization did not introduce another resize or crop.
        mean = torch.tensor(processor.image_mean)[:, None, None]
        std = torch.tensor(processor.image_std)[:, None, None]
        restored_rgb = (pixels[0].cpu() * std + mean).permute(1, 2, 0).numpy()
        input_rgb = np.asarray(resized)
        np.testing.assert_allclose(restored_rgb, input_rgb / 255., atol=2e-7, rtol=0)
        inputs[f"{name}_pixel_values"] = pixels.cpu().numpy()
        inputs[f"{name}_rgb_uint8"] = input_rgb
        kwargs = {}
        if name == "mae":
            model.config.mask_ratio = 0.0
            # MAE shuffles even with mask_ratio=0. Use monotonic noise to retain
            # source-grid order for both route and attention spatial overlays.
            count = (pixels.shape[-2] // model.config.patch_size) * (pixels.shape[-1] // model.config.patch_size)
            kwargs["noise"] = torch.arange(count, device=device).float()[None, :]
        with torch.no_grad():
            result = model(pixel_values=pixels, output_attentions=True, **kwargs)
            n_registers = int(getattr(model.config, "num_register_tokens", 0))
            tokens = result.last_hidden_state[:, 1 + n_registers:]
            count = tokens.shape[1]
            assert count == (256 if name == "dinov2" else 196), (name, count)
            _, assignment, _ = router(tokens)
            positions = torch.arange(count, device=device).float()
            route = (assignment[0] @ positions) / (count - 1)
            attention, _ = maps(result.attentions, count)
        side = int(count ** .5)
        route = route.cpu().numpy().reshape(side, side)
        attention = attention[0].cpu().numpy().reshape(side, side)
        attention = (attention - attention.min()) / max(float(np.ptp(attention)), 1e-12)
        panels.append((name, extent, route, attention))
        arrays[f"{name}_route"] = route
        arrays[f"{name}_rollout_normalized"] = attention
        assert np.isfinite(route).all() and np.isfinite(attention).all()
        metadata[name] = {"patches": count, "model": model_id, "checkpoint": checkpoint,
                          "mae_source_order": name == "mae",
                          "input_size_wh": [input_width, input_height],
                          "input_rgb_sha256": hashlib.sha256(input_rgb.tobytes()).hexdigest(),
                          "normalization_mean": processor.image_mean,
                          "normalization_std": processor.image_std}
        del model, router

    # Opening strip: the actual shared input crop and its recomputed route maps.
    opening = plt.figure(figsize=(6.5, 1.95))
    margin, gap = .01, .015
    width = (1 - 2 * margin - 4 * gap) / 5
    height = width * 6.5 / 1.95
    for col in range(5):
        x = margin + col * (width + gap)
        ax = opening.add_axes([x, .28, width, height])
        if col == 0:
            draw_overlay(ax, image, None, None, display_crop)
            title = "Input crop"
        else:
            name, extent, route, _ = panels[col - 1]
            draw_overlay(ax, image, route, extent, display_crop)
            title = {"mae":"MAE", "beit":"BEiT", "vit":"ViT", "dinov2":"DINOv2"}[name]
        ax.set_axis_off()
        opening.text(x + width / 2, .95, title, ha="center", va="center", fontsize=9)
    cax = opening.add_axes([.36, .12, .38, .035])
    bar = opening.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="magma"),
                           cax=cax, orientation="horizontal", ticks=[0, 1])
    bar.ax.tick_params(labelsize=7, length=2, pad=2)
    bar.ax.set_xticklabels(["Earlier", "Later"])
    bar.set_label("Expected route position", fontsize=7, labelpad=-1)
    opening.savefig(target("route_opening.pdf"), dpi=300)
    opening.savefig(target("route_opening_preview.png"), dpi=200)
    plt.close(opening)

    # Four columns keep each pair vertically aligned and use main-text width.
    fig = plt.figure(figsize=(6.5, 3.4))
    left, right, gap = .105, .025, .018
    width = (1 - left - right - 3 * gap) / 4
    height = width * 6.5 / 3.4
    ys = [.463, .039]
    for col, (name, extent, route, attention) in enumerate(panels):
        x = left + col * (width + gap)
        fig.text(x + width / 2, .94, {"mae":"MAE", "beit":"BEiT", "vit":"ViT", "dinov2":"DINOv2"}[name], ha="center", va="center", fontsize=10)
        for row, heat in enumerate((route, attention)):
            ax = fig.add_axes([x, ys[row], width, height])
            draw_overlay(ax, image, heat, extent, display_crop)
    for y, label in zip(ys, ("Route\nposition", "Attention\nrollout")):
        fig.text(.095, y + height / 2, label, ha="right", va="center", fontsize=8)
    fig.savefig(target("route_attention_panel.pdf"), dpi=300)
    fig.savefig(target("route_attention_panel_preview.png"), dpi=300)
    plt.close(fig)
    if cache is not None:
        cache.close()
    if cache is None:
        np.savez_compressed(target("route_attention_panel_maps.npz"), **arrays)
        np.savez_compressed(target("route_attention_panel_inputs.npz"), **inputs)
    image.save(target("route_input_crop.png"))
    target("route_attention_panel_metadata.json").write_text(json.dumps({
        "image_index":0 if args.image is None else None,
        "split":"test" if args.image is None else None,
        "source_image":str(args.image) if args.image is not None else "Donghyun99/CUB-200-2011 test[0]",
        "source_rgb_sha256":source_hash, "seed":42, "overlay_alpha":.75,
        "input_protocol": INPUT_PROTOCOL,
        "panel_layout": "2 rows x 4 columns; route above attention; no colorbar",
        "source_size_wh": source.size, "source_crop_box_ltrb": crop_box,
        "shared_crop_size_wh": image.size, "resize_interpolation": "PIL bicubic",
        "preprocessing": "shared square crop; resize directly to probe-training processor resolution; backbone normalization; no further crop",
        "backbones":metadata}, indent=2) + "\n")
    print(target("route_attention_panel.pdf"), flush=True)


if __name__ == "__main__":
    main()
