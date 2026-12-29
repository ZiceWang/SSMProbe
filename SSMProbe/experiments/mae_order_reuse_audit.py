"""Numerical source-order and checkpoint permutation-invariance checks."""

import argparse
import json
from pathlib import Path
import torch
from SSMProbe.backbone.impl.mae import MAEBackbone
from SSMProbe.experiments.token_sensitivity import load_head


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoints", type=Path, nargs="+", required=True, help="Directories for order-invariant MAE heads"
    )
    parser.add_argument("--out", type=Path, default=Path("results/mae_order_reuse.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    backbone = MAEBackbone(precision="fp32").eval()
    device = next(backbone.parameters()).device
    images = torch.randn(2, 3, 224, 224, device=device)
    features = backbone(images)
    repeat = backbone(images)
    singles = torch.cat([backbone(x[None]) for x in images])
    assert features.shape == (2, 197, 768)
    checks = {
        "shape": list(features.shape),
        "input": "seed-42 synthetic images, fp32",
        "repeat_max_error": (features - repeat).abs().max().item(),
        "batch_size_max_error": (features - singles).abs().max().item(),
        "checkpoints": {},
    }
    assert checks["repeat_max_error"] < 1e-4
    assert checks["batch_size_max_error"] < 1e-4
    tokens, cls = features[:, 1:], features[:, 0]
    permutation = torch.randperm(196, device=device)
    for path in args.checkpoints:
        state = torch.load(path / "head_model.pt", map_location="cpu", weights_only=True)
        actual_classes = state["module_state_dict"]["project.weight"].shape[0]
        head, cfg = load_head(path, 768, actual_classes, 196, device=device)

        def evaluate(x):
            return head(x, cls_features=cls) if cfg["head_type"] == "cls" else head(x)

        original, permuted = evaluate(tokens), evaluate(tokens[:, permutation])
        error = (original - permuted).abs().max().item()
        relative = error / max(original.abs().max().item(), 1e-8)
        checks["checkpoints"][str(path)] = {
            "classifier_outputs": actual_classes,
            "logit_max_error": error,
            "relative_max_error": relative,
            "argmax_equal": bool(torch.equal(original.argmax(-1), permuted.argmax(-1))),
        }
        assert relative < 1e-4, (path, error, relative)
    dest = args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    main()
