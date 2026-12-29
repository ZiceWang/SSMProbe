"""Offline tests for route comparisons and source-aligned interventions."""

import itertools
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from SSMProbe.experiments import noise_full_metric_audit as noise
from SSMProbe.experiments import route_augmentation_audit as route
from SSMProbe.experiments.brute_force_optimal_perm import compute_permutation_rank
from SSMProbe.experiments.mae_source_permutation_audit import audit
from SSMProbe.experiments.token_sensitivity import _precompute_drop_masks, head_forward
from SSMProbe.head import RandomDynamicPermutationHead, RandomFixedPermutationHead, S4RoutingHead


class RecordingBackbone(torch.nn.Module):
    """Reverse patch order on the second clean forward of each route batch."""

    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(config=SimpleNamespace(hidden_size=1))
        self.inputs = []

    def processor(self, images, return_tensors):
        return {"pixel_values": torch.zeros(len(images), 3, 8, 8)}

    def forward(self, pixels):
        assert not self.training
        self.inputs.append(pixels.clone())
        torch.rand(3)  # consume the global stream independently of the noise
        values = torch.arange(196).expand(len(pixels), 196)
        if len(self.inputs) % 4 == 2:
            values = values.flip(1)
        return torch.nn.functional.pad(values, (1, 0)).unsqueeze(-1).float()


class RecordingRouter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, tokens):
        assert not self.training
        self.calls += 1
        scores = tokens.squeeze(-1)
        return tokens, torch.nn.functional.one_hot(scores.long(), 196).float(), scores


def test_two_clean_forwards_and_matched_noise(monkeypatch, tmp_path):
    dataset = [{"image": Image.new("RGB", (101, 89)), "label": 0} for _ in range(3)]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    router = RecordingRouter()
    monkeypatch.setattr(route, "load_trained_sinkhorn_head", lambda path: router)
    monkeypatch.setattr(noise, "load_head", lambda *args: torch.nn.Identity())
    monkeypatch.setattr(noise, "metrics", lambda *args: {})
    backbones = []
    for module, flag in [(route, "--out"), (noise, "--output")]:
        backbone = RecordingBackbone()
        backbones.append(backbone)
        monkeypatch.setattr(module, "build_backbone", lambda cfg: backbone)
        monkeypatch.setattr(module, "load_dataset", lambda *args, **kwargs: dataset)
        output = tmp_path / (flag + ".json")
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "audit",
                "--checkpoint-dir",
                str(tmp_path),
                "--num-samples",
                "3",
                "--batch-size",
                "2",
                "--seed",
                "123",
                flag,
                str(output),
            ],
        )
        module.main()
    result = json.loads((tmp_path / "--out.json").read_text())
    repeat = result["determinism_check"]
    assert repeat["spearman_mean"] == pytest.approx(-1)
    assert repeat["top20_overlap_mean"] == 0
    assert repeat["normalized_expected_position_displacement_mean"] == pytest.approx(98 / 195)
    assert "144 centers" in result["source_aligned_crop_protocol"]
    a, b = [model.inputs for model in backbones]
    assert len(a) == router.calls == 8
    assert len(b) == 4
    generator = torch.Generator().manual_seed(123)
    for i in range(2):
        assert torch.equal(a[4 * i], a[4 * i + 1])
        expected = 0.005 * torch.randn(a[4 * i].shape, generator=generator)
        torch.testing.assert_close(a[4 * i + 3], expected)
        torch.testing.assert_close(b[2 * i + 1], expected)


@pytest.mark.parametrize("g", [14, 16])
def test_crop_sampling_recovers_linear_source_coordinates(g):
    image = Image.new("RGB", (501, 333))
    left, top, right, bottom = route.crop_box(image)
    centers = (torch.arange(g) + 0.5) / g
    y, x = torch.meshgrid(centers, centers, indexing="ij")
    original = (x + y).reshape(1, -1)
    cropped = ((x * (right - left) + left) / image.width + (y * (bottom - top) + top) / image.height).reshape(
        1, -1
    )
    reference, aligned = route.align_crop(original, cropped, [image])
    assert aligned.shape == (1, (g - 2) ** 2)
    torch.testing.assert_close(aligned, reference)


def test_nine_patch_readouts_have_equal_length():
    head = S4RoutingHead(4, 3, state_dim=8).eval()
    shapes = []
    head.s4.register_forward_pre_hook(lambda layer, args: shapes.append(args[0].shape))
    result = compute_permutation_rank(head, torch.randn(1, 9, 4), 0, torch.device("cpu"), num_perms=3)
    assert shapes == [(1, 9, 4), (3, 9, 4)]
    assert result["total_perms_enumerated"] == 3


def test_permutation_readout_matches_direct_decoder():
    torch.manual_seed(42)
    head = S4RoutingHead(4, 3, state_dim=8).eval()
    x = torch.randn(1, 4, 4)
    hard = x[0, torch.tensor(list(itertools.permutations(range(4))))]
    values = head.project(head.s4(hard)[:, -1])[:, 1]
    result = audit(head, x, 1, small=True, samples=0, seed=42)
    assert result["total_permutations"] == 24
    assert result["strictly_better"] == int((values > head(x)[0, 1]).sum())
    assert result["max_hard_permutation_logit"] == pytest.approx(float(values.max().detach()), abs=1e-5)


@pytest.mark.parametrize("kind", [RandomFixedPermutationHead, RandomDynamicPermutationHead])
def test_mask_follows_each_full_random_path(kind):
    torch.manual_seed(42)
    head = kind(4, 3, state_dim=8, patch_count=16).eval()
    x = torch.randn(3, 16, 4)
    masks = _precompute_drop_masks(16, x[..., 0], [2, 5], x.device)
    keep = masks["random", 5]
    assert (keep <= masks["random", 2]).all()
    assert not torch.equal(keep[0], keep[1])
    torch.manual_seed(42)
    paths = (
        head.fixed_perm.expand(3, -1) if kind is RandomFixedPermutationHead else torch.rand(3, 16).argsort(-1)
    )
    filtered = torch.stack([row[p[m[p]]] for row, p, m in zip(x, paths, keep)])
    expected = head.project(head.s4(filtered)[:, -1])
    torch.manual_seed(42)
    torch.testing.assert_close(head_forward(head, x, keep_mask=keep), expected)
