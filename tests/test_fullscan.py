"""Offline checks for source-grid extraction, traversal, training and evaluation."""

import json
from types import SimpleNamespace

import pytest
import torch

from SSMProbe.backbone.impl.mae import MAEBackbone
from SSMProbe.experiments import mae_order_retrain as scans
from SSMProbe.experiments.backbone_ablation import make_config
from SSMProbe.experiments.backbone_ablation_2 import make_backbone_ablation_config
from SSMProbe.experiments.main_experiment import make_main_config
from SSMProbe.experiments.settings import BACKBONES, DATA, HEADS, SCAN_HEADS, fullscan_config
from SSMProbe.experiments.token_sensitivity import eval_dropping, load_head
from SSMProbe.head import S4MultiscanHead, make_multiscan_perms


@pytest.mark.parametrize("n", [196, 256])
@pytest.mark.parametrize("mode", sorted(SCAN_HEADS))
def test_complete_paths(n, mode):
    paths = make_multiscan_perms(n, mode + "_full")
    assert len(paths) == 4
    for path, named in zip(paths, make_multiscan_perms(n, mode), strict=True):
        assert torch.equal(path, named)
        assert torch.equal(path.sort().values, torch.arange(n))
    assert torch.equal(paths[0].flip(0), paths[1])
    assert torch.equal(paths[2].flip(0), paths[3])


@pytest.mark.parametrize(("mode", "first", "second"), [
    ("vmamba_4dir", [0, 1, 2, 3, 4, 5, 6, 7, 8], [0, 3, 6, 1, 4, 7, 2, 5, 8]),
    ("snake_4dir", [0, 1, 2, 5, 4, 3, 6, 7, 8], [0, 3, 6, 7, 4, 1, 2, 5, 8]),
    ("diag_4dir", [0, 1, 3, 2, 4, 6, 5, 7, 8], [2, 1, 5, 0, 4, 8, 3, 7, 6]),
])
def test_path_geometry(mode, first, second):
    paths = make_multiscan_perms(9, mode)
    assert [p.tolist() for p in paths] == [first, first[::-1], second, second[::-1]]


def test_invalid_grids_and_paths():
    for n in (-1, 0, 195):
        with pytest.raises(ValueError):
            make_multiscan_perms(n, "vmamba_4dir_full")
    with pytest.raises(ValueError):
        make_multiscan_perms(196, "unsupported")
    head = S4MultiscanHead(4, 2, 8)
    with pytest.raises(ValueError, match="four scan paths"):
        head(torch.ones(1, 196, 4), [torch.arange(14)] * 4)


def test_mae_restores_each_sample_and_keeps_cls():
    tokens = torch.arange(20).reshape(2, 5, 2)
    ids = torch.tensor([[1, 3, 2, 0], [2, 0, 1, 3]])
    output = SimpleNamespace(last_hidden_state=tokens, ids_restore=ids)
    wrapper = SimpleNamespace(model=lambda pixel_values: output)
    result = MAEBackbone.forward(wrapper, torch.empty(2))
    assert torch.equal(result[:, 0], tokens[:, 0])
    assert torch.equal(result[0, 1:], tokens[0, [2, 4, 3, 1]])
    assert torch.equal(result[1, 1:], tokens[1, [3, 1, 2, 4]])
    output.last_hidden_state = tokens[:, :-1]
    with pytest.raises(RuntimeError, match="all MAE patches"):
        MAEBackbone.forward(wrapper, torch.empty(2))


def test_scan_training_settings():
    args = ("cub", DATA["cub"][0], "train", "test", "beit", BACKBONES["beit"])
    configs = [make_main_config(), make_config(*args, seed=42), make_backbone_ablation_config(*args)]
    for backbone in BACKBONES:
        for dataset in DATA:
            heads = HEADS if backbone == "vit-mae" else SCAN_HEADS
            cfg = fullscan_config(dataset, backbone, 42, heads, "output")
            assert cfg.training.epochs == (5 if dataset == "imagenet" else 100)
            assert cfg.training.lr == 0.001 and cfg.training.weight_decay == 0
            assert cfg.dataset.batch_size == 256
            assert {spec.name for spec in cfg.heads} == heads
            configs.append(cfg)
    for cfg in configs:
        modes = {h.name: h.order_mode for h in cfg.heads if h.head_type == "s4_multiscan"}
        assert modes == {name: name + "_full" for name in SCAN_HEADS}
    configs[1].heads[0].out_dim = 200
    assert make_config(*args, seed=43).heads[0].out_dim == -1


@pytest.mark.parametrize("mode", sorted(SCAN_HEADS))
def test_shared_decoder_and_source_patch_drops(mode):
    torch.manual_seed(42)
    head = S4MultiscanHead(4, 3, 8, order_mode=mode + "_full")
    x = torch.randn(2, 16, 4, requires_grad=True)
    keep = torch.ones(2, 16, dtype=torch.bool)
    keep[0, [2, 7]] = False
    keep[1, [0, 9]] = False
    paths = make_multiscan_perms(16, mode)
    states = []
    for p in paths:
        seq = torch.stack([sample[p[mask[p]]] for sample, mask in zip(x, keep)])
        states.append(head.s4(seq)[:, -1])
    expected = head.project(torch.stack(states).mean(0))
    actual = head(x, keep_mask=keep)
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad[~keep]) == 0
    labels = expected.detach().argmax(1)
    scores = eval_dropping(head, x.detach(), x[:, 0].detach(), labels, {("keep", 2): keep}, bs=1)
    assert scores[("keep", 2)] == 1.0


@pytest.mark.parametrize(("backbone", "n"), [("vit-mae", 196), ("dinov2", 256)])
def test_training_and_checkpoint_roundtrip(tmp_path, monkeypatch, backbone, n):
    """Run one optimizer step on synthetic features without network or GPU access."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.manual_seed(3)
    x = torch.randn(2, n, 8)
    batch = ({"labels": torch.tensor([0, 1])}, (x, x[:, 0]))

    class Extractor:
        train_ds = [0, 1]
        train_loader = [batch]
        test_ds = None

        def train_batches(self):
            return iter(self.train_loader)

        eval_batches = train_batches

    model = torch.nn.Identity()
    model.patch_count, model.embed_dim = n, 8
    monkeypatch.setattr(scans, "build_backbone", lambda cfg: model)
    monkeypatch.setattr(scans, "FeatureExtractor", lambda *args, **kwargs: Extractor())

    def config():
        cfg = fullscan_config("cub", backbone, 42, SCAN_HEADS, tmp_path, workers=0)
        cfg.training.epochs = 1
        cfg.training.disable_tqdm = True
        cfg.dataset.out_dim = 3
        return cfg

    scans.train_one(config(), "cub")
    root = tmp_path / f"cub_{backbone}" / "s42"
    protocol = json.loads((root / "protocol.json").read_text())
    assert protocol["scans"] == "four_full_grid_permutations_v1"
    assert protocol["checkpoint_selection"] == "final"
    result = json.loads((root / "completed.json").read_text())
    assert result["patch_count"] == n
    for name in SCAN_HEADS:
        head, saved = load_head(root / name, 8, 3, n, device="cpu")
        assert head.order_mode == saved["order_mode"] == name + "_full"
        logits = head(x)
        assert logits.shape == (2, 3) and torch.isfinite(logits).all()
        loss = torch.nn.functional.cross_entropy(logits, batch[0]["labels"])
        assert loss.item() == pytest.approx(result["metrics"][name]["loss"])
    scans.train_one(config(), "cub")
    different = config()
    different.heads.pop()
    with pytest.raises(RuntimeError, match="Different protocol"):
        scans.train_one(different, "cub")


def test_mae_on_unmasked_local_transformer(monkeypatch):
    """Compare to a reference forward with explicitly ordered MAE noise."""
    from transformers import ViTMAEConfig, ViTMAEModel
    from SSMProbe.backbone.impl import mae

    torch.manual_seed(1)
    model = ViTMAEModel(ViTMAEConfig(
        image_size=28, patch_size=2, hidden_size=32, num_hidden_layers=1,
        num_attention_heads=4, intermediate_size=64,
    ))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(mae.AutoImageProcessor, "from_pretrained", lambda *args: None)
    monkeypatch.setattr(mae.ViTMAEModel, "from_pretrained", lambda *args: model)
    wrapper = MAEBackbone(precision="fp32").eval()
    pixels = torch.randn(2, 3, 28, 28)
    noise = torch.arange(196).float().repeat(2, 1)
    with torch.no_grad():
        reference = model(pixel_values=pixels, noise=noise).last_hidden_state
        assert reference.shape == (2, 197, 32)
        assert wrapper.patch_count == 196
        for _ in range(2):
            torch.testing.assert_close(wrapper(pixels), reference, rtol=1e-5, atol=1e-5)
