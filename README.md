# SSMProbe

**Learning Dynamic Evidence Routes for Vision Transformer Probing**

**Accepted by [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/156006).**

Zice Wang and Zhenyu Zhang

[![NeurIPS 2026 Accepted](https://img.shields.io/badge/NeurIPS_2026-Accepted-68468C?style=flat-square)](https://neurips.cc/virtual/2026/poster/156006)
[![arXiv](https://img.shields.io/badge/arXiv-2605.00915v3-B31B1B?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.00915v3)
[![Code](https://img.shields.io/badge/Code-GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/ZiceWang/SSMProbe)
[![Project page](https://img.shields.io/badge/Project_Page-Website-2563EB?style=flat-square&logo=react&logoColor=white)](https://zicewang.github.io/SSMProbe/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=FFD43B)](#environment)

SSMProbe learns a Sinkhorn route through the patch tokens of a frozen vision transformer and reads that sequence with a diagonal S4 decoder. The fixed sequential coefficients make route organization and readout behavior inspectable.

## Repository layout

```text
SSMProbe/
  backbone/       Frozen MAE, BEiT, DINOv2, and supervised ViT backbones
  config.py       Dataset, backbone, routing, head, and training configuration
  dataset/        Dataset loading and feature extraction
  experiments/    Training, ablations, and diagnostic programs
  head/           Probe heads and deterministic scan orders
  plotting/       Visualization programs
  routing/        Differentiable token-routing operators
  trainer/        Probe training and evaluation
  utils/          FLOP analysis
s4/               Local torch-s4 implementation and tests
scripts/          Result summaries and plotting utilities
tests/            Offline scan and checkpoint tests
```

The [project homepage](https://zicewang.github.io/SSMProbe/) uses React and Vite. The `feat/project-page` branch contains its source. GitHub Pages serves the compiled site from `docs/pages`.

## Environment

Use Python 3.10 or later. The scan experiments used PyTorch 2.5.1 with CUDA 12.4 and Transformers 4.48.3. From the repository root, create a virtual environment with [uv](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e ./s4
```

Choose a [PyTorch and torchvision build](https://pytorch.org/get-started/locally/) for your hardware. Hugging Face supplies the datasets and pretrained backbones. ImageNet requires authorized dataset access. Keep credentials in your local environment.

## Full-grid scan experiments

Run [the scan training program](SSMProbe/experiments/mae_order_retrain.py) from the repository root. Each run shares one frozen backbone across its heads. The [experiment settings](SSMProbe/experiments/settings.py) specify the model IDs, dataset splits and training schedule.

```sh
# MAE on ImageNet, CUB and Stanford Cars
for dataset in imagenet cub cars; do
  python -m SSMProbe.experiments.mae_order_retrain \
    --dataset "$dataset" --backbone vit-mae --seeds 42,43,44,45,46 \
    --output-root checkpoints_mae_order_fullscan_7head
done

# BEiT, supervised ViT and DINOv2 on CUB and Stanford Cars
for backbone in beit vit dinov2; do
  for dataset in cub cars; do
    python -m SSMProbe.experiments.mae_order_retrain \
      --dataset "$dataset" --backbone "$backbone" --seeds 42,43,44,45,46 \
      --heads vmamba_4dir,diag_4dir,snake_4dir \
      --output-root checkpoints_backbone_fullscan_3head
  done
done
```

For a single run, select one dataset, one backbone and `--seeds 42`. MAE trains seven heads together, including raster, fixed and dynamic random permutations, and a bidirectional GRU. The other three backbones train the three four-direction heads together. Keep these groups intact when reproducing the reported results because the heads share a random number stream.

### What each scan reads

Raster visits the source grid once in row-major order. VMamba-style, diagonal and snake scans each use [four complete paths](SSMProbe/head/__init__.py). Each patch appears exactly once per path. The paths share one S4 layer. The classifier receives the average of their four terminal states.

| Backbone | Patch grid | Patches per path | Patch visits per four-direction head |
|---|---|---:|---:|
| MAE, BEiT, supervised ViT | 14 × 14 | 196 | 784 |
| DINOv2 base | 16 × 16 | 256 | 1,024 |

The [MAE wrapper](SSMProbe/backbone/impl/mae.py) sets `mask_ratio=0` and restores the patch features to source-grid order with `ids_restore`. The CLS token stays separate. The scan program checks every path before training and records the `_full` order mode in each four-direction head's configuration.

### Training and evaluation

The protocol uses batch size 256, learning rate 0.001, zero weight decay, bfloat16 backbone features and float32 heads. ImageNet runs for five epochs and CUB and Stanford Cars for 100. Evaluation uses the final checkpoint. Under `<output-root>/<dataset>_<backbone>/s<seed>/`, each run saves `protocol.json`, per-head configurations and checkpoints, and `completed.json` with evaluation metrics.

Aggregate accuracy uses the mean and sample standard deviation over valid seeds. The DINOv2/CUB VMamba-style run with seed 44 had non-finite loss, so its reported aggregate uses the other four seeds.

## Additional experiments

`main_experiment` runs the wider 25-epoch ImageNet probe comparison. `backbone_ablation` trains the broader set of probe heads on CUB and Stanford Cars. Both use full-grid four-direction paths. Use the scan commands above for the head groups and schedules in the scan tables.

```sh
python -m SSMProbe.experiments.main_experiment --help
python -m SSMProbe.experiments.backbone_ablation --help
python scripts/analyze_token_sensitivity.py --dataset cub --backbone dinov2 --seed 42
python -m SSMProbe.experiments.probe_budget_audit
```

The sensitivity analysis loads local checkpoints and applies each source-patch mask in the order of each path. The budget audit runs on CPU and writes parameter and operation counts to `results/probe-budget/`. Datasets, model weights and generated outputs are separate from the source distribution.

## Offline tests

These tests exercise scan geometry, MAE source order, masked traversals, a training step, checkpoint reload and the bundled S4 implementation. They use synthetic inputs and a small, randomly initialized MAE model.

```sh
uv pip install pytest
python -m pytest -q tests s4/tests
```

## Citation

```bibtex
@article{wang2026learning,
  title   = {Learning Dynamic Evidence Routes for Vision Transformer Probing},
  author  = {Wang, Zice and Zhang, Zhenyu},
  journal = {arXiv preprint arXiv:2605.00915},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.00915v3}
}
```
