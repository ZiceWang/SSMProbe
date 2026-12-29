"""Central settings for source-grid/full-scan training protocols."""
from SSMProbe.experiments.backbone_ablation import make_config

SEEDS = (42, 43, 44, 45, 46)
SCAN_HEADS = {"vmamba_4dir", "diag_4dir", "snake_4dir"}
HEADS = SCAN_HEADS | {"raster", "random_fixed_perm", "random_dynamic_perm", "bidirectional_gru"}
MAE_SCAN_ROOT = "checkpoints_mae_order_fullscan_7head"
BACKBONE_SCAN_ROOT = "checkpoints_backbone_fullscan_3head"
DATA = {
    "cub": ("Donghyun99/CUB-200-2011", "test", 100, 500),
    "cars": ("tanganke/stanford_cars", "test", 100, 500),
    "imagenet": ("ILSVRC/imagenet-1k", "validation", 5, 2000),
}
BACKBONES = {
    "vit-mae": "facebook/vit-mae-base",
    "beit": "microsoft/beit-base-patch16-224-pt22k-ft22k",
    "vit": "google/vit-base-patch16-224",
    "dinov2": "facebook/dinov2-base",
}


def fullscan_config(dataset, backbone, seed, heads, output_root, workers=4):
    """Build one independent run in the training order used for shared features."""
    hf, split, epochs, eval_steps = DATA[dataset]
    selected = set(heads)
    if not selected or selected - HEADS:
        raise ValueError(f"Choose scan heads from {sorted(HEADS)}")
    cfg = make_config(dataset, hf, "train", split, backbone, BACKBONES[backbone],
                      seed, epochs=epochs, output_root=output_root)
    cfg.heads = [h for h in cfg.heads if h.name in selected]
    cfg.dataset.num_workers = workers
    cfg.training.eval_steps = eval_steps
    return cfg
