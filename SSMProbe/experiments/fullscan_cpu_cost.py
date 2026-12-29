"""Interleaved CPU timing of completed full-grid scan heads."""

import argparse
import json
import platform
import random
import statistics
import time
from pathlib import Path
import torch
from SSMProbe.experiments.token_sensitivity import head_forward, load_head
from SSMProbe.experiments.settings import BACKBONE_SCAN_ROOT


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path(BACKBONE_SCAN_ROOT))
    parser.add_argument("--out-dir", type=Path, default=Path("results/scan_interventions"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = random.Random(42)
    jobs = []
    dest = args.out_dir
    dest.mkdir(parents=True, exist_ok=True)
    for ds in ("cub", "cars"):
        for bb in ("beit", "vit", "dinov2"):
            n = 256 if bb == "dinov2" else 196
            for h in ("vmamba_4dir", "diag_4dir", "snake_4dir"):
                path = args.output_root / f"{ds}_{bb}/s42/{h}"
                head, _ = load_head(path, 768, 200 if ds == "cub" else 196, n, device="cpu")
                jobs.append(
                    {
                        "key": f"{ds}_{bb}",
                        "name": h,
                        "head": head,
                        "x": torch.randn(1, n, 768),
                        "n": n,
                        "times": [],
                    }
                )
    for job in jobs:
        for _ in range(5):
            head_forward(job["head"], job["x"])
    for _ in range(30):
        order = list(range(len(jobs)))
        rng.shuffle(order)
        for i in order:
            j = jobs[i]
            start = time.perf_counter()
            head_forward(j["head"], j["x"])
            j["times"].append(1000 * (time.perf_counter() - start))
    for key in dict.fromkeys(j["key"] for j in jobs):
        result = {
            "torch": torch.__version__,
            "device": "cpu",
            "processor": platform.processor(),
            "threads": 4,
            "batch": 1,
            "dtype": "float32",
            "warmups": 5,
            "repetitions": 30,
            "timing_order": "seed-42 interleaved randomized rounds across all 18 heads",
            "heads": {},
        }
        for j in jobs:
            if j["key"] != key:
                continue
            result["heads"][j["name"]] = {
                "parameters": sum(p.numel() for p in j["head"].parameters()),
                "patch_visits": 4 * j["n"],
                "median_ms": statistics.median(j["times"]),
                "sample_std_ms": statistics.stdev(j["times"]),
            }
        (dest / f"{key}_cost.json").write_text(json.dumps(result, indent=2) + "\n")
        print(key, result["heads"], flush=True)


if __name__ == "__main__":
    main()
