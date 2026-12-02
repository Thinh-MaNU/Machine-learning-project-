"""Kịch bản Phản biện 3 (Lab 2): Đo độ phức tạp thực tế & đánh đổi Hiệu năng - Độ trễ theo N.

Chạy CoTTA trên CIFAR-10-C với số lượng phép tăng cường N ∈ {1, 4, 8, 16} (đối chiếu cùng N=0 và N=32),
đo tổng thời gian chạy thực tế (wall-clock time) và ms/batch để kiểm chứng nút cổ chai O(N).
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

import src.utils as utils_module
from experiments.reproduce_cifar10c import (
    load_domain_loaders_compat,
    load_source_model_compat,
)
from src.augmentations import build_cotta_augmenter
from src.cotta import build_cotta_from_config


def main() -> None:
    """Chạy Scaling Run cho num_aug N và lưu thời gian suy luận thực tế."""
    parser = argparse.ArgumentParser(description="Lab 2 Critique 3: Complexity Scaling over N")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--n-values", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    cfg = utils_module.load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model = load_source_model_compat(cfg, device)
    domain_loaders = load_domain_loaders_compat(cfg)

    all_results: List[Dict[str, object]] = []
    for n_aug in args.n_values:
        utils_module.set_seed(args.seed)
        run_cfg = {**cfg, "num_aug": n_aug}
        augment_fn = build_cotta_augmenter(image_size=32) if n_aug > 0 else None
        adapter = build_cotta_from_config(
            model=copy.deepcopy(base_model),
            cfg=run_cfg,
            augment_fn=augment_fn,
            use_aug=n_aug > 0,
            use_restore=True,
            restoration_mode="random",
            loss_type="ce",
        ).to(device)

        use_wandb = (not args.no_wandb) and WANDB_AVAILABLE
        if use_wandb:
            wandb.init(
                entity=str(cfg.get("wandb_entity", "huyle1156-hcmus")),
                project=str(cfg.get("wandb_project", "cotta-reproduction")),
                name=f"lab2_complexity_N{n_aug}_seed{args.seed}",
                tags=["lab2", "critique-3", "complexity"],
                config={**run_cfg, "exp": "complexity_scaling_N"},
                reinit=True,
            )

        per_domain: Dict[str, float] = {}
        t_start = time.perf_counter()
        total_batches = 0

        for step_idx, (domain_name, loader) in enumerate(domain_loaders, start=1):
            incorrect = 0
            total = 0
            for images, labels in loader:
                images = images.to(device)
                labels = labels.to(device)
                probs = adapter.forward_and_adapt(images)
                preds = probs.argmax(dim=1)
                incorrect += int((preds != labels).sum().item())
                total += int(labels.size(0))
                total_batches += 1

            err_rate = 100.0 * incorrect / max(1, total)
            per_domain[domain_name] = round(err_rate, 2)
            if use_wandb:
                wandb.log({"corruption_idx": step_idx, "error_rate": err_rate})

        elapsed_sec = time.perf_counter() - t_start
        ms_per_batch = 1000.0 * elapsed_sec / max(1, total_batches)
        mean_err = float(np.mean(list(per_domain.values())))
        print(f"[Complexity N={n_aug:2d}] Mean Error: {mean_err:.2f}% | Total: {elapsed_sec/60.0:.2f} min ({ms_per_batch:.1f} ms/batch)")

        if use_wandb:
            wandb.log({
                "mean_error_rate": mean_err,
                "wall_clock_min": elapsed_sec / 60.0,
                "ms_per_batch": ms_per_batch,
            })
            wandb.finish()

        all_results.append({
            "num_aug": n_aug,
            "mean_error": round(mean_err, 2),
            "wall_clock_sec": round(elapsed_sec, 2),
            "ms_per_batch": round(ms_per_batch, 2),
            "per_corruption": per_domain,
        })

    Path("outputs").mkdir(exist_ok=True)
    with open("outputs/lab2_complexity.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()