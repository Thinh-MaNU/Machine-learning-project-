"""Kịch bản thực nghiệm Phản biện 1 (Lab 2): Phân tích Stochastic Restoration.

So sánh chế độ khôi phục ngẫu nhiên đồng nhất (Random Bernoulli) với chế độ
Gradient-Guided Restoration tại các mức p ∈ {0.01, 0.05, 0.1}.
"""

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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


def evaluate_continual_stream(
    base_model: nn.Module,
    domain_loaders: List[Tuple[str, DataLoader]],
    cfg: Dict[str, object],
    device: torch.device,
    restoration_p: float,
    restoration_mode: str,
    seed: int = 42,
    use_wandb: bool = True,
) -> Dict[str, object]:
    """Chạy đánh giá CoTTA với chế độ khôi phục chỉ định và bảo toàn anchor_model eval()."""
    utils_module.set_seed(seed)

    run_cfg = copy.deepcopy(cfg)
    run_cfg["restore_p"] = restoration_p

    augment_fn = build_cotta_augmenter(image_size=32)
    cotta_adapter = build_cotta_from_config(
        model=copy.deepcopy(base_model),
        cfg=run_cfg,
        augment_fn=augment_fn,
        use_aug=True,
        use_restore=restoration_p > 0.0,
        restoration_mode=restoration_mode,
        loss_type="ce",
    ).to(device)

    run_name = f"lab2_critique1_{restoration_mode}_p{restoration_p}_seed{seed}"
    if use_wandb and WANDB_AVAILABLE:
        wandb.init(
            entity=str(cfg.get("wandb_entity", "huyle1156-hcmus")),
            project=str(cfg.get("wandb_project", "cotta-reproduction")),
            name=run_name,
            group="lab2_critique1_restoration",
            tags=["lab2", "critique-1", restoration_mode],
            config={
                **run_cfg,
                "experiment": "critique_1_restoration",
                "restoration_mode": restoration_mode,
                "restoration_p": restoration_p,
                "seed": seed,
            },
            reinit=True,
        )

    domain_errors: Dict[str, float] = {}
    for domain_idx, (domain_name, loader) in enumerate(domain_loaders):
        total_samples = 0
        total_incorrect = 0

        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            probs = cotta_adapter.forward_and_adapt(images)
            predictions = probs.argmax(dim=1)
            total_incorrect += int((predictions != labels).sum().item())
            total_samples += int(labels.size(0))

        error_rate = 100.0 * total_incorrect / max(1, total_samples)
        domain_errors[domain_name] = round(error_rate, 2)
        print(f"  [{restoration_mode} | p={restoration_p}] ({domain_idx + 1:02d}/{len(domain_loaders):02d}) {domain_name:18s}: {error_rate:.2f}%")

        if use_wandb and WANDB_AVAILABLE:
            wandb.log({
                "corruption_idx": domain_idx + 1,
                "domain_error_rate": error_rate,
            })

    mean_error = float(np.mean(list(domain_errors.values())))
    if use_wandb and WANDB_AVAILABLE:
        wandb.log({"mean_error_rate": mean_error})
        wandb.finish()

    return {
        "restoration_mode": restoration_mode,
        "restoration_p": restoration_p,
        "seed": seed,
        "mean_error": round(mean_error, 2),
        "per_corruption": domain_errors,
    }


def create_smoke_test_environment() -> Tuple[nn.Module, List[Tuple[str, DataLoader]]]:
    """Tạo mô hình nhẹ và dữ liệu giả lập để kiểm thử nhanh không cần tải CIFAR-10-C."""
    dummy_model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(16, 10),
    )
    loaders: List[Tuple[str, DataLoader]] = []
    for domain in ["gaussian_noise", "defocus_blur", "fog"]:
        x = torch.rand(64, 3, 32, 32)
        y = torch.randint(0, 10, (64,))
        loaders.append((domain, DataLoader(TensorDataset(x, y), batch_size=32, shuffle=False)))
    return dummy_model, loaders


def main() -> None:
    """Điều phối chạy so sánh Random vs Gradient-Guided Restoration."""
    parser = argparse.ArgumentParser(description="Lab 2 Critique 1: Stochastic Restoration")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--modes", type=str, nargs="+", default=["gradient_guided"], choices=["random", "gradient_guided"])
    parser.add_argument("--p-values", type=float, nargs="+", default=[0.01, 0.05, 0.1])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.smoke_test:
        print("[Smoke Test] Kiểm thử nhanh critique_ablation.py...")
        cfg = {"lr": 0.001, "alpha": 0.999, "p_th": 0.92, "num_aug": 2}
        base_model, domain_loaders = create_smoke_test_environment()
        use_wandb = False
    else:
        cfg = utils_module.load_config(args.config)
        base_model = load_source_model_compat(cfg, device)
        domain_loaders = load_domain_loaders_compat(cfg)
        use_wandb = not args.no_wandb

    results = []
    for mode in args.modes:
        for p in args.p_values:
            for s in args.seeds:
                res = evaluate_continual_stream(
                    base_model=base_model,
                    domain_loaders=domain_loaders,
                    cfg=cfg,
                    device=device,
                    restoration_p=p,
                    restoration_mode=mode,
                    seed=s,
                    use_wandb=use_wandb,
                )
                results.append(res)
                print(f"==> Mode: {mode} | p={p} | Mean Error: {res['mean_error']:.2f}%")

    if not args.smoke_test:
        Path("outputs").mkdir(exist_ok=True)
        with open("outputs/lab2_restoration.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()