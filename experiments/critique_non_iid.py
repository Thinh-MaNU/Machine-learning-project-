"""Kịch bản Phản biện 2 (Lab 2): Phá vỡ giả định Batch lớn & phân phối i.i.d.

Bao gồm 3 thí nghiệm chứng minh giả định ẩn của CoTTA và kiểm chứng hướng khắc phục:
1. batch_size: Giảm dần B ∈ {200, 64, 16, 4, 1} trên 5 miền đại diện (500 ảnh/miền).
2. dirichlet: Luồng dữ liệu Non-i.i.d. Dir(delta) với delta ∈ {100.0, 1.0, 0.5, 0.1}.
3. hybrid_fix: Đánh giá Hybrid EMA BatchNorm (bn_mode='hybrid') tại B=4 và delta=0.1.
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

import src.datasets as ds_module
import src.utils as utils_module
from experiments.reproduce_cifar10c import load_source_model_compat
from src.augmentations import build_cotta_augmenter
from src.cotta import build_cotta_from_config

REPRESENTATIVE_CORRUPTIONS: List[str] = [
    "gaussian_noise",
    "defocus_blur",
    "snow",
    "contrast",
    "jpeg_compression",
]


def evaluate_stream(
    base_model: torch.nn.Module,
    domain_loaders: List[Tuple[str, DataLoader]],
    cfg: Dict[str, object],
    device: torch.device,
    run_name: str,
    tags: List[str],
    bn_mode: str = "batch",
    bn_momentum: float = 0.02,
    seed: int = 42,
    extra_config: Dict[str, object] = None,
    use_wandb: bool = True,
) -> Dict[str, object]:
    """Chạy đánh giá CoTTA trên chuỗi domain_loaders, đo Error Rate và Wall-clock time."""
    utils_module.set_seed(seed)
    augment_fn = build_cotta_augmenter(image_size=32)
    adapter = build_cotta_from_config(
        model=copy.deepcopy(base_model),
        cfg=cfg,
        augment_fn=augment_fn,
        use_aug=True,
        use_restore=True,
        restoration_mode="random",
        loss_type="ce",
        bn_mode=bn_mode,
        bn_momentum=bn_momentum,
    ).to(device)

    run_cfg = {**cfg, "bn_mode": bn_mode, "seed": seed, **(extra_config or {})}
    if use_wandb and WANDB_AVAILABLE:
        wandb.init(
            entity=str(cfg.get("wandb_entity", "huyle1156-hcmus")),
            project=str(cfg.get("wandb_project", "cotta-reproduction")),
            name=run_name,
            tags=tags,
            config=run_cfg,
            reinit=True,
        )

    per_domain: Dict[str, float] = {}
    t_start = time.perf_counter()
    total_images_seen = 0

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

        total_images_seen += total
        err_rate = 100.0 * incorrect / max(1, total)
        per_domain[domain_name] = round(err_rate, 2)
        print(f"  [{run_name}] ({step_idx:02d}/{len(domain_loaders):02d}) {domain_name:18s}: {err_rate:.2f}%")

        if use_wandb and WANDB_AVAILABLE:
            wandb.log({"corruption_idx": step_idx, "error_rate": err_rate})

    elapsed_sec = time.perf_counter() - t_start
    sec_per_1k = elapsed_sec / max(1e-6, total_images_seen / 1000.0)
    mean_err = float(np.mean(list(per_domain.values())))

    if use_wandb and WANDB_AVAILABLE:
        wandb.log({
            "mean_error_rate": mean_err,
            "wall_clock_sec": elapsed_sec,
            "sec_per_1k_images": sec_per_1k,
        })
        wandb.finish()

    return {
        "run_name": run_name,
        "bn_mode": bn_mode,
        "mean_error": round(mean_err, 2),
        "wall_clock_sec": round(elapsed_sec, 2),
        "sec_per_1k_images": round(sec_per_1k, 2),
        "per_corruption": per_domain,
    }


def run_batch_size_experiment(
    base_model: torch.nn.Module,
    cfg: Dict[str, object],
    data_root: str,
    device: torch.device,
    batch_sizes: List[int],
    max_samples: int,
    seed: int,
    use_wandb: bool,
) -> List[Dict[str, object]]:
    """Thí nghiệm 2A: Đo độ suy giảm khi thu nhỏ kích thước batch B."""
    print(f"\n=== THÍ NGHIỆM LAB 2A: BATCH SIZE DEGRADATION ({batch_sizes}, {max_samples} ảnh/miền) ===")
    all_res = []
    for bs in batch_sizes:
        run_cfg = {**cfg, "batch_size": bs}
        loaders = [
            (
                corr,
                ds_module.load_subset_corruption_dataloader(
                    data_root=data_root,
                    corruption=corr,
                    severity=int(cfg.get("severity", 5)),
                    batch_size=bs,
                    max_samples=max_samples,
                ),
            )
            for corr in REPRESENTATIVE_CORRUPTIONS
        ]
        res = evaluate_stream(
            base_model=base_model,
            domain_loaders=loaders,
            cfg=run_cfg,
            device=device,
            run_name=f"lab2_batch_size_B{bs}_seed{seed}",
            tags=["lab2", "critique-2", "batch-size"],
            bn_mode="batch",
            seed=seed,
            extra_config={"exp": "batch_size_degradation", "max_samples_per_domain": max_samples},
            use_wandb=use_wandb,
        )
        res["batch_size"] = bs
        all_res.append(res)
        print(f"==> B={bs}: Mean Error = {res['mean_error']:.2f}% | Time = {res['wall_clock_sec']:.1f}s")
    return all_res


def run_dirichlet_experiment(
    base_model: torch.nn.Module,
    cfg: Dict[str, object],
    data_root: str,
    device: torch.device,
    deltas: List[float],
    seed: int,
    use_wandb: bool,
) -> List[Dict[str, object]]:
    """Thí nghiệm 2B: Đo độ suy giảm trên luồng Non-i.i.d. Dirichlet qua 15 miền."""
    print(f"\n=== THÍ NGHIỆM LAB 2B: NON-I.I.D. DIRICHLET STREAM (deltas={deltas}) ===")
    bs = int(cfg.get("batch_size", 200))
    all_res = []
    for delta in deltas:
        loaders = []
        unique_cls_stats = []
        entropy_stats = []
        for corr in ds_module.CORRUPTIONS_ORDER:
            loader = ds_module.load_dirichlet_non_iid_dataloader(
                data_root=data_root,
                corruption=corr,
                severity=int(cfg.get("severity", 5)),
                batch_size=bs,
                delta=delta,
                num_slots=50,
                seed=seed,
            )
            u_cls, ent = ds_module.compute_stream_balance_stats(loader, num_classes=10)
            unique_cls_stats.append(u_cls)
            entropy_stats.append(ent)
            loaders.append((corr, loader))

        avg_u_cls = round(float(np.mean(unique_cls_stats)), 2)
        avg_ent = round(float(np.mean(entropy_stats)), 3)
        print(f"\n>>> Chạy delta={delta} | Trung bình {avg_u_cls} lớp/batch | Label Entropy={avg_ent} <<<")

        res = evaluate_stream(
            base_model=base_model,
            domain_loaders=loaders,
            cfg=cfg,
            device=device,
            run_name=f"lab2_dirichlet_delta{delta}_seed{seed}",
            tags=["lab2", "critique-2", "dirichlet-non-iid"],
            bn_mode="batch",
            seed=seed,
            extra_config={
                "exp": "dirichlet_non_iid",
                "dirichlet_delta": delta,
                "avg_unique_classes_per_batch": avg_u_cls,
                "avg_label_entropy": avg_ent,
            },
            use_wandb=use_wandb,
        )
        res["delta"] = delta
        res["avg_unique_classes_per_batch"] = avg_u_cls
        res["avg_label_entropy"] = avg_ent
        all_res.append(res)
        print(f"==> delta={delta}: Mean Error = {res['mean_error']:.2f}%")
    return all_res


def run_hybrid_fix_experiment(
    base_model: torch.nn.Module,
    cfg: Dict[str, object],
    data_root: str,
    device: torch.device,
    max_samples_bs: int,
    seed: int,
    use_wandb: bool,
) -> Dict[str, object]:
    """Thí nghiệm 2C: Kiểm chứng Hybrid EMA BatchNorm giải quyết Hạn chế 2 tại B=4 và delta=0.1."""
    print("\n=== THÍ NGHIỆM LAB 2C: KIỂM CHỨNG HYBRID EMA BATCHNORM ===")

    # Fix trên Batch Size nhỏ B=4
    loaders_b4 = [
        (
            corr,
            ds_module.load_subset_corruption_dataloader(
                data_root=data_root,
                corruption=corr,
                severity=int(cfg.get("severity", 5)),
                batch_size=4,
                max_samples=max_samples_bs,
            ),
        )
        for corr in REPRESENTATIVE_CORRUPTIONS
    ]
    res_b4_hybrid = evaluate_stream(
        base_model=base_model,
        domain_loaders=loaders_b4,
        cfg={**cfg, "batch_size": 4},
        device=device,
        run_name=f"lab2_hybrid_bn_B4_seed{seed}",
        tags=["lab2", "critique-2", "hybrid-fix"],
        bn_mode="hybrid",
        bn_momentum=0.01,
        seed=seed,
        extra_config={"exp": "hybrid_fix_b4", "bn_momentum": 0.01},
        use_wandb=use_wandb,
    )

    # Fix trên luồng Non-i.i.d. Dirichlet delta=0.1
    loaders_d01 = [
        (
            corr,
            ds_module.load_dirichlet_non_iid_dataloader(
                data_root=data_root,
                corruption=corr,
                severity=int(cfg.get("severity", 5)),
                batch_size=int(cfg.get("batch_size", 200)),
                delta=0.1,
                num_slots=50,
                seed=seed,
            ),
        )
        for corr in ds_module.CORRUPTIONS_ORDER
    ]
    res_d01_hybrid = evaluate_stream(
        base_model=base_model,
        domain_loaders=loaders_d01,
        cfg=cfg,
        device=device,
        run_name=f"lab2_hybrid_bn_delta0.1_seed{seed}",
        tags=["lab2", "critique-2", "hybrid-fix"],
        bn_mode="hybrid",
        bn_momentum=0.05,
        seed=seed,
        extra_config={"exp": "hybrid_fix_delta0.1", "bn_momentum": 0.05},
        use_wandb=use_wandb,
    )

    return {"hybrid_b4": res_b4_hybrid, "hybrid_delta_0.1": res_d01_hybrid}


def main() -> None:
    """Điểm khởi chạy toàn bộ thực nghiệm Phản biện 2 (Critique 2)."""
    parser = argparse.ArgumentParser(description="Lab 2 Critique 2: Batch Size & Non-i.i.d. Dirichlet")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--exp", type=str, default="all", choices=["batch_size", "dirichlet", "hybrid_fix", "all"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[200, 64, 16, 4, 1])
    parser.add_argument("--deltas", type=float, nargs="+", default=[100.0, 1.0, 0.5, 0.1])
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    cfg = utils_module.load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = ds_module.prepare_dataset_from_hf(
        str(cfg.get("hf_repo_id", "YashP54/cifar10-c")),
        str(cfg.get("data_dir", "./data/cifar10c")),
    )
    base_model = load_source_model_compat(cfg, device)
    Path("outputs").mkdir(exist_ok=True)

    if args.exp in ("batch_size", "all"):
        bs_res = run_batch_size_experiment(
            base_model, cfg, data_root, device, args.batch_sizes, args.max_samples, args.seed, not args.no_wandb
        )
        with open("outputs/lab2_batch_size.json", "w", encoding="utf-8") as f:
            json.dump(bs_res, f, indent=2, ensure_ascii=False)

    if args.exp in ("dirichlet", "all"):
        dir_res = run_dirichlet_experiment(
            base_model, cfg, data_root, device, args.deltas, args.seed, not args.no_wandb
        )
        with open("outputs/lab2_dirichlet.json", "w", encoding="utf-8") as f:
            json.dump(dir_res, f, indent=2, ensure_ascii=False)

    if args.exp in ("hybrid_fix", "all"):
        fix_res = run_hybrid_fix_experiment(
            base_model, cfg, data_root, device, args.max_samples, args.seed, not args.no_wandb
        )
        with open("outputs/lab2_hybrid_fix.json", "w", encoding="utf-8") as f:
            json.dump(fix_res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()