"""Kịch bản Phản biện 2 (Lab 2): Phá vỡ giả định Batch lớn & phân phối i.i.d.

Bao gồm 3 thí nghiệm chứng minh giả định ẩn của CoTTA và kiểm chứng hướng khắc phục:
1. batch_size: Giảm dần B ∈ {200, 64, 16, 4, 1} trên 5 miền đại diện (500 ảnh/miền).
2. dirichlet: Luồng dữ liệu Non-i.i.d. Dir(delta) với delta ∈ {100.0, 1.0, 0.5, 0.1}.
3. buffer_fix_b4 / buffer_fix_d01: Kiểm chứng Class-Balanced Replay Buffer tại B=4 và delta=0.1.
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


class ClassBalancedBuffer:
    """Bộ nhớ đệm cân bằng lớp lưu tối đa capacity ảnh không nhãn gần nhất."""

    def __init__(self, capacity: int = 200, num_classes: int = 10) -> None:
        self.capacity = capacity
        self.num_classes = num_classes
        self.per_class: Dict[int, List[torch.Tensor]] = {c: [] for c in range(num_classes)}

    def __len__(self) -> int:
        return sum(len(v) for v in self.per_class.values())

    def add_batch(self, images: torch.Tensor, probs: torch.Tensor) -> None:
        preds = probs.argmax(dim=1)
        imgs_cpu = images.detach().cpu()
        for i in range(imgs_cpu.size(0)):
            cls_id = int(preds[i].item())
            self.per_class[cls_id].append(imgs_cpu[i])
            if len(self) > self.capacity:
                fullest_cls = max(range(self.num_classes), key=lambda c: len(self.per_class[c]))
                self.per_class[fullest_cls].pop(0)

    def sample_balanced(self, max_items: int = 200) -> Optional[torch.Tensor]:
        if len(self) == 0:
            return None
        target = min(max_items, len(self))
        collected: List[torch.Tensor] = []
        idx_per_cls = {c: 0 for c in range(self.num_classes)}
        while len(collected) < target:
            added_any = False
            for c in range(self.num_classes):
                items = self.per_class[c]
                if idx_per_cls[c] < len(items):
                    collected.append(items[-1 - idx_per_cls[c]])
                    idx_per_cls[c] += 1
                    added_any = True
                    if len(collected) >= target:
                        break
            if not added_any:
                break
        return torch.stack(collected, dim=0)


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
    extra_config: Optional[Dict[str, object]] = None,
    use_wandb: bool = True,
) -> Dict[str, object]:
    """Chạy đánh giá CoTTA chuẩn trên chuỗi domain_loaders."""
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


def evaluate_with_balanced_buffer(
    base_model: torch.nn.Module,
    domain_loaders: List[Tuple[str, DataLoader]],
    cfg: Dict[str, object],
    device: torch.device,
    run_name: str,
    adapt_every: int = 32,
    eval_chunk_size: int = 32,
    buffer_capacity: int = 200,
    seed: int = 42,
    fast_eval: bool = False,
    use_wandb: bool = True,
) -> Dict[str, object]:
    """Đánh giá CoTTA kết hợp Class-Balanced Replay Buffer chống sụp đổ Batch nhỏ/Non-i.i.d."""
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
        bn_mode="batch",
    ).to(device)

    buffer = ClassBalancedBuffer(capacity=buffer_capacity, num_classes=10)
    if use_wandb and WANDB_AVAILABLE:
        wandb.init(
            entity=str(cfg.get("wandb_entity", "huyle1156-hcmus")),
            project=str(cfg.get("wandb_project", "cotta-reproduction")),
            name=run_name,
            tags=["lab2", "critique-2", "buffer-fix"],
            config={
                **cfg,
                "fix": "class_balanced_buffer",
                "adapt_every": adapt_every,
                "fast_eval": fast_eval,
                "seed": seed,
            },
            reinit=True,
        )

    per_domain: Dict[str, float] = {}
    t_start = time.perf_counter()
    total_images_seen = 0
    new_since_adapt = 0

    for step_idx, (domain_name, loader) in enumerate(domain_loaders, start=1):
        incorrect = 0
        total = 0
        for images, labels in loader:
            for start in range(0, images.size(0), eval_chunk_size):
                x_c = images[start : start + eval_chunk_size].to(device)
                y_c = labels[start : start + eval_chunk_size].to(device)

                x_buf = buffer.sample_balanced(max_items=buffer_capacity - x_c.size(0))
                with torch.no_grad():
                    if x_buf is not None and x_buf.size(0) >= 16:
                        x_eval = torch.cat([x_c, x_buf.to(device)], dim=0)
                        if fast_eval:
                            probs_all = torch.softmax(adapter.teacher(x_eval).float(), dim=1)
                        else:
                            probs_all, _, _ = adapter.generate_pseudo_labels(x_eval)
                        probs_c = probs_all[: x_c.size(0)]
                    else:
                        if fast_eval:
                            probs_c = torch.softmax(adapter.teacher(x_c).float(), dim=1)
                        else:
                            probs_c, _, _ = adapter.generate_pseudo_labels(x_c)

                preds_c = probs_c.argmax(dim=1)
                incorrect += int((preds_c != y_c).sum().item())
                total += int(y_c.size(0))
                total_images_seen += int(y_c.size(0))

                buffer.add_batch(x_c, probs_c)
                new_since_adapt += int(x_c.size(0))

                if new_since_adapt >= adapt_every and len(buffer) >= 16:
                    x_adapt = buffer.sample_balanced(max_items=buffer_capacity)
                    if x_adapt is not None:
                        adapter.forward_and_adapt(x_adapt.to(device))
                    new_since_adapt = 0

        err_rate = 100.0 * incorrect / max(1, total)
        per_domain[domain_name] = round(err_rate, 2)
        print(f"  [{run_name}] ({step_idx:02d}/{len(domain_loaders):02d}) {domain_name:18s}: {err_rate:.2f}%")
        if use_wandb and WANDB_AVAILABLE:
            wandb.log({"corruption_idx": step_idx, "error_rate": err_rate})

    elapsed_sec = time.perf_counter() - t_start
    sec_per_1k = elapsed_sec / max(1e-6, total_images_seen / 1000.0)
    mean_err = float(np.mean(list(per_domain.values())))

    if use_wandb and WANDB_AVAILABLE:
        wandb.log({"mean_error_rate": mean_err, "wall_clock_sec": elapsed_sec, "sec_per_1k_images": sec_per_1k})
        wandb.finish()

    return {
        "run_name": run_name,
        "fix": "class_balanced_buffer",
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


def main() -> None:
    """Điểm khởi chạy toàn bộ thực nghiệm Phản biện 2 (Critique 2)."""
    parser = argparse.ArgumentParser(description="Lab 2 Critique 2: Batch Size & Non-i.i.d. Dirichlet")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--exp",
        type=str,
        default="all",
        choices=["batch_size", "dirichlet", "buffer_fix_b4", "buffer_fix_d01", "all"],
    )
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

    if args.exp in ("buffer_fix_b4", "all"):
        loaders_b4 = [
            (
                corr,
                ds_module.load_subset_corruption_dataloader(
                    data_root=data_root, corruption=corr, severity=int(cfg.get("severity", 5)),
                    batch_size=4, max_samples=args.max_samples,
                ),
            )
            for corr in REPRESENTATIVE_CORRUPTIONS
        ]
        res_b4 = evaluate_with_balanced_buffer(
            base_model=base_model, domain_loaders=loaders_b4, cfg={**cfg, "batch_size": 4},
            device=device, run_name=f"lab2_buffer_fix_B4_seed{args.seed}",
            adapt_every=32, eval_chunk_size=4, seed=args.seed, fast_eval=False, use_wandb=not args.no_wandb,
        )
        with open("outputs/lab2_buffer_fix_b4.json", "w", encoding="utf-8") as f:
            json.dump(res_b4, f, indent=2, ensure_ascii=False)
        print(f"==> Buffer Fix B=4: Mean Error = {res_b4['mean_error']:.2f}% (trước fix: 38.36%)")

    if args.exp in ("buffer_fix_d01", "all"):
        loaders_d01 = [
            (
                corr,
                ds_module.load_dirichlet_non_iid_dataloader(
                    data_root=data_root, corruption=corr, severity=int(cfg.get("severity", 5)),
                    batch_size=int(cfg.get("batch_size", 200)), delta=0.1, num_slots=50, seed=args.seed,
                ),
            )
            for corr in ds_module.CORRUPTIONS_ORDER
        ]
        res_d01 = evaluate_with_balanced_buffer(
            base_model=base_model, domain_loaders=loaders_d01, cfg=cfg,
            device=device, run_name=f"lab2_buffer_fix_delta0.1_seed{args.seed}",
            adapt_every=200, eval_chunk_size=50, seed=args.seed, fast_eval=True, use_wandb=not args.no_wandb,
        )
        with open("outputs/lab2_buffer_fix_d01.json", "w", encoding="utf-8") as f:
            json.dump(res_d01, f, indent=2, ensure_ascii=False)
        print(f"==> Buffer Fix delta=0.1: Mean Error = {res_d01['mean_error']:.2f}% (trước fix: 41.80%)")


if __name__ == "__main__":
    main()