"""Module cài đặt thuật toán Continual Test-Time Domain Adaptation (CoTTA).

File này chứa cài đặt từ đầu (reimplementation) của phương pháp CoTTA (CVPR 2022),
hỗ trợ cơ chế cải tiến Gradient-Guided Restoration (Critique 1) và
Hybrid EMA BatchNorm (Critique 2) phục vụ phân tích phản biện Lab 2.
"""

from copy import deepcopy
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridBatchNorm2d(nn.Module):
    """Lớp BatchNorm2d cải tiến dùng trung bình trượt EMA giữa thống kê nguồn và test batch.

    Khắc phục lỗi sụp đổ thống kê khi batch size nhỏ hoặc luồng dữ liệu Non-i.i.d.
    bằng cách giữ lại thống kê nguồn ban đầu và cập nhật dần với hệ số momentum nhỏ.
    """

    def __init__(self, orig_bn: nn.BatchNorm2d, momentum: float = 0.02) -> None:
        """Khởi tạo từ một lớp nn.BatchNorm2d tiền huấn luyện.

        Args:
            orig_bn (nn.BatchNorm2d): Lớp BatchNorm2d gốc từ mô hình nguồn.
            momentum (float): Tốc độ cập nhật running stats từ batch hiện tại.
        """
        super().__init__()
        self.num_features = orig_bn.num_features
        self.eps = orig_bn.eps
        self.momentum = momentum
        self.update_stats = True

        self.weight = orig_bn.weight
        self.bias = orig_bn.bias
        self.register_buffer("running_mean", orig_bn.running_mean.clone().detach())
        self.register_buffer("running_var", orig_bn.running_var.clone().detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Cập nhật EMA running stats (nếu bật) và chuẩn hóa bằng thống kê đã làm mượt."""
        if self.training and self.update_stats and x.size(0) >= 1:
            with torch.no_grad():
                batch_mean = x.mean(dim=(0, 2, 3))
                batch_var = x.var(dim=(0, 2, 3), unbiased=False)
                self.running_mean.mul_(1.0 - self.momentum).add_(
                    batch_mean, alpha=self.momentum
                )
                self.running_var.mul_(1.0 - self.momentum).add_(
                    batch_var, alpha=self.momentum
                )

        return F.batch_norm(
            x,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            training=False,
            momentum=0.0,
            eps=self.eps,
        )


def replace_bn_with_hybrid(module: nn.Module, momentum: float = 0.02) -> nn.Module:
    """Thay thế toàn bộ nn.BatchNorm2d trong mô hình bằng HybridBatchNorm2d."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, HybridBatchNorm2d(child, momentum=momentum))
        else:
            replace_bn_with_hybrid(child, momentum=momentum)
    return module


def configure_model_for_cotta(
    model: nn.Module, bn_mode: str = "batch", bn_momentum: float = 0.02
) -> nn.Module:
    """Cấu hình mô hình mạng nơ-ron cho Continual Test-Time Adaptation.

    Args:
        model (nn.Module): Mô hình tiền huấn luyện trên miền nguồn.
        bn_mode (str): "batch" (mặc định bài báo, track_running_stats=False) hoặc
            "hybrid" (cải tiến giữ EMA running stats chống sụp đổ Non-i.i.d./batch nhỏ).
        bn_momentum (float): Momentum cập nhật stats khi bn_mode="hybrid".

    Returns:
        nn.Module: Mô hình đã được cấu hình BatchNorm và bật gradient toàn mạng.
    """
    if bn_mode not in ("batch", "hybrid"):
        raise ValueError(f"bn_mode không hợp lệ: {bn_mode}")

    if bn_mode == "hybrid":
        replace_bn_with_hybrid(model, momentum=bn_momentum)

    model.train()
    model.requires_grad_(True)

    if bn_mode == "batch":
        for module in model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
                module.track_running_stats = False
                module.running_mean = None
                module.running_var = None

    return model


def copy_and_freeze_model(model: nn.Module) -> nn.Module:
    """Tạo một bản sao độc lập của mô hình và đóng băng toàn bộ gradient."""
    copied_model = deepcopy(model)
    for param in copied_model.parameters():
        param.detach_()
        param.requires_grad = False
    return copied_model


class CoTTA(nn.Module):
    """Lớp cài đặt thuật toán Continual Test-Time Domain Adaptation (CoTTA)."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        augment_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        ema_alpha: float = 0.999,
        restoration_p: float = 0.01,
        confidence_threshold: float = 0.92,
        num_augmentations: int = 32,
        restoration_mode: str = "random",
        loss_type: str = "ce",
        anchor_model: Optional[nn.Module] = None,
        bn_mode: str = "batch",
    ) -> None:
        """Khởi tạo bộ thích nghi trực tuyến CoTTA."""
        super().__init__()
        if restoration_mode not in ("random", "gradient_guided"):
            raise ValueError(f"restoration_mode không hợp lệ: {restoration_mode}")
        if loss_type not in ("ce", "symmetric_ce"):
            raise ValueError(f"loss_type không hợp lệ: {loss_type}")

        self.student = model
        self.optimizer = optimizer
        self.augment_fn = augment_fn
        self.ema_alpha = ema_alpha
        self.restoration_p = restoration_p
        self.confidence_threshold = confidence_threshold
        self.num_augmentations = num_augmentations
        self.restoration_mode = restoration_mode
        self.loss_type = loss_type
        self.bn_mode = bn_mode

        self.teacher = copy_and_freeze_model(self.student)
        if self.bn_mode == "hybrid":
            for m in self.teacher.modules():
                if isinstance(m, HybridBatchNorm2d):
                    m.update_stats = False

        if anchor_model is not None:
            self.anchor_model = anchor_model
        else:
            self.anchor_model = copy_and_freeze_model(self.student)

        self.source_Param_dict: Dict[str, torch.Tensor] = {
            name: param.data.clone().detach()
            for name, param in self.student.named_parameters()
        }
        self.last_step_stats: Dict[str, float] = {}

    @staticmethod
    def compute_consistency_loss(
        student_logits: torch.Tensor,
        teacher_probs: torch.Tensor,
        loss_type: str = "ce",
    ) -> torch.Tensor:
        """Tính hàm mất mát nhất quán giữa dự đoán của Student và nhãn giả của Teacher."""
        student_log_probs = F.log_softmax(student_logits, dim=1)
        ce_teacher_to_student = -(teacher_probs * student_log_probs).sum(dim=1).mean()

        if loss_type == "ce":
            return ce_teacher_to_student

        student_probs = F.softmax(student_logits, dim=1)
        teacher_log_probs = torch.log(teacher_probs.clamp(min=1e-8))
        ce_student_to_teacher = -(student_probs * teacher_log_probs).sum(dim=1).mean()
        return 0.5 * (ce_teacher_to_student + ce_student_to_teacher)

    @torch.no_grad()
    def generate_pseudo_labels(self, x: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
        """Sinh nhãn giả từ Teacher có kiểm tra ngưỡng tự tin trên mô hình nguồn f_{theta_0}."""
        use_amp = x.is_cuda
        amp_ctx = (
            torch.amp.autocast("cuda", enabled=use_amp)
            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast")
            else torch.cuda.amp.autocast(enabled=use_amp)
        )

        with amp_ctx:
            anchor_logits = self.anchor_model(x).float()
            anchor_probs = F.softmax(anchor_logits, dim=1)
            max_confidences, _ = anchor_probs.max(dim=1)
            mean_source_confidence = float(max_confidences.mean().item())

            direct_teacher_probs = F.softmax(self.teacher(x).float(), dim=1)

            if self.augment_fn is None or self.num_augmentations <= 0:
                return direct_teacher_probs, mean_source_confidence, 0.0

            if mean_source_confidence >= self.confidence_threshold:
                return direct_teacher_probs, mean_source_confidence, 0.0

            aug_probs_sum = torch.zeros_like(direct_teacher_probs)
            for _ in range(self.num_augmentations):
                x_aug = self.augment_fn(x)
                aug_probs_sum += F.softmax(self.teacher(x_aug).float(), dim=1)

            aug_teacher_probs = aug_probs_sum / float(self.num_augmentations)
            return aug_teacher_probs, mean_source_confidence, 1.0

    @torch.no_grad()
    def update_teacher_ema(self) -> None:
        """Cập nhật trọng số (và buffers nếu hybrid BN) cho Teacher bằng EMA."""
        for teacher_param, student_param in zip(
            self.teacher.parameters(), self.student.parameters()
        ):
            teacher_param.data.mul_(self.ema_alpha).add_(
                student_param.data, alpha=1.0 - self.ema_alpha
            )

        if self.bn_mode == "hybrid":
            for t_buf, s_buf in zip(self.teacher.buffers(), self.student.buffers()):
                if t_buf.dtype.is_floating_point:
                    t_buf.data.mul_(0.9).add_(s_buf.data, alpha=0.1)

    @torch.no_grad()
    def apply_stochastic_restoration(self) -> None:
        """Khôi phục một tỷ lệ nhỏ (restoration_p) trọng số Student về trọng số nguồn."""
        if self.restoration_p <= 0.0:
            return

        for name, param in self.student.named_parameters():
            if not param.requires_grad or name not in self.source_Param_dict:
                continue

            source_weight = self.source_Param_dict[name]
            if source_weight.device != param.device:
             source_weight = source_weight.to(param.device)
             self.source_Param_dict[name] = source_weight

            if self.restoration_mode == "random" or param.grad is None:
                mask = torch.empty_like(param.data).bernoulli_(self.restoration_p)
            else:
                grad_mag = param.grad.detach().abs().view(-1)
                num_elements = grad_mag.numel()
                k = max(1, int(round(self.restoration_p * num_elements)))

                if k >= num_elements:
                    mask = torch.ones_like(param.data)
                else:
                    _, smallest_indices = torch.topk(
                        grad_mag, k=k, largest=False, sorted=False
                    )
                    flat_mask = torch.zeros_like(grad_mag)
                    flat_mask.scatter_(0, smallest_indices, 1.0)
                    mask = flat_mask.view_as(param.data)

            param.data.copy_(mask * source_weight + (1.0 - mask) * param.data)

    def forward_and_adapt(self, x: torch.Tensor) -> torch.Tensor:
        """Thực hiện dự đoán trực tuyến và cập nhật thích nghi mô hình trên 1 test batch."""
        self.optimizer.zero_grad()

        teacher_probs, mean_conf, aug_triggered = self.generate_pseudo_labels(x)
        student_logits = self.student(x)
        loss = self.compute_consistency_loss(
            student_logits=student_logits,
            teacher_probs=teacher_probs,
            loss_type=self.loss_type,
        )

        loss.backward()
        self.optimizer.step()
        self.update_teacher_ema()
        self.apply_stochastic_restoration()
        self.optimizer.zero_grad()

        self.last_step_stats = {
            "loss": float(loss.item()),
            "source_confidence": mean_conf,
            "aug_triggered": aug_triggered,
        }
        return teacher_probs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Hàm giao diện chuẩn của nn.Module gọi trực tiếp forward_and_adapt."""
        return self.forward_and_adapt(x)


def build_cotta_from_config(
    model: nn.Module,
    cfg: Dict[str, object],
    augment_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    use_aug: bool = True,
    use_restore: bool = True,
    restoration_mode: str = "random",
    loss_type: str = "ce",
    bn_mode: str = "batch",
    bn_momentum: float = 0.02,
) -> CoTTA:
    """Khởi tạo đối tượng CoTTA từ cấu hình YAML, bảo toàn anchor_model nguồn ở eval()."""
    anchor_model = copy_and_freeze_model(model)
    anchor_model.eval()

    configured_model = configure_model_for_cotta(
        model, bn_mode=bn_mode, bn_momentum=bn_momentum
    )
    optimizer = torch.optim.Adam(
        configured_model.parameters(),
        lr=float(cfg.get("lr", 0.001)),
        betas=(0.9, 0.999),
    )

    effective_num_aug = int(cfg.get("num_aug", 32)) if use_aug else 0
    effective_restore_p = float(cfg.get("restore_p", 0.01)) if use_restore else 0.0

    return CoTTA(
        model=configured_model,
        optimizer=optimizer,
        augment_fn=augment_fn if use_aug else None,
        ema_alpha=float(cfg.get("alpha", 0.999)),
        restoration_p=effective_restore_p,
        confidence_threshold=float(cfg.get("p_th", 0.92)),
        num_augmentations=effective_num_aug,
        restoration_mode=restoration_mode,
        loss_type=loss_type,
        anchor_model=anchor_model,
        bn_mode=bn_mode,
    )