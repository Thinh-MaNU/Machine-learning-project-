import os
import random
import tarfile
from typing import List, Tuple

import numpy as np
import torch
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, TensorDataset

# Thứ tự 15 loại corruption chuẩn theo Bảng 2 và Bảng 4 của bài báo CoTTA
CORRUPTIONS_ORDER: List[str] = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
]


def prepare_dataset_from_hf(repo_id: str, local_dir: str) -> str:
    """Tải tự động dữ liệu CIFAR-C từ Hugging Face và giải nén nếu là file .tar.

    Parameters:
        repo_id (str): ID dataset công khai trên Hugging Face (VD: 'YashP54/cifar10-c').
        local_dir (str): Thư mục cục bộ lưu trữ dữ liệu sau khi tải.

    Returns:
        str: Đường dẫn thư mục thực tế chứa các file .npy (gồm labels.npy và 15 corruptions).
    """
    os.makedirs(local_dir, exist_ok=True)

    for root, _, files in os.walk(local_dir):
        if "labels.npy" in files:
            return root

    print(f"[Datasets] Đang tải tự động từ Hugging Face: {repo_id}...")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=local_dir,
        allow_patterns=["*.npy", "**/*.npy", "*.tar", "*.tar.gz", "*.tgz"],
    )

    for root, _, files in os.walk(local_dir):
        for fname in files:
            if fname.endswith((".tar", ".tar.gz", ".tgz")):
                tar_path = os.path.join(root, fname)
                print(f"[Datasets] Đang giải nén {tar_path}...")
                with tarfile.open(tar_path, "r:*") as tar:
                    tar.extractall(path=local_dir)

    for root, _, files in os.walk(local_dir):
        if "labels.npy" in files:
            return root

    raise FileNotFoundError(
        f"Không tìm thấy labels.npy trong {local_dir} sau khi tải từ {repo_id}."
    )


def load_corruption_arrays(
    data_root: str, corruption: str, severity: int = 5
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Đọc dữ liệu thô (.npy) của một loại corruption ở mức severity xác định.

    Parameters:
        data_root (str): Thư mục chứa các file .npy.
        corruption (str): Tên loại corruption (thuộc CORRUPTIONS_ORDER).
        severity (int): Mức độ nhiễu từ 1 đến 5. Mặc định là 5.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Bộ (images, labels) với ảnh chuẩn hóa [0.0, 1.0].
    """
    if not (1 <= severity <= 5):
        raise ValueError(f"Severity phải nằm trong khoảng [1, 5], nhận được: {severity}")

    img_path = os.path.join(data_root, f"{corruption}.npy")
    lbl_path = os.path.join(data_root, "labels.npy")

    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Thiếu file corruption: {img_path}")
    if not os.path.exists(lbl_path):
        raise FileNotFoundError(f"Thiếu file nhãn: {lbl_path}")

    start_idx = (severity - 1) * 10000
    end_idx = severity * 10000

    images_np = np.load(img_path)[start_idx:end_idx]
    labels_np = np.load(lbl_path)[start_idx:end_idx]

    images_tensor = torch.from_numpy(images_np).permute(0, 3, 1, 2).float() / 255.0
    labels_tensor = torch.from_numpy(labels_np).long()
    return images_tensor, labels_tensor


def load_corruption_dataloader(
    data_root: str,
    corruption: str,
    severity: int = 5,
    batch_size: int = 200,
    shuffle: bool = False,
) -> DataLoader:
    """Tạo PyTorch DataLoader cho một loại corruption và mức severity cụ thể.

    Parameters:
        data_root (str): Thư mục chứa các file .npy.
        corruption (str): Tên loại corruption.
        severity (int): Mức độ nhiễu từ 1 đến 5. Mặc định là 5.
        batch_size (int): Kích thước batch khi suy luận online. Mặc định là 200.
        shuffle (bool): Có xáo trộn dữ liệu hay không. Mặc định là False.

    Returns:
        DataLoader: DataLoader trả về từng batch (images, labels).
    """
    images, labels = load_corruption_arrays(data_root, corruption, severity)
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def get_gradual_sequence(seed: int = 42) -> List[Tuple[str, int]]:
    """Tạo chuỗi (corruption, severity) tăng giảm dần cho thí nghiệm Gradual (Bảng 3).

    Mỗi corruption đi qua chuỗi độ khó 1 -> 2 -> 3 -> 4 -> 5 -> 4 -> 3 -> 2 -> 1
    theo thứ tự 15 loại corruption được xáo trộn ngẫu nhiên bởi seed.

    Parameters:
        seed (int): Seed cố định thứ tự xáo trộn các loại corruption.

    Returns:
        List[Tuple[str, int]]: Danh sách tuần tự các cặp (tên_corruption, severity).
    """
    rng = random.Random(seed)
    shuffled_corruptions = list(CORRUPTIONS_ORDER)
    rng.shuffle(shuffled_corruptions)

    severities = [1, 2, 3, 4, 5, 4, 3, 2, 1]
    sequence: List[Tuple[str, int]] = []
    for corr in shuffled_corruptions:
        for sev in severities:
            sequence.append((corr, sev))
    return sequence


def load_subset_corruption_dataloader(
    data_root: str,
    corruption: str,
    severity: int = 5,
    batch_size: int = 200,
    max_samples: int = 500,
) -> DataLoader:
    """Nạp một tập con cố định gồm max_samples ảnh đầu tiên cho thí nghiệm Batch Size.

    Giúp so sánh công bằng các kích thước batch B ∈ {200, 64, 16, 4, 1} trên cùng dữ liệu
    mà vẫn đảm bảo thời gian chạy khả thi ở B = 1.

    Parameters:
        data_root (str): Thư mục chứa các file .npy.
        corruption (str): Tên loại corruption.
        severity (int): Mức độ nhiễu từ 1 đến 5. Mặc định là 5.
        batch_size (int): Kích thước mỗi batch kiểm thử.
        max_samples (int): Số lượng ảnh lấy mỗi miền (mặc định: 500).

    Returns:
        DataLoader: DataLoader chứa max_samples ảnh đầu tiên của miền.
    """
    images, labels = load_corruption_arrays(data_root, corruption, severity)
    images = images[:max_samples]
    labels = labels[:max_samples]
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)


def load_dirichlet_non_iid_dataloader(
    data_root: str,
    corruption: str,
    severity: int = 5,
    batch_size: int = 200,
    delta: float = 0.1,
    num_slots: int = 50,
    seed: int = 42,
) -> DataLoader:
    """Sắp xếp lại luồng dữ liệu theo phân phối Dirichlet Non-i.i.d. (lệch lớp cục bộ).

    Giữ nguyên toàn bộ 10.000 mẫu của miền nhưng phân bổ các lớp vào num_slots chặng liên tiếp
    dựa trên vector tỷ lệ lấy mẫu từ Dir(delta). Giá trị delta càng nhỏ thì các batch liên tiếp
    càng mất cân bằng lớp nghiêm trọng (tương quan nhãn theo thời gian).

    Parameters:
        data_root (str): Thư mục chứa các file .npy.
        corruption (str): Tên loại corruption.
        severity (int): Mức độ nhiễu từ 1 đến 5.
        batch_size (int): Kích thước mỗi batch.
        delta (float): Tham số tập trung của phân phối Dirichlet (VD: 100.0, 1.0, 0.5, 0.1).
        num_slots (int): Số chặng chia luồng dữ liệu (mặc định: 50 -> ~200 ảnh/chặng).
        seed (int): Seed cố định cho quá trình chia dữ liệu.

    Returns:
        DataLoader: DataLoader trả về luồng ảnh Non-i.i.d. nối tiếp.
    """
    images, labels = load_corruption_arrays(data_root, corruption, severity)
    labels_np = labels.numpy()
    num_classes = int(labels_np.max()) + 1
    rng = np.random.default_rng(seed)

    slots: List[List[int]] = [[] for _ in range(num_slots)]
    for cls_id in range(num_classes):
        cls_indices = np.where(labels_np == cls_id)[0]
        rng.shuffle(cls_indices)

        proportions = rng.dirichlet(np.repeat(delta, num_slots))
        split_points = (np.cumsum(proportions)[:-1] * len(cls_indices)).astype(int)
        cls_splits = np.split(cls_indices, split_points)

        for slot_idx, chunk in enumerate(cls_splits):
            slots[slot_idx].extend(chunk.tolist())

    ordered_indices: List[int] = []
    for slot in slots:
        rng.shuffle(slot)
        ordered_indices.extend(slot)

    idx_tensor = torch.tensor(ordered_indices, dtype=torch.long)
    dataset = TensorDataset(images[idx_tensor], labels[idx_tensor])
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)


def compute_stream_balance_stats(loader: DataLoader, num_classes: int = 10) -> Tuple[float, float]:
    """Đo mức độ đa dạng lớp trung bình trên mỗi batch trong một DataLoader.

    Parameters:
        loader (DataLoader): DataLoader cần thống kê.
        num_classes (int): Tổng số lớp phân loại (mặc định: 10 cho CIFAR-10-C).

    Returns:
        Tuple[float, float]: (Số lớp trung bình xuất hiện trong 1 batch, Entropy nhãn trung bình/batch).
    """
    unique_counts: List[int] = []
    entropies: List[float] = []
    for _, y in loader:
        counts = torch.bincount(y, minlength=num_classes).float()
        unique_counts.append(int((counts > 0).sum().item()))
        probs = counts / counts.sum().clamp(min=1.0)
        probs = probs[probs > 0]
        ent = float(-(probs * torch.log(probs)).sum().item())
        entropies.append(ent)
    return float(np.mean(unique_counts)), float(np.mean(entropies))