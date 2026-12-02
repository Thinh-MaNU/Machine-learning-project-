# Continual Test-Time Domain Adaptation (CoTTA) — Term Project

Kho mã nguồn thực nghiệm môn **Nhập môn Học máy (Introduction to Machine Learning)** của **Team 3 - Lớp 24KHMT1**.  
Thành viên nhóm 3:  
Nguyễn Minh Khôi - 24127066  
Võ Ngọc Thịnh - 24127246  
Lê Lâm Huy - 24127394

## 1. Thông tin Bài báo (Adopted Paper)
* **Tên bài báo:** Continual Test-Time Domain Adaptation
* **Nơi công bố:** IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022 (CORE A*)
* **Tác giả:** Qin Wang, Olga Fink, Luc Van Gool, Dengxin Dai
* **Official Link:** [CVPR 2022 Open Access](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_Continual_Test-Time_Domain_Adaptation_CVPR_2022_paper.html)
* **ArXiv Link:** [arXiv:2203.13591](https://arxiv.org/abs/2203.13591)

## 2. Lộ trình Thực hiện (Project Milestones)
- [x] **Milestone 1 — Selecting the Paper:** Đăng ký bài báo và khởi tạo kho mã nguồn công khai.
- [x] **Milestone 2 & Lab 1 — Paper Reading & Experimental Reproduction:** Tự cài đặt lại thuật toán CoTTA (Weight-Averaged Teacher, Augmentation-Averaged Pseudo-labels, Stochastic Restoration), tái lập thực nghiệm Core Scope, Sensitivity Sweep và đối chiếu mã nguồn gốc.
- [x] **Milestone 3 & Lab 2 — Critical Analysis & Empirical Demonstration:** Phân tích điểm yếu lý thuyết của bài báo, chứng minh thực nghiệm (Batch Size nhỏ, luồng Non-i.i.d. Dirichlet, Complexity Scaling $\mathcal{O}(N)$, giải pháp Class-Balanced Replay Buffer) và đóng gói Poster A2.

## 3. Cấu trúc Kho mã nguồn
```text
├── README.md                        # Tài liệu tổng quan, hướng dẫn & Bảng ánh xạ W&B (Lab 1 + Lab 2)
├── plan.md                          # Kế hoạch dự kiến ban đầu của nhóm
├── requirements.txt                 # Danh sách thư viện phụ thuộc (Python >= 3.9)
├── configs/
│   ├── default.yaml                 # Cấu hình thực nghiệm CIFAR10-to-CIFAR10C
│   └── cifar100c.yaml               # Cấu hình thực nghiệm CIFAR100-to-CIFAR100C
├── src/
│   ├── __init__.py
│   ├── datasets.py                  # Tự động tải CIFAR10-C / CIFAR100-C từ HF; loader Standard, Gradual & Dirichlet Non-i.i.d.
│   ├── augmentations.py             # Tổ hợp 5 phép Test-Time Augmentation của CoTTA
│   ├── utils.py                     # Cố định seed, tải source model, W&B helper
│   └── cotta.py                     # Tự cài đặt thuật toán CoTTA (hỗ trợ Ablation, Gradient-Guided & Hybrid BN)
├── experiments/
│   ├── reproduce_cifar10c.py        # Lab 1 — Tái lập Bảng 2 (CIFAR10-C & Ablation Study)
│   ├── reproduce_cifar100c.py       # Lab 1 — Tái lập Bảng 4 (CIFAR100-C trên ResNeXt-29)
│   ├── sensitivity_sweep.py         # Lab 1 — Khảo sát độ nhạy p_th, restore_p (Core Scope)
│   ├── compare_original.py          # Lab 1 — Đối chiếu bản sạch vs mã nguồn gốc qinenergy/cotta
│   ├── critique_non_iid.py          # Lab 2 — Phản biện giả định Batch lớn & i.i.d. (Batch Size, Dirichlet & Buffer Fix)
│   ├── critique_complexity.py       # Lab 2 — Phản biện nút cổ chai độ phức tạp O(N) & Latency thực tế
│   └── critique_ablation.py         # Kịch bản phản biện bổ sung (Random vs Gradient-Guided Restoration)
├── outputs/                         # Toàn bộ kết quả JSON và biểu đồ PNG 300 DPI cho Slide & Poster
│   └── figures/
└── notebooks/
    ├── colab_runner.ipynb           # Notebook kiểm thử dữ liệu & Source sanity check trên Colab
    ├── plot_results.ipynb           # Notebook vẽ biểu đồ Lab 1 cho Slide
    └── plot_poster.ipynb            # Notebook xuất bảng link W&B & vẽ biểu đồ Lab 2 cho Poster A2
```

## 4. Cài đặt Môi trường & Giải thích Thư viện
Yêu cầu **Python >= 3.9**.
```bash
git clone https://github.com/Thinh-MaNU/Machine-learning-project-.git
cd Machine-learning-project-
pip install -r requirements.txt
```

**Giải thích các thư viện ngoài danh sách chuẩn (`numpy`, `scipy`, `scikit-learn`, `torch`):**
- `torchvision`: Cung cấp các phép biến đổi ảnh tiêu chuẩn phục vụ Test-Time Augmentation cho CoTTA.
- `robustbench`: Dùng làm công cụ phụ trợ tải kiến trúc và trọng số source pre-trained chuẩn từ bài báo (WideResNet-28 cho CIFAR10, ResNeXt-29 cho CIFAR100).
- `huggingface_hub`: Tự động tải về và giải nén dữ liệu CIFAR10-C / CIFAR100-C trong lúc chạy (programmatic dataset loading).
- `wandb`: Lưu cấu hình, metrics và biểu đồ từng lượt chạy lên dự án công khai Weights & Biases (`huyle1156-hcmus/cotta-reproduction`).
- `pyyaml`, `tqdm`, `matplotlib`: Đọc file cấu hình `.yaml`, hiển thị thanh tiến trình và vẽ biểu đồ phân tích.
- `autoattack`: Gói phụ thuộc bắt buộc của `robustbench` khi nạp các mô hình chuẩn.

## 5. Hướng dẫn Chạy Thực nghiệm
Lưu ý: Bộ dữ liệu `CIFAR-10-C` (`YashP54/cifar10-c`) và `CIFAR-100-C` (`Huyle1156/cifar100-c`) sẽ tự động được tải về từ Hugging Face trong lúc chạy.

```bash
# === LAB 1: TÁI LẬP THỰC NGHIỆM (Core Scope) ===
# 1. Tái lập Bảng 2: CIFAR10-to-CIFAR10C (Ablation: Weight-only, Weight+Aug, Full CoTTA)
python experiments/reproduce_cifar10c.py --config configs/default.yaml --seeds 42

# 2. Tái lập Bảng 4: CIFAR100-to-CIFAR100C (ResNeXt-29)
python experiments/reproduce_cifar100c.py --config configs/cifar100c.yaml --seed 42

# 3. Khảo sát độ nhạy siêu tham số (Sensitivity Sweep thay thế phần lược bỏ Core Scope)
python experiments/sensitivity_sweep.py --config configs/default.yaml --param p_th --values 0.75 0.98
python experiments/sensitivity_sweep.py --config configs/default.yaml --param restore_p --values 0.05 0.1

# 4. Đối chiếu bản sạch (CE theo Eq. 5) vs biến thể Symmetric CE (nhánh ImageNet của code gốc)
python experiments/compare_original.py --config configs/default.yaml --seed 42

# === LAB 2: KIỂM CHỨNG PHẢN BIỆN (Poster A2) ===
# 5. Phá vỡ giả định Batch lớn & i.i.d. + Kiểm chứng Class-Balanced Replay Buffer
python experiments/critique_non_iid.py --config configs/default.yaml --exp all

# 6. Đo độ phức tạp thực tế & đánh đổi Accuracy vs Wall-Clock Latency theo N
python experiments/critique_complexity.py --config configs/default.yaml --n-values 1 4 8 16
```

## 6. Bảng ánh xạ Thực nghiệm Lab 1 (W&B Mapping Table)
Dự án W&B công khai: https://wandb.ai/huyle1156-hcmus/cotta-reproduction

| Thực nghiệm | Script / Notebook | Link W&B Run | Tóm tắt kết quả |
| :--- | :--- | :--- | :--- |
| CIFAR10-C Source Sanity Check | `notebooks/colab_runner.ipynb` | [cifar10-source-check](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/5m9wlthi) | Mean error 43.51% (khớp 43.5% Table 2) |
| CIFAR100-C Source Sanity Check | `notebooks/colab_runner.ipynb` | [cifar100-source-check](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/4qqig06d) | Mean error 46.45% (khớp 46.4% Table 4) |
| CIFAR10-C CoTTA (Weight-avg only) | `experiments/reproduce_cifar10c.py` | [weight_avg_only](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/91dbhath) | Mean error 18.34% (Paper: 18.30%, +0.20%) |
| CIFAR10-C CoTTA (Weight + Aug) | `experiments/reproduce_cifar10c.py` | [weight_and_aug](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/9m2w2ey8) | Mean error 19.33% (Paper: 17.40%, +11.08%) |
| CIFAR10-C CoTTA (Full, CE Eq. 5) | `experiments/reproduce_cifar10c.py` | [full_cotta_ce](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/8kit55s6) | Mean error 17.15% (Paper: 16.20%, +5.87%) |
| CIFAR100-C CoTTA (Full, ResNeXt-29) | `experiments/reproduce_cifar100c.py` | [cifar100c_full_cotta](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/5z82bzl5) | Mean error 31.37% (Paper: 32.50%, -3.49%) |
| Sensitivity Sweep (`p_th = 0.75`) | `experiments/sensitivity_sweep.py` | [sweep_p_th_0.75](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/9thhpvyb) | Mean error 17.49% (0.0% aug triggered) |
| Sensitivity Sweep (`p_th = 0.98`) | `experiments/sensitivity_sweep.py` | [sweep_p_th_0.98](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/zaoavopc) | Mean error 17.43% (99.07% aug triggered) |
| Sensitivity Sweep (`restore_p = 0.05`) | `experiments/sensitivity_sweep.py` | [sweep_restore_0.05](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/nlc5r5kr) | Mean error 17.42% (khôi phục hơi mạnh) |
| Sensitivity Sweep (`restore_p = 0.10`) | `experiments/sensitivity_sweep.py` | [sweep_restore_0.1](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/i73pmako) | Mean error 17.79% (cản trở thích nghi) |
| Đối chiếu hàm loss (Ours Symmetric CE) | `experiments/compare_original.py` | [ours_symmetric_ce](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/7go1891l) | Mean error 16.95% (+4.63% vs 16.20%) |
| Đối chiếu code gốc (`qinenergy/cotta`) | `Official Repo (Colab T4)` | [official_repo_cotta](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/9oygx2c5) | Mean error 16.42% (+1.36% vs 16.20%) |

## 7. Phân tích Phản biện (Mốc 3) & Bảng ánh xạ Thực nghiệm Lab 2 (`tag: lab2`)

### Tóm tắt Phản biện Lý thuyết
- **3 Điểm mạnh có bằng chứng (Lab 1):**
  1. Ngăn tích lũy lỗi dài hạn hiệu quả hơn hẳn TENT (`31.37%` vs `60.9%` trên CIFAR100-C; Stochastic Restore giảm thêm `2.18` điểm % trên CIFAR10-C).
  2. Tái sử dụng trực tiếp mô hình nguồn off-the-shelf đa kiến trúc (`WideResNet-28-10` và `ResNeXt-29`) mà không cần huấn luyện lại.
  3. Cơ chế lọc ngưỡng tự tin $p_{th}$ tránh làm nhiễu mẫu dễ khi chọn hợp lý (`0.92` đạt `17.15%`, vượt `0.75` `17.49%` và `0.98` `17.43%`).
- **2 Hạn chế Lý thuyết trọng tâm & Hướng cải tiến tương ứng (trình bày trên Poster A2):**
  1. **Giả định ẩn Batch lớn & i.i.d.:** Dù bài báo mô tả cập nhật trực tuyến (*"one gradient step per test point"*), CoTTA xóa `running_stats` của BatchNorm và buộc ước lượng trên batch hiện tại ($B=200$). Khi $B$ nhỏ ($B \in \{16, 4, 1\}$), sai số vọt lên `22.68% -> 38.36% -> 90.28%` và chậm gấp `6x` (`23.0s -> 137.8s / 1k imgs`). Trên luồng Non-i.i.d. Dirichlet ($\delta = 100 \to 0.1$), lỗi vọt từ `16.76%` lên `41.80%`.  
     *$\rightarrow$ Hướng cải tiến đã kiểm chứng (**Class-Balanced Replay Buffer**):* Duy trì bộ đệm 200 mẫu cân bằng lớp gần nhất giúp kéo lỗi $B=4$ xuống **`26.16%`** (`-12.20%`) và $\delta=0.1$ xuống **`29.52%`** (`-12.28%`).
  2. **Nút cổ chai độ phức tạp $\mathcal{O}(N)$ & ngưỡng thô chưa hiệu chỉnh:** Tốn tới $35\times$ forward và $3\times$ bộ nhớ; khi giảm $N = 32 \to 8$ thời gian chạy giảm hơn một nửa (`62.45m -> 29.27m`) mà sai số chỉ chênh `0.48` điểm % (`17.15%` vs `17.63%`), trong khi $N=1$ (`21.22%`) tệ hơn cả tắt aug (`17.49%`). Ngoài ra, việc dùng raw softmax max chưa calibrate của $f_{\theta_0}$ làm hại các miền tự tin như `contrast` (`10.70% -> 16.59%`) khi đặt $p_{th}$ cao.  
     *$\rightarrow$ Hướng cải tiến:* **Adaptive Low-Budget Augmentation ($N=8$–$16$) kết hợp Temperature Scaling / Entropy Gating** để hiệu chỉnh ngưỡng trước khi tăng cường dữ liệu.

### Bảng ánh xạ W&B Lab 2 (`tag: lab2`)
| Thực nghiệm (Lab 2) | Script | Link W&B Run | Tóm tắt kết quả |
| :--- | :--- | :--- | :--- |
| Batch Size `B = 200` (5 miền, 500 ảnh/miền) | `experiments/critique_non_iid.py` | [rg96dpg4](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/rg96dpg4) | Mean error: 19.52% (23.0s / 1k imgs) |
| Batch Size `B = 64` | `experiments/critique_non_iid.py` | [h47ow0g9](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/h47ow0g9) | Mean error: 19.88% (26.0s / 1k imgs) |
| Batch Size `B = 16` | `experiments/critique_non_iid.py` | [jstnq69l](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/jstnq69l) | Mean error: 22.68% (33.8s / 1k imgs) |
| Batch Size `B = 4` | `experiments/critique_non_iid.py` | [p6o4ns2q](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/p6o4ns2q) | Mean error: 38.36% (56.2s / 1k imgs) |
| Batch Size `B = 1` (Collapse) | `experiments/critique_non_iid.py` | [msey7ys3](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/msey7ys3) | Mean error: 90.28% (137.8s / 1k imgs, chậm 6x) |
| Dirichlet Non-i.i.d. `delta = 100.0` | `experiments/critique_non_iid.py` | [lzqfl7ei](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/lzqfl7ei) | Mean error: 16.76% (gần i.i.d.) |
| Dirichlet Non-i.i.d. `delta = 1.0` | `experiments/critique_non_iid.py` | [v19lkczg](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/v19lkczg) | Mean error: 22.76% (Entropy: 2.009) |
| Dirichlet Non-i.i.d. `delta = 0.5` | `experiments/critique_non_iid.py` | [fqzon1b8](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/fqzon1b8) | Mean error: 25.38% (Entropy: 1.876) |
| Dirichlet Non-i.i.d. `delta = 0.1` | `experiments/critique_non_iid.py` | [x3z7iliq](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/x3z7iliq) | Mean error: 41.80% (Entropy: 1.259) |
| Buffer Fix tại `B = 4` | `experiments/critique_non_iid.py` | [shnopsir](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/shnopsir) | Mean error: 26.16% (giảm -12.20% so với 38.36%) |
| Buffer Fix tại `delta = 0.1` | `experiments/critique_non_iid.py` | [oiylzaw3](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/oiylzaw3) | Mean error: 29.52% (giảm -12.28% so với 41.80%) |
| Complexity Scaling `N = 1` | `experiments/critique_complexity.py` | [yktyiibv](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/yktyiibv) | Mean error: 21.22% (20.71 phút) |
| Complexity Scaling `N = 4` | `experiments/critique_complexity.py` | [wgleid7b](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/wgleid7b) | Mean error: 18.15% (24.38 phút) |
| Complexity Scaling `N = 8` | `experiments/critique_complexity.py` | [paqe1y98](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/paqe1y98) | Mean error: 17.63% (29.27 phút) |
| Complexity Scaling `N = 16` | `experiments/critique_complexity.py` | [vwv2rkek](https://wandb.ai/huyle1156-hcmus/cotta-reproduction/runs/vwv2rkek) | Mean error: 17.37% (39.04 phút) |