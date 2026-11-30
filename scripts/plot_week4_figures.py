"""Tạo các biểu đồ trực quan hóa phục vụ báo cáo khoa học theo chuẩn ACL (Tuần 4 & Tuần 5)."""

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from src.data import ROOT

reports_dir = ROOT / "reports/figures"
reports_dir.mkdir(parents=True, exist_ok=True)

# Cấu hình font chữ và giao diện đẹp mắt cho báo cáo
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

epochs = list(range(1, 13))
train_losses = [6.3133, 4.5545, 3.8744, 3.5618, 3.3923, 3.2813, 3.2015, 3.1402, 3.0910, 3.0501, 3.0157, 2.9863]
dev_losses = [4.9934, 4.0817, 3.6920, 3.5403, 3.4568, 3.3984, 3.3548, 3.3337, 3.3148, 3.2895, 3.2848, 3.2665]
dev_bleus = [2.77, 13.51, 18.76, 20.36, 21.83, 22.64, 23.11, 23.82, 23.63, 24.20, 23.88, 24.40]

# --- HÌNH 1: ĐƯỜNG CONG HUẤN LUYỆN (TRAINING & DEV LOSS) ---
plt.figure(figsize=(7, 4.5))
plt.plot(epochs, train_losses, marker="o", linewidth=2.2, color="#1f77b4", label="Train Loss (Cross Entropy)")
plt.plot(epochs, dev_losses, marker="s", linewidth=2.2, color="#ff7f0e", linestyle="--", label="Dev Loss (tst2012)")
plt.title("Đường cong hàm mất mát (Loss Convergence Curve) - Transformer", fontsize=12, fontweight="bold", pad=12)
plt.xlabel("Epoch", fontsize=11)
plt.ylabel("Loss (Label Smoothing = 0.1)", fontsize=11)
plt.xticks(epochs)
plt.legend(frameon=True, fontsize=10)
plt.tight_layout()
plt.savefig(reports_dir / "loss_curves.png", dpi=300)
plt.close()
print("-> Đã tạo reports/figures/loss_curves.png")

# --- HÌNH 2: TIẾN TRÌNH DEV BLEU THEO EPOCH ---
plt.figure(figsize=(7, 4.5))
plt.plot(epochs, dev_bleus, marker="^", linewidth=2.2, color="#2ca02c", label="Validation SacreBLEU (tst2012)")
plt.axhline(y=24.40, color="#d62728", linestyle=":", label="Best Checkpoint: 24.40 BLEU (Epoch 12)")
plt.title("Tiến trình hội tụ chỉ số BLEU trên tập Dev (IWSLT'15 En-Vi)", fontsize=12, fontweight="bold", pad=12)
plt.xlabel("Epoch", fontsize=11)
plt.ylabel("SacreBLEU", fontsize=11)
plt.xticks(epochs)
plt.legend(frameon=True, fontsize=10)
plt.tight_layout()
plt.savefig(reports_dir / "bleu_curve.png", dpi=300)
plt.close()
print("-> Đã tạo reports/figures/bleu_curve.png")

# --- HÌNH 3: SO SÁNH GREEDY VS BEAM SEARCH (k=4) ---
plt.figure(figsize=(6, 4.5))
strategies = ["Greedy Search\n(beam=1)", "Beam Search\n(beam=4, LP=0.6)"]
scores = [27.34, 28.03]
colors = ["#4a90e2", "#50e3c2"]

bars = plt.bar(strategies, scores, width=0.45, color=colors, edgecolor="black", linewidth=1.2)
plt.ylabel("SacreBLEU trên tập Test (tst2013)", fontsize=11)
plt.ylim(25.0, 29.0)
plt.title("Hiệu quả của Beam Search so với Greedy Search\n(Mô hình Transformer - Đề tài 8)", fontsize=12, fontweight="bold", pad=12)

# Ghi chú giá trị trên đầu cột
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.12, f"{yval:.2f} BLEU", ha="center", va="bottom", fontsize=11, fontweight="bold")

plt.text(0.5, 27.65, "+0.69 BLEU", ha="center", va="center", fontsize=11, color="#d9534f", fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.3", fc="#fdf7e7", ec="#d9534f", lw=1.5))

plt.tight_layout()
plt.savefig(reports_dir / "decoding_comparison.png", dpi=300)
plt.close()
print("-> Đã tạo reports/figures/decoding_comparison.png")
