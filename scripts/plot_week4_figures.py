"""Tạo các biểu đồ huấn luyện và so sánh Greedy vs Beam Search từ dữ liệu JSON thật."""

import math
from pathlib import Path
import sys
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import ROOT, read_json


def _configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    style = "seaborn-v0_8-whitegrid"
    plt.style.use(style if style in plt.style.available else "default")


def resolve_existing_path(*candidates: Optional[Path]) -> Optional[Path]:
    """Trả về đường dẫn đầu tiên tồn tại trong danh sách ứng viên."""
    for path in candidates:
        if path is not None and Path(path).is_file():
            return Path(path)
    return None


def load_score(path: Path) -> float:
    """Đọc điểm SacreBLEU từ file JSON kết quả chấm chính thức."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file kết quả: {path}")
    data = read_json(path)
    if not isinstance(data, dict) or "bleu" not in data:
        raise ValueError(f"File JSON thiếu trường 'bleu': {path}")
    value = float(data["bleu"])
    if not math.isfinite(value):
        raise ValueError(f"Giá trị BLEU không hợp lệ trong {path}: {value}")
    return value


def load_history(path: Path) -> list[dict]:
    """Đọc lịch sử từng epoch từ file history.json."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file lịch sử huấn luyện: {path}")
    data = read_json(path)
    if not isinstance(data, list) or not data:
        raise ValueError(f"File history.json rỗng hoặc sai định dạng: {path}")
    for row in data:
        if not isinstance(row, dict) or "epoch" not in row or "dev_bleu" not in row:
            raise ValueError(f"Mục history thiếu 'epoch' hoặc 'dev_bleu': {path}")
    return sorted(data, key=lambda row: int(row["epoch"]))


def plot_loss_curves(history_path: Path, out_path: Path) -> None:
    """Vẽ đường cong Train/Dev Loss của Transformer Seed 42 từ history.json."""
    _configure_matplotlib()
    history = load_history(history_path)
    epochs = [int(row["epoch"]) for row in history]
    train_losses = [float(row["train_loss"]) for row in history]
    dev_losses = [float(row["dev_loss"]) for row in history]

    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, train_losses, marker="o", linewidth=2.2, color="#1f77b4", label="Train Loss (Cross Entropy)")
    plt.plot(epochs, dev_losses, marker="s", linewidth=2.2, color="#ff7f0e", linestyle="--", label="Dev Loss (tst2012)")
    plt.title("Đường cong hàm mất mát (Loss Convergence Curve) - Transformer (Seed 42)", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Loss (Label Smoothing = 0.1)", fontsize=11)
    plt.xticks(epochs)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"-> Đã tạo {out_path}")


def plot_bleu_curve(history_path: Path, out_path: Path) -> None:
    """Vẽ tiến trình Dev BLEU theo epoch của Transformer Seed 42 từ history.json."""
    _configure_matplotlib()
    history = load_history(history_path)
    epochs = [int(row["epoch"]) for row in history]
    dev_bleus = [float(row["dev_bleu"]) for row in history]
    best_row = max(history, key=lambda row: float(row["dev_bleu"]))
    best_epoch = int(best_row["epoch"])
    best_bleu = float(best_row["dev_bleu"])

    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, dev_bleus, marker="^", linewidth=2.2, color="#2ca02c", label="Validation SacreBLEU (tst2012)")
    plt.axhline(
        y=best_bleu,
        color="#d62728",
        linestyle=":",
        label=f"Best Checkpoint: {best_bleu:.2f} BLEU (Epoch {best_epoch})",
    )
    plt.title("Tiến trình hội tụ chỉ số BLEU trên tập Dev (IWSLT'15 En-Vi)", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("SacreBLEU", fontsize=11)
    plt.xticks(epochs)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"-> Đã tạo {out_path}")


def plot_decoding_comparison(
    tr_greedy_path: Path,
    tr_beam_path: Path,
    out_path: Path,
    *,
    seq_greedy_path: Optional[Path] = None,
    seq_beam_path: Optional[Path] = None,
) -> None:
    """Vẽ biểu đồ cột đối chiếu Greedy vs Beam Search (k=4) từ các file JSON kết quả."""
    _configure_matplotlib()
    labels: list[str] = []
    scores: list[float] = []
    colors: list[str] = []

    if seq_greedy_path is not None and seq_greedy_path.is_file():
        labels.append("Seq2seq\nGreedy")
        scores.append(load_score(seq_greedy_path))
        colors.append("#f39c12")
    if seq_beam_path is not None and seq_beam_path.is_file():
        labels.append("Seq2seq\nBeam4 (k=4)")
        scores.append(load_score(seq_beam_path))
        colors.append("#e67e22")

    tr_g = load_score(tr_greedy_path)
    tr_b = load_score(tr_beam_path)
    labels.extend(["Transformer\nGreedy", "Transformer\nBeam4 (k=4)"])
    scores.extend([tr_g, tr_b])
    colors.extend(["#4a90e2", "#2ecc71"])

    plt.figure(figsize=(max(6.2, 1.8 * len(labels)), 4.6))
    bars = plt.bar(labels, scores, width=0.5, color=colors, edgecolor="black", linewidth=1.1)
    plt.ylabel("SacreBLEU trên tập Test (tst2013)", fontsize=11)
    ymin = max(0.0, math.floor(min(scores) - 2.0))
    ymax = math.ceil(max(scores) + 2.0)
    plt.ylim(ymin, ymax)
    plt.title("Đối chiếu Greedy Search vs Beam Search (k=4, α=0.6) — Seed 42", fontsize=12, fontweight="bold", pad=12)

    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + 0.25,
            f"{yval:.2f}",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"-> Đã tạo {out_path}")


def main() -> None:
    figures_dir = ROOT / "reports/figures"
    history_path = ROOT / "reports/transformer_seed42/history.json"
    scores_dir = ROOT / "reports/transformer_seed42/scores"

    plot_loss_curves(history_path, figures_dir / "loss_curves.png")
    plot_bleu_curve(history_path, figures_dir / "bleu_curve.png")

    seq_greedy = resolve_existing_path(ROOT / "reports/seq2seq_b16_seed42/test_score.json")
    seq_beam = resolve_existing_path(
        ROOT / "reports/seq2seq_b16_seed42/test_beam4_score.json",
        ROOT / "runs/seq2seq_b16_seed42/test_beam4_score.json",
    )
    plot_decoding_comparison(
        scores_dir / "transformer-42.test.json",
        scores_dir / "transformer-42-beam4.test.json",
        figures_dir / "decoding_comparison.png",
        seq_greedy_path=seq_greedy,
        seq_beam_path=seq_beam,
    )


if __name__ == "__main__":
    main()
