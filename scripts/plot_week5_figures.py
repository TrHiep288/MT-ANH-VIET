"""Tạo biểu đồ trực quan hóa Tuần 5 phục vụ Báo cáo nháp ACL (Đề tài 8).

1. `reports/figures/length_bleu.png`: So sánh SacreBLEU theo 5 khoảng độ dài câu nguồn.
2. `reports/figures/attention_heatmap_sample.png`: Bản đồ nhiệt Cross-Attention (4 heads trung bình tại tầng Decoder cuối).
"""

import json
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure

from src.data import ROOT, read_json
from src.models import Transformer
from src.tokenizer import EOS, SharedTokenizer

HEATMAP_FONT_STACK = ["DejaVu Sans", "Arial", "Segoe UI", "sans-serif"]
_DEFAULT_XLABEL = "Từ nguồn tiếng Anh (Source BPE Tokens)"
_DEFAULT_YLABEL = "Từ đích tiếng Việt được dự đoán (Predicted Target Tokens)"


def _format_attention_value(value: float) -> str:
    """Định dạng trọng số attention 2 chữ số thập phân (ví dụ .65, 1.00)."""
    text = f"{value:.2f}"
    if value < 0.995 and text.startswith("0."):
        return text[1:]
    return text


def render_attention_heatmap(
    source_tokens,
    target_tokens,
    attention,
    *,
    title: str = "Bản đồ liên kết chú ý (Cross-Attention Alignment)",
    xlabel: str = _DEFAULT_XLABEL,
    ylabel: str = _DEFAULT_YLABEL,
    figsize=None,
    cmap: str = "Blues",
    show_colorbar: bool = True,
    colorbar_label: str = "Trọng số attention",
    annotate_threshold: float = 0.25,
) -> Figure:
    """Vẽ heatmap Cross-Attention của Transformer với lưới và nhãn số trực tiếp."""
    matplotlib.rcParams["font.sans-serif"] = HEATMAP_FONT_STACK
    matplotlib.rcParams["axes.unicode_minus"] = False

    src_labels = list(source_tokens)
    tgt_labels = list(target_tokens)
    if hasattr(attention, "detach"):
        attention = attention.detach().cpu().numpy()
    matrix = np.asarray(attention, dtype=np.float32)

    if figsize is None:
        width = min(20.0, max(7.6, 0.55 * len(src_labels)))
        height = min(16.0, max(5.4, 0.48 * len(tgt_labels)))
        figsize = (width, height)

    # Figure độc lập giúp Gradio và batch script không giữ state pyplot dư thừa.
    fig = Figure(figsize=figsize)
    ax = fig.subplots()
    image = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
    )

    max_dim = max(len(src_labels), len(tgt_labels))
    tick_fontsize = 9.5 if max_dim <= 16 else (8.5 if max_dim <= 28 else 7.5)
    ann_fontsize = 8.5 if max_dim <= 16 else (7.5 if max_dim <= 28 else 6.5)

    ax.set_xticks(np.arange(len(src_labels)))
    ax.set_xticklabels(
        src_labels,
        rotation=45,
        ha="right",
        va="top",
        rotation_mode="anchor",
        fontsize=tick_fontsize,
    )
    ax.set_yticks(np.arange(len(tgt_labels)))
    ax.set_yticklabels(tgt_labels, fontsize=tick_fontsize)

    ax.set_xticks(np.arange(-0.5, len(src_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(tgt_labels), 1), minor=True)
    ax.grid(which="minor", color="lightgray", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False, top=False, right=False)

    rows, cols = matrix.shape
    for r in range(rows):
        for c in range(cols):
            val = float(matrix[r, c])
            if val >= annotate_threshold:
                ax.text(
                    c,
                    r,
                    _format_attention_value(val),
                    ha="center",
                    va="center",
                    color="white" if val > 0.5 else "black",
                    fontsize=ann_fontsize,
                )

    ax.set_xlabel(xlabel, fontsize=10.5, fontweight="bold", labelpad=8)
    effective_ylabel = (
        "Từ đích tiếng Việt được dự đoán\n(Predicted Target Tokens)"
        if ylabel == _DEFAULT_YLABEL and len(tgt_labels) <= 10
        else ylabel
    )
    ax.set_ylabel(effective_ylabel, fontsize=10.5, fontweight="bold", labelpad=8)
    if title:
        ax.set_title(str(title), fontsize=11.5, fontweight="bold", pad=14)
    if show_colorbar:
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label=colorbar_label)
    fig.tight_layout()
    return fig


def plot_length_bleu(stats_path: Path, out_path: Path):
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    rows = stats["by_length_5tier"]

    labels = [f"{r['bucket']}\n(n={r['count']})" for r in rows]
    has_seq2seq = "Seq2seq LSTM + Attention" in rows[0]["models"]
    seq2seq_scores = [r["models"]["Seq2seq LSTM + Attention"]["bleu"] for r in rows] if has_seq2seq else None
    greedy_scores = [r["models"]["Transformer (Greedy)"]["bleu"] for r in rows]
    beam_scores = [r["models"]["Transformer (Beam k=4)"]["bleu"] for r in rows]

    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.2, 4.8))

    if has_seq2seq:
        width = 0.26
        bars0 = ax.bar(x - width, seq2seq_scores, width, label="Seq2seq BiLSTM + Bahdanau (Hoàng)", color="#e67e22", edgecolor="black", linewidth=0.8)
        bars1 = ax.bar(x, greedy_scores, width, label="Transformer Greedy (Hiệp)", color="#4a90e2", edgecolor="black", linewidth=0.8)
        bars2 = ax.bar(x + width, beam_scores, width, label="Transformer Beam Search k=4 (Hiệp)", color="#2ecc71", edgecolor="black", linewidth=0.8)
        all_bars = [(bars0, False), (bars1, False), (bars2, True)]
        ax.set_ylim(16.0, 31.5)
        ax.set_title("So sánh BLEU theo độ dài câu nguồn: Seq2seq LSTM vs Transformer (tst2013)", fontsize=12, fontweight="bold", pad=12)
    else:
        width = 0.36
        bars1 = ax.bar(x - width / 2, greedy_scores, width, label="Transformer (Greedy)", color="#4a90e2", edgecolor="black", linewidth=0.9)
        bars2 = ax.bar(x + width / 2, beam_scores, width, label="Transformer (Beam Search k=4)", color="#2ecc71", edgecolor="black", linewidth=0.9)
        all_bars = [(bars1, False), (bars2, True)]
        ax.set_ylim(24.0, 30.5)
        ax.set_title("Hiệu năng dịch máy theo độ dài câu nguồn: Greedy vs Beam Search (k=4)", fontsize=12, fontweight="bold", pad=12)

    ax.set_ylabel("SacreBLEU (tst2013)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Độ dài câu nguồn (số từ)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=9.5, loc="upper right")

    for bars, is_bold in all_bars:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.18, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if is_bold else "normal")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"-> Đã tạo {out_path}")


def plot_attention_sample(checkpoint_path: Path, config_path: Path, data_dir: Path, out_path: Path, sample_en: str = None, title_suffix: str = ""):
    if not checkpoint_path.exists():
        print("Bỏ qua attention heatmap vì thiếu checkpoint.")
        return

    device = torch.device("cpu")
    tokenizer = SharedTokenizer(data_dir / "bpe")
    config = read_json(config_path)

    model = Transformer(
        vocab_size=len(tokenizer),
        d_model=config.get("d_model", 256),
        nhead=config.get("nhead", 4),
        num_encoder_layers=config.get("num_encoder_layers", 3),
        num_decoder_layers=config.get("num_decoder_layers", 3),
        d_ff=config.get("dim_feedforward", 1024),
        dropout=config.get("dropout", 0.1),
        max_len=5000,
        share_embeddings=config.get("share_embeddings", True),
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    ckpt_epoch = ckpt.get("epoch", "?")

    if sample_en is None:
        sample_en = "I would like to talk to you about a very special group of animals ."
    src_ids = tokenizer.encode(sample_en)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_mask = torch.zeros_like(src_tensor, dtype=torch.bool, device=device)

    with torch.no_grad():
        generated_ids = model.generate_beam_search(src=src_tensor, src_padding_mask=src_mask, beam_size=4, max_len=100, alpha=0.6)
        raw_out_ids = generated_ids[0].tolist()
        if EOS in raw_out_ids:
            raw_out_ids = raw_out_ids[: raw_out_ids.index(EOS) + 1]
        clean_tensor = torch.tensor([raw_out_ids], dtype=torch.long, device=device)

        # Bước i nhận tgt_in[i] (bắt đầu từ <bos>) để dự đoán tgt_out[i] (kết thúc ở <eos>)
        tgt_in = clean_tensor[:, :-1] if clean_tensor.size(1) > 1 else clean_tensor
        tgt_out = clean_tensor[:, 1:] if clean_tensor.size(1) > 1 else clean_tensor
        cross_attns = model.get_cross_attention_weights(src=src_tensor, tgt_in=tgt_in, src_padding_mask=src_mask)

    vi_text = tokenizer.decode(raw_out_ids)
    print(f"[Attention Sample{title_suffix} | Checkpoint Epoch {ckpt_epoch}]")
    print(f"  EN: {sample_en}")
    print(f"  VI: {vi_text}")

    attn_matrix = cross_attns[-1][0].mean(dim=0).numpy()
    src_labels = [tokenizer.tokens[i] for i in src_ids]
    tgt_labels = [tokenizer.tokens[i] for i in tgt_out[0].tolist()]

    fig = render_attention_heatmap(
        source_tokens=src_labels,
        target_tokens=tgt_labels,
        attention=attn_matrix,
        title=f"Transformer Cross-Attention (Tầng 3, TB 4 Heads{title_suffix})",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"-> Đã tạo {out_path}")


def plot_ablation_comparison(out_path: Path):
    """Vẽ biểu đồ cột so sánh kết quả Ablation Study trên tập Test (tst2013)."""
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    labels = [
        "Transformer chuẩn\n(h=4, Warm-up 4000, Beam4)",
        "Transformer chuẩn\n(h=4, Warm-up 4000, Greedy)",
        "Ablation: Giảm Head\n(h=2, Warm-up 4000, Greedy)",
        "Ablation: Bỏ Warm-up\n(h=4, warmup=1, Greedy)",
    ]
    scores = [27.94, 26.97, 26.65, 1.96]
    colors = ["#2ecc71", "#4a90e2", "#f39c12", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.bar(labels, scores, width=0.52, color=colors, edgecolor="black", linewidth=1.0)
    ax.set_ylabel("SacreBLEU trên tập Test (tst2013)", fontsize=11, fontweight="bold")
    ax.set_title("Nghiên cứu Ablation Study: Ảnh hưởng của Warm-up, Số Head và Beam Search", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylim(0, 31.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.xticks(fontsize=9)

    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"-> Đã tạo {out_path}")


def plot_seq2seq_vs_transformer_dev_bleu(history_path: Path, out_path: Path):
    """Vẽ biểu đồ đối chiếu tiến trình Dev SacreBLEU giữa Seq2seq LSTM (Hoàng) và Transformer (Hiệp)."""
    if not history_path.exists():
        return
    seq_hist = json.loads(history_path.read_text(encoding="utf-8"))
    seq_epochs = [r["epoch"] for r in seq_hist]
    seq_bleus = [r["dev_bleu"] for r in seq_hist]

    tr_epochs = list(range(1, 13))
    tr_bleus = [2.77, 13.51, 18.76, 20.48, 21.66, 22.52, 22.59, 23.43, 23.70, 23.93, 23.68, 24.24]

    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(tr_epochs, tr_bleus, marker="o", linewidth=2.3, color="#1f77b4", label="Transformer (Hiệp, Best Ep 12: 24.24 BLEU)")
    ax.plot(seq_epochs, seq_bleus, marker="s", linewidth=2.2, color="#e67e22", linestyle="--", label="Seq2seq BiLSTM + Bahdanau (Hoàng, Best Ep 14: 19.36 BLEU)")

    ax.scatter([12], [24.24], color="#1f77b4", s=90, zorder=5)
    ax.scatter([14], [19.3612], color="#e67e22", s=90, zorder=5)
    ax.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax.set_ylabel("Dev SacreBLEU (tst2012, Greedy)", fontsize=11, fontweight="bold")
    ax.set_title("Tiến trình hội tụ Dev BLEU: Transformer vs Seq2seq BiLSTM + Bahdanau", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(range(1, max(seq_epochs) + 1))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=9.5, loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"-> Đã tạo {out_path}")


if __name__ == "__main__":
    plot_length_bleu(ROOT / "reports/error_analysis_stats.json", ROOT / "reports/figures/length_bleu.png")
    plot_ablation_comparison(ROOT / "reports/figures/ablation_comparison.png")
    plot_seq2seq_vs_transformer_dev_bleu(ROOT / "reports/seq2seq_b16_seed42/history.json", ROOT / "reports/figures/seq2seq_vs_transformer_bleu.png")
    plot_attention_sample(
        ROOT / "checkpoints/transformer-42.pt",
        ROOT / "configs/transformer.json",
        ROOT / "data",
        ROOT / "reports/figures/attention_heatmap_sample.png",
    )
    # Vẽ đối chiếu 1-1 trên đúng 3 câu test #141, #319, #571 giống Seq2seq của Hoàng
    from src.data import read_lines
    test_en_lines = read_lines(ROOT / "data/processed/test.en")
    for line_no in (571, 141, 319):
        plot_attention_sample(
            ROOT / "checkpoints/transformer-42.pt",
            ROOT / "configs/transformer.json",
            ROOT / "data",
            ROOT / f"reports/figures/transformer_attention_{line_no:04d}.png",
            sample_en=test_en_lines[line_no - 1],
            title_suffix=f" - Câu Test #{line_no}",
        )
