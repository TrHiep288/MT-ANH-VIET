"""Tạo biểu đồ trực quan hóa Tuần 5 phục vụ Báo cáo nháp ACL (Đề tài 8).

1. `reports/figures/length_bleu.png`: So sánh SacreBLEU theo 5 khoảng độ dài câu nguồn.
2. `reports/figures/attention_heatmap_sample.png`: Bản đồ nhiệt Cross-Attention (4 heads trung bình tại tầng Decoder cuối).
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure

from scripts.plot_week4_figures import load_history, load_score, resolve_existing_path
from src.data import ROOT, read_json, read_lines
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


def strip_eos_attention(
    source_tokens: Sequence[str],
    target_tokens: Sequence[str],
    attention,
    *,
    eos_token: str = "<eos>",
) -> tuple[list[str], list[str], np.ndarray]:
    """Ẩn token <eos> ở cả trục nguồn và trục đích mà không chuẩn hóa lại trọng số."""
    src_labels = list(source_tokens)
    tgt_labels = list(target_tokens)
    if hasattr(attention, "detach"):
        attention = attention.detach().cpu().numpy()
    matrix = np.asarray(attention, dtype=np.float32)

    if src_labels and src_labels[-1] == eos_token and matrix.shape[1] == len(src_labels):
        src_labels = src_labels[:-1]
        matrix = matrix[:, :-1]
    if tgt_labels and tgt_labels[-1] == eos_token and matrix.shape[0] == len(tgt_labels):
        tgt_labels = tgt_labels[:-1]
        matrix = matrix[:-1, :]
    return src_labels, tgt_labels, matrix


def plot_length_bleu(stats_path: Path, out_path: Path):
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    rows = stats["by_length_5tier"]

    labels = [f"{r['bucket']}\n(n={r['count']})" for r in rows]
    present_models = rows[0]["models"]
    series_specs = [
        ("Seq2seq LSTM + Attention", "Seq2seq Greedy", "#f39c12", False),
        ("Seq2seq (Beam k=4)", "Seq2seq Beam4", "#e67e22", False),
        ("Transformer (Greedy)", "Transformer Greedy", "#4a90e2", False),
        ("Transformer (Beam k=4)", "Transformer Beam4", "#2ecc71", True),
    ]
    active_series = [spec for spec in series_specs if spec[0] in present_models]
    if not active_series:
        raise ValueError(f"Không tìm thấy dữ liệu mô hình hợp lệ trong {stats_path}")

    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    n_series = len(active_series)
    width = 0.80 / n_series
    all_bars = []
    all_values = []

    for idx, (key, display_name, color, is_bold) in enumerate(active_series):
        offset = (idx - (n_series - 1) / 2.0) * width
        values = [float(r["models"][key]["bleu"]) for r in rows]
        all_values.extend(values)
        bars = ax.bar(x + offset, values, width, label=display_name, color=color, edgecolor="black", linewidth=0.8)
        all_bars.append((bars, is_bold))

    ax.set_ylim(max(0.0, math.floor(min(all_values) - 2.5)), math.ceil(max(all_values) + 3.0))
    title = (
        "So sánh BLEU theo độ dài câu nguồn: Seq2seq LSTM vs Transformer (tst2013)"
        if n_series >= 3
        else "Hiệu năng dịch máy theo độ dài câu nguồn: Greedy vs Beam Search (k=4)"
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("SacreBLEU (tst2013)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Độ dài câu nguồn (số từ)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=9.2, ncol=2 if n_series > 2 else 1, loc="upper right")

    label_fontsize = 7.0 if n_series >= 4 else 7.8
    for bars, is_bold in all_bars:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.18,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=label_fontsize,
                fontweight="bold" if is_bold else "normal",
            )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"-> Đã tạo {out_path}")


def plot_attention_sample(
    checkpoint_path: Path,
    config_path: Path,
    data_dir: Path,
    out_path: Path,
    sample_en: Optional[str] = None,
    title_suffix: str = "",
    *,
    max_len: int = 150,
    hide_eos: bool = True,
    expected_translation: Optional[str] = None,
    device: Optional[object] = None,
):
    if not checkpoint_path.exists():
        print("Bỏ qua attention heatmap vì thiếu checkpoint.")
        return
    if not (data_dir / "bpe").exists():
        print(f"Bỏ qua attention heatmap vì thiếu thư mục BPE: {data_dir / 'bpe'}")
        return

    resolved_device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    ).to(resolved_device)

    ckpt = torch.load(checkpoint_path, map_location=resolved_device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    ckpt_epoch = ckpt.get("epoch", "?")

    if sample_en is None:
        sample_en = "I would like to talk to you about a very special group of animals ."
    src_ids = tokenizer.encode(sample_en)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=resolved_device)
    src_mask = torch.zeros_like(src_tensor, dtype=torch.bool, device=resolved_device)

    with torch.no_grad():
        generated_ids = model.generate_beam_search(
            src=src_tensor,
            src_padding_mask=src_mask,
            beam_size=4,
            max_len=max_len,
            alpha=0.6,
        )
        raw_out_ids = generated_ids[0].tolist()
        if EOS in raw_out_ids:
            raw_out_ids = raw_out_ids[: raw_out_ids.index(EOS) + 1]
        clean_tensor = torch.tensor([raw_out_ids], dtype=torch.long, device=resolved_device)

        # Bước i nhận tgt_in[i] (bắt đầu từ <bos>) để dự đoán tgt_out[i] (kết thúc ở <eos>)
        tgt_in = clean_tensor[:, :-1] if clean_tensor.size(1) > 1 else clean_tensor
        tgt_out = clean_tensor[:, 1:] if clean_tensor.size(1) > 1 else clean_tensor
        cross_attns = model.get_cross_attention_weights(src=src_tensor, tgt_in=tgt_in, src_padding_mask=src_mask)

    vi_text = tokenizer.decode(raw_out_ids)
    if expected_translation is not None and vi_text != expected_translation:
        raise RuntimeError(
            f"Bản dịch vẽ heatmap không khớp kết quả đã chấm: {vi_text!r} != {expected_translation!r}"
        )

    print(f"[Attention Sample{title_suffix} | Checkpoint Epoch {ckpt_epoch}]")
    print(f"  EN: {sample_en}")
    print(f"  VI: {vi_text}")

    attn_matrix = cross_attns[-1][0].mean(dim=0).detach()
    src_labels = [tokenizer.tokens[i] for i in src_ids]
    tgt_labels = [tokenizer.tokens[i] for i in tgt_out[0].tolist()]
    if hide_eos:
        src_labels, tgt_labels, attn_matrix = strip_eos_attention(src_labels, tgt_labels, attn_matrix)

    fig = render_attention_heatmap(
        source_tokens=src_labels,
        target_tokens=tgt_labels,
        attention=attn_matrix,
        title=(
            f"Transformer Cross-Attention (Tầng {len(cross_attns)}, TB {cross_attns[-1].size(1)} Heads{title_suffix})"
            f"\nCheckpoint epoch {ckpt_epoch} · Beam4"
        ),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"-> Đã tạo {out_path}")


def plot_ablation_comparison(scores_dir: Path, out_path: Path):
    """Vẽ biểu đồ cột so sánh kết quả Ablation Study trên tập Test (tst2013) từ JSON thật."""
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    archived_scores = scores_dir / "epoch12_ablation"
    historical = archived_scores.is_dir()
    if historical:
        scores_dir = archived_scores

    entries = [
        ("Transformer chuẩn\n(h=4, Warm-up 4000, Beam4)", scores_dir / "transformer-42-beam4.test.json", "#2ecc71"),
        ("Transformer chuẩn\n(h=4, Warm-up 4000, Greedy)", scores_dir / "transformer-42.test.json", "#4a90e2"),
        ("Ablation: Giảm Head\n(h=2, Warm-up 4000, Greedy)", scores_dir / "transformer_h2-42.test.json", "#f39c12"),
        ("Ablation: Bỏ Warm-up\n(h=4, warmup=1, Greedy)", scores_dir / "transformer_no_warmup-42.test.json", "#e74c3c"),
    ]
    labels = [label for label, _, _ in entries]
    if not all(path.is_file() for _, path, _ in entries):
        print("-> Bỏ qua ablation_comparison.png vì thiếu bản ghi điểm.")
        return
    scores = [load_score(path) for _, path, _ in entries]
    colors = [color for _, _, color in entries]

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.bar(labels, scores, width=0.52, color=colors, edgecolor="black", linewidth=1.0)
    ax.set_ylabel("SacreBLEU trên tập Test (tst2013)", fontsize=11, fontweight="bold")
    title = "Ablation Transformer: Warm-up, số head và beam search"
    if historical:
        title += " (mốc chuẩn epoch 12)"
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_ylim(0, math.ceil(max(scores) + 3.5))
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


def plot_seq2seq_vs_transformer_dev_bleu(seq_history_path: Path, tr_history_path: Path, out_path: Path):
    """Vẽ biểu đồ đối chiếu tiến trình Dev SacreBLEU từ hai file history.json thật."""
    seq_hist = load_history(seq_history_path)
    tr_hist = load_history(tr_history_path)

    seq_epochs = [int(r["epoch"]) for r in seq_hist]
    seq_bleus = [float(r["dev_bleu"]) for r in seq_hist]
    seq_best = max(seq_hist, key=lambda r: float(r["dev_bleu"]))

    tr_epochs = [int(r["epoch"]) for r in tr_hist]
    tr_bleus = [float(r["dev_bleu"]) for r in tr_hist]
    tr_best = max(tr_hist, key=lambda r: float(r["dev_bleu"]))

    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(
        tr_epochs,
        tr_bleus,
        marker="o",
        linewidth=2.3,
        color="#1f77b4",
        label=f"Transformer (Best Ep {int(tr_best['epoch'])}: {float(tr_best['dev_bleu']):.2f} BLEU)",
    )
    ax.plot(
        seq_epochs,
        seq_bleus,
        marker="s",
        linewidth=2.2,
        color="#e67e22",
        linestyle="--",
        label=f"Seq2seq BiLSTM + Bahdanau (Best Ep {int(seq_best['epoch'])}: {float(seq_best['dev_bleu']):.2f} BLEU)",
    )

    ax.scatter([int(tr_best["epoch"])], [float(tr_best["dev_bleu"])], color="#1f77b4", s=90, zorder=5)
    ax.scatter([int(seq_best["epoch"])], [float(seq_best["dev_bleu"])], color="#e67e22", s=90, zorder=5)
    ax.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax.set_ylabel("Dev SacreBLEU (tst2012, Greedy)", fontsize=11, fontweight="bold")
    ax.set_title("Tiến trình hội tụ Dev BLEU: Transformer vs Seq2seq BiLSTM + Bahdanau", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(range(1, max(max(seq_epochs), max(tr_epochs)) + 1))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=9.5, loc="lower right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"-> Đã tạo {out_path}")


def plot_beam_sweep(
    series_paths: Dict[str, Dict[int, Path]],
    out_path: Path,
    *,
    split_label: str = "Dev (tst2012)",
) -> None:
    """Vẽ biểu đồ Ablation độ rộng chùm tia k ∈ {1 (Greedy), 2, 4, 6} cho 2 mô hình từ JSON."""
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    colors = {"Seq2seq BiLSTM + Bahdanau": "#e67e22", "Transformer thu gọn": "#1f77b4"}
    markers = {"Seq2seq BiLSTM + Bahdanau": "s", "Transformer thu gọn": "o"}

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    all_ks = set()
    for name, k_map in series_paths.items():
        if not k_map:
            continue
        ks = sorted(k_map.keys())
        all_ks.update(ks)
        bleus = [load_score(k_map[k]) for k in ks]
        ax.plot(
            ks,
            bleus,
            marker=markers.get(name, "o"),
            linewidth=2.2,
            color=colors.get(name),
            label=name,
        )
        for k, b in zip(ks, bleus):
            ax.annotate(f"{b:.2f}", (k, b), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)

    if not all_ks:
        plt.close(fig)
        raise ValueError("Chưa có dữ liệu beam sweep để vẽ biểu đồ")

    sorted_ks = sorted(all_ks)
    ax.set_xticks(sorted_ks)
    ax.set_xticklabels(["Greedy" if k == 1 else f"Beam {k}" for k in sorted_ks], fontsize=9.5)
    ax.set_xlabel("Chiến lược giải mã", fontsize=11, fontweight="bold")
    ax.set_ylabel(f"SacreBLEU ({split_label})", fontsize=11, fontweight="bold")
    ax.set_title("Ablation Beam Size: Ảnh hưởng của k = 2, 4, 6 so với Greedy", fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(frameon=True, fontsize=9.5, loc="lower right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"-> Đã tạo {out_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Thư mục dữ liệu (chứa bpe/ và processed/)")
    parser.add_argument("--test-src", type=Path, default=None, help="Đường dẫn tùy chỉnh tới tệp nguồn test (mặc định <data-dir>/processed/test.en)")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/transformer-42.pt", help="Đường dẫn checkpoint Transformer")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/transformer.json", help="Đường dẫn tệp cấu hình Transformer")
    parser.add_argument("--beam-preds", type=Path, default=ROOT / "results/transformer-42-beam4.test.txt", help="Tệp dự đoán Beam4 để đối chiếu khi bật --verify-predictions")
    parser.add_argument("--device", type=str, default=None, help="Thiết bị chạy suy luận vẽ heatmap (vd: cpu, cuda)")
    parser.add_argument("--verify-predictions", action="store_true", help="Kiểm tra khớp từng chữ với file dự đoán test đã chấm")
    parser.add_argument("--show-eos", action="store_true", help="Giữ token <eos> trên heatmap thay vì ẩn cho khớp Seq2seq")
    args = parser.parse_args(argv)
    test_en_path = args.test_src or (args.data_dir / "processed/test.en")
    test_en_lines = read_lines(test_en_path) if args.verify_predictions or test_en_path.is_file() else None
    beam_preds = None
    if args.verify_predictions:
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"Thiếu checkpoint để đối chiếu bản dịch: {args.checkpoint}")
        beam_preds = read_lines(args.beam_preds)
        if len(beam_preds) != len(test_en_lines):
            raise ValueError("Số bản dịch Beam4 không khớp số câu nguồn trong tập test.")

    plot_length_bleu(ROOT / "reports/error_analysis_stats.json", ROOT / "reports/figures/length_bleu.png")
    plot_ablation_comparison(ROOT / "reports/transformer_seed42/scores", ROOT / "reports/figures/ablation_comparison.png")
    plot_seq2seq_vs_transformer_dev_bleu(
        ROOT / "reports/seq2seq_b16_seed42/history.json",
        ROOT / "reports/transformer_seed42/history.json",
        ROOT / "reports/figures/seq2seq_vs_transformer_bleu.png",
    )

    sweep_candidates = {
        "Seq2seq BiLSTM + Bahdanau": {
            1: ROOT / "reports/seq2seq_b16_seed42/dev_score.json",
            2: ROOT / "reports/seq2seq_b16_seed42/dev_beam2_score.json",
            4: resolve_existing_path(ROOT / "reports/seq2seq_b16_seed42/dev_beam4_score.json", ROOT / "runs/seq2seq_b16_seed42/dev_beam4_score.json"),
            6: ROOT / "reports/seq2seq_b16_seed42/dev_beam6_score.json",
        },
        "Transformer thu gọn": {
            1: ROOT / "reports/transformer_seed42/scores/transformer-42.dev.json",
            2: ROOT / "reports/transformer_seed42/scores/transformer-42-beam2.dev.json",
            4: ROOT / "reports/transformer_seed42/scores/transformer-42-beam4.dev.json",
            6: ROOT / "reports/transformer_seed42/scores/transformer-42-beam6.dev.json",
        },
    }
    sweep_ready = {
        name: {k: p for k, p in k_map.items() if p is not None and p.is_file()}
        for name, k_map in sweep_candidates.items()
    }
    if all(2 in m and 6 in m for m in sweep_ready.values()):
        plot_beam_sweep(sweep_ready, ROOT / "reports/figures/beam_sweep.png")
    else:
        print("-> Bỏ qua beam_sweep.png (chờ dữ liệu chạy k=2, 6 ở Chặng 3).")

    hide_eos = not args.show_eos
    plot_attention_sample(
        args.checkpoint,
        args.config,
        args.data_dir,
        ROOT / "reports/figures/attention_heatmap_sample.png",
        hide_eos=hide_eos,
        device=args.device,
    )
    if test_en_lines is None:
        print(f"-> Bỏ qua attention heatmap các câu test vì không tìm thấy tệp nguồn: {test_en_path}")
        return
    for line_no in (571, 141, 319):
        if line_no > len(test_en_lines):
            print(f"-> Bỏ qua Câu Test #{line_no}: tệp nguồn chỉ có {len(test_en_lines)} dòng.")
            continue
        expected = beam_preds[line_no - 1] if beam_preds is not None else None
        plot_attention_sample(
            args.checkpoint,
            args.config,
            args.data_dir,
            ROOT / f"reports/figures/transformer_attention_{line_no:04d}.png",
            sample_en=test_en_lines[line_no - 1],
            title_suffix=f" - Câu Test #{line_no}",
            hide_eos=hide_eos,
            expected_translation=expected,
            device=args.device,
        )


if __name__ == "__main__":
    main()
