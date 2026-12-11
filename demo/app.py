"""Giao diện Demo chung so sánh song song Seq2seq Attention và Transformer (Seed 42)."""

import argparse
import html
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from typing import Any, Optional
import unicodedata

# Tránh xung đột thư viện OpenMP trên Windows khi chạy Torch cùng Matplotlib.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr
import torch

from src.analysis.attention_maps import build_attention_figure
from src.inference.predictor import Seq2SeqPredictor
from src.inference.transformer_predictor import TransformerPredictor

def _build_light_theme():
    """Khóa các biến dark-mode của Soft theme về bảng màu sáng để tránh tối chữ trên Windows/Browser Dark Mode."""
    theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="cyan")
    overrides = {
        dark_key: getattr(theme, dark_key[:-5])
        for dark_key in vars(theme)
        if dark_key.endswith("_dark") and hasattr(theme, dark_key[:-5])
    }
    overrides.update({
        "body_background_fill": "#f4f7fc",
        "body_background_fill_dark": "#f4f7fc",
        "background_fill_primary": "#ffffff",
        "background_fill_primary_dark": "#ffffff",
        "background_fill_secondary": "#f4f7fc",
        "background_fill_secondary_dark": "#f4f7fc",
        "block_background_fill": "#ffffff",
        "block_background_fill_dark": "#ffffff",
        "input_background_fill": "#fbfcff",
        "input_background_fill_dark": "#fbfcff",
        "input_background_fill_focus": "#fbfcff",
        "input_background_fill_focus_dark": "#fbfcff",
        "input_background_fill_hover": "#fbfcff",
        "input_background_fill_hover_dark": "#fbfcff",
        "body_text_color": "#151a46",
        "body_text_color_dark": "#151a46",
    })
    return theme.set(**overrides)


def parse_args(argv=None):
    """Đọc vị trí hai checkpoint Seed 42, dữ liệu và thiết bị chạy demo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seq2seq-checkpoint",
        type=Path,
        default=ROOT / "runs/seq2seq_b16_seed42/best.pt",
        help="Checkpoint Seq2seq BiLSTM + Bahdanau (Seed 42)",
    )
    parser.add_argument(
        "--transformer-checkpoint",
        type=Path,
        default=ROOT / "checkpoints/transformer-42.pt",
        help="Checkpoint Transformer thu gọn (Seed 42)",
    )
    parser.add_argument(
        "--transformer-config",
        type=Path,
        default=ROOT / "configs/transformer.json",
        help="File cấu hình mặc định cho Transformer",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="Thư mục dữ liệu và Shared BPE tokenizer",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Thiết bị suy luận dùng chung cho cả hai mô hình",
    )
    parser.add_argument("--port", type=int, default=7860, help="Cổng chạy demo cục bộ")
    args = parser.parse_args(argv)
    if not (args.data_dir / "manifest.json").is_file():
        parser.error(f"Không tìm thấy data/manifest.json trong: {args.data_dir}")
    if not (args.data_dir / "bpe/metadata.json").is_file():
        parser.error(f"Không tìm thấy tokenizer BPE trong: {args.data_dir}")
    if not args.seq2seq_checkpoint.is_file() and not args.transformer_checkpoint.is_file():
        parser.error(
            "Không tìm thấy checkpoint nào cho cả Seq2seq và Transformer; cần đặt ít nhất một file .pt"
        )
    if args.port < 1 or args.port > 65535:
        parser.error("port phải nằm trong khoảng 1–65535")
    return args


def _normalize_source_for_model(text: str) -> str:
    """Chuẩn hóa câu tiếng Anh tự nhiên sang quy ước tách dấu & HTML entity của IWSLT'15."""
    text = html.unescape(unicodedata.normalize("NFC", text))
    for src_char, dst_char in (
        ("’", "'"),
        ("‘", "'"),
        ("“", '"'),
        ("”", '"'),
        ("—", " -- "),
        ("–", " -- "),
    ):
        text = text.replace(src_char, dst_char)
    text = re.sub(
        r"(?<!\d)([.,])|([.,])(?!\d)",
        lambda m: f" {m.group(1) or m.group(2)} ",
        text,
    )
    text = re.sub(r"([!?;:()$])", r" \1 ", text)
    text = re.sub(r"\s*--\s*", " -- ", text)
    text = text.replace("&", " &amp; ")
    text = text.replace("[", " &#91; ").replace("]", " &#93; ")
    text = text.replace('"', " &quot; ")
    text = re.sub(
        r"\b([A-Za-z0-9]+)\s*'([stmd]|re|ve|ll)\b",
        r"\1 &apos;\2",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\b([A-Za-z]+)s'(?=\s|$|[.,!?;:)\]]|&quot;)", r"\1s &apos;", text)
    text = text.replace("'", " &apos; ")
    return " ".join(text.split())


def _format_translation_for_display(text: str) -> str:
    """Giải mã HTML entity và chỉnh lại dấu câu tiếng Việt để hiển thị tự nhiên trên UI."""
    text = " ".join(html.unescape(text).split())
    text = re.sub(r"\s+'([stmd]|re|ve|ll)\b", r"'\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', text)
    return text


def _predictor_device_label(predictor: Any) -> str:
    """Xác định tên thiết bị (CPU/GPU) mà mô hình đang nằm trên đó."""
    if hasattr(predictor, "device"):
        dev = predictor.device
    else:
        param = next(predictor.model.parameters(), None)
        dev = param.device if param is not None else torch.device("cpu")
    return "GPU" if getattr(dev, "type", "cpu") == "cuda" else "CPU"


def _resolve_strategy_and_k(decoding_choice: str, beam_k: int) -> tuple[str, int]:
    """Chuyển lựa chọn trên UI sang tên chiến lược chuẩn của predictor."""
    if not decoding_choice or not decoding_choice.startswith("Beam"):
        return "greedy", 1
    k = int(beam_k)
    if k in (2, 4, 6):
        return f"beam{k}", k
    return "beam", k


def _run_model(
    predictor: Any,
    missing_message: str,
    text: str,
    strategy: str,
    beam_k: int,
) -> tuple[str, Any, str]:
    """Dịch một câu và vẽ Attention Heatmap cho một mô hình."""
    if predictor is None:
        return missing_message, None, "Chưa nạp checkpoint — đặt file .pt đúng thư mục rồi khởi động lại."

    t0 = perf_counter()
    result = predictor.translate(
        text,
        return_attention=True,
        strategy=strategy,
        beam_size=beam_k if strategy != "greedy" else None,
        max_new_tokens=150,
    )
    elapsed_ms = (perf_counter() - t0) * 1000.0

    n_src = max(1, len(result.get("source_tokens") or []))
    n_tgt = max(1, len(result.get("target_tokens") or []))
    fig_w = min(9.6, max(5.6, 0.42 * n_src))
    fig_h = min(4.3, max(2.8, 0.28 * n_tgt))
    figure = build_attention_figure(
        result,
        title="",
        figsize=(fig_w, fig_h),
        cmap="Blues",
        show_colorbar=False,
    )
    device_label = _predictor_device_label(predictor)
    strat_label = (
        f"Beam{beam_k} (k={beam_k}, FP32)"
        if strategy != "greedy"
        else "Greedy (FP32)"
    )
    finish_label = (
        "Đã sinh EOS"
        if result["finished"]
        else "Chạm giới hạn 150 token"
    )
    status = f"{strat_label}  •  {elapsed_ms:.0f} ms ({device_label})  •  {finish_label}"
    display_translation = _format_translation_for_display(result["translation"])
    return display_translation, figure, status


def compare_models(
    text: str,
    decoding_choice: str,
    beam_k: int,
    seq2seq_predictor: Optional[Seq2SeqPredictor],
    transformer_predictor: Optional[TransformerPredictor],
):
    """Hàm xử lý chính: chạy đồng thời Seq2seq và Transformer trên cùng đầu vào."""
    if not text or not text.strip():
        raise gr.Error("Hãy nhập một câu tiếng Anh cần dịch.")

    prepared_text = _normalize_source_for_model(text)
    if not prepared_text:
        raise gr.Error("Hãy nhập một câu tiếng Anh cần dịch.")

    strategy, k = _resolve_strategy_and_k(decoding_choice, beam_k)
    try:
        seq_out = _run_model(
            seq2seq_predictor,
            "[Thiếu checkpoint Seq2seq: runs/seq2seq_b16_seed42/best.pt]",
            prepared_text,
            strategy,
            k,
        )
        tr_out = _run_model(
            transformer_predictor,
            "[Thiếu checkpoint Transformer: checkpoints/transformer-42.pt]",
            prepared_text,
            strategy,
            k,
        )
    except ValueError as error:
        raise gr.Error(str(error)) from error

    return (*seq_out, *tr_out)


def _card_header_html(title: str, badge_text: str, extra_class: str = "") -> str:
    return (
        f'<div class="mt-result-heading {extra_class}">'
        f'<span>{title}</span>'
        f'<span class="mt-card-badge">{badge_text}</span>'
        f'</div>'
    )


def _build_model_column(
    title: str,
    badge_text: str,
    header_class: str,
    box_elem_id: str,
    plot_elem_id: str,
):
    """Tạo một cột kết quả chuẩn hóa dùng chung cho cả Seq2seq và Transformer."""
    with gr.Column(scale=1, min_width=320):
        with gr.Group(elem_classes="mt-result-card"):
            gr.HTML(_card_header_html(title, badge_text, header_class))
            with gr.Group(elem_classes="mt-trans-wrap"):
                gr.HTML('<div class="mt-trans-label">Bản dịch tiếng Việt:</div>')
                translation_box = gr.Textbox(
                    show_label=False,
                    container=False,
                    lines=1,
                    max_lines=3,
                    interactive=False,
                    placeholder="Bản dịch sẽ hiển thị tại đây.",
                    elem_id=box_elem_id,
                )
            status_md = gr.Markdown("Sẵn sàng dịch và trực quan hóa Attention.", elem_classes="mt-status")
            gr.HTML('<div class="mt-attention-heading">Bản đồ Attention (ẩn &lt;eos&gt;, Token BPE)</div>')
            attn_plot = gr.Plot(
                show_label=False,
                container=False,
                format="png",
                elem_id=plot_elem_id,
            )
    return translation_box, attn_plot, status_md


def build_demo(
    seq2seq_predictor: Optional[Seq2SeqPredictor] = None,
    transformer_predictor: Optional[TransformerPredictor] = None,
) -> gr.Blocks:
    """Tạo giao diện Gradio Blocks so sánh song song Seq2seq và Transformer."""

    def on_translate(text: str, decoding_choice: str, beam_k: int):
        return compare_models(
            text,
            decoding_choice,
            beam_k,
            seq2seq_predictor,
            transformer_predictor,
        )

    def on_decoding_change(decoding_choice: str):
        is_beam = bool(decoding_choice and decoding_choice.startswith("Beam"))
        return gr.update(interactive=is_beam)

    with gr.Blocks(title="MT-ANH-VIET | Demo so sánh Seq2seq vs Transformer") as demo:
        gr.HTML(
            '<div class="mt-hero">'
            '<div class="mt-hero-title">'
            '<h1>Demo dịch máy Anh–Việt (Song song 2 mô hình)</h1>'
            '<p>So sánh trực tiếp Seq2seq BiLSTM + Bahdanau Attention và Transformer thu gọn</p>'
            '</div>'
            '<span class="mt-badge">Đề tài 8  •  Seed 42</span>'
            '</div>'
        )

        with gr.Group(elem_classes="mt-input-card"):
            with gr.Row(elem_classes="mt-input-row"):
                source = gr.Textbox(
                    show_label=False,
                    container=False,
                    lines=1,
                    value="",
                    placeholder="Nhập câu tiếng Anh cần dịch...",
                    elem_id="mt-source",
                    scale=6,
                )
                submit = gr.Button(
                    "Dịch & So sánh",
                    variant="primary",
                    elem_id="mt-submit",
                    scale=1,
                    min_width=165,
                )

            with gr.Row(elem_classes="mt-controls-strip"):
                gr.HTML('<span class="mt-ctrl-label">Chiến lược giải mã:</span>')
                decoding_choice = gr.Radio(
                    choices=[("Greedy", "Greedy"), ("Beam Search (α=0.6)", "Beam Search (α=0.6)")],
                    value="Beam Search (α=0.6)",
                    show_label=False,
                    container=False,
                    elem_classes="mt-pill-radio",
                    scale=0,
                )
                beam_k = gr.Radio(
                    choices=[("Beam 2", 2), ("Beam 4", 4), ("Beam 6", 6)],
                    value=4,
                    show_label=False,
                    container=False,
                    elem_classes="mt-pill-radio mt-beam-pills",
                    scale=0,
                )

        with gr.Row(equal_height=True, elem_classes="mt-compare-grid"):
            seq_translation, seq_plot, seq_status = _build_model_column(
                "Seq2seq BiLSTM + Bahdanau (10,81M)",
                "Test: 21,26 / 23,05 BLEU",
                "",
                "mt-seq-translation",
                "mt-seq-attention",
            )
            tr_translation, tr_plot, tr_status = _build_model_column(
                "Transformer thu gọn (9,82M)",
                "Test: 27,89 / 28,49 BLEU",
                "mt-header-transformer",
                "mt-tr-translation",
                "mt-tr-attention",
            )

        outputs = [
            seq_translation,
            seq_plot,
            seq_status,
            tr_translation,
            tr_plot,
            tr_status,
        ]
        submit.click(on_translate, inputs=[source, decoding_choice, beam_k], outputs=outputs)
        source.submit(on_translate, inputs=[source, decoding_choice, beam_k], outputs=outputs)
        decoding_choice.change(on_decoding_change, inputs=[decoding_choice], outputs=[beam_k])
    return demo


def load_predictors(args):
    """Nạp tuần tự hai predictor từ checkpoint nếu có mặt trên đĩa."""
    seq_pred = None
    tr_pred = None
    if args.seq2seq_checkpoint.is_file():
        seq_pred = Seq2SeqPredictor.from_checkpoint(
            args.seq2seq_checkpoint,
            data_dir=args.data_dir,
            device=args.device,
        )
    else:
        print(f"[Cảnh báo] Thiếu checkpoint Seq2seq: {args.seq2seq_checkpoint}", flush=True)

    if args.transformer_checkpoint.is_file():
        tr_pred = TransformerPredictor.from_checkpoint(
            args.transformer_checkpoint,
            config_path=args.transformer_config,
            data_dir=args.data_dir,
            device=args.device,
        )
    else:
        print(f"[Cảnh báo] Thiếu checkpoint Transformer: {args.transformer_checkpoint}", flush=True)
    return seq_pred, tr_pred


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(2)
    seq_pred, tr_pred = load_predictors(args)
    demo = build_demo(seq_pred, tr_pred)
    demo.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        show_error=True,
        theme=_build_light_theme(),
        css_paths=ROOT / "demo/theme.css",
    )


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    main()
