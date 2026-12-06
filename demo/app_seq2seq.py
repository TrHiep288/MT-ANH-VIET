"""Giao diện dịch Anh–Việt và xem Bahdanau attention của mô hình Seq2seq."""

import argparse
from pathlib import Path
import sys

import gradio as gr
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.attention_maps import build_attention_figure
from src.inference.predictor import Seq2SeqPredictor


def parse_args(argv=None):
    """Đọc vị trí checkpoint và thiết bị dùng cho demo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "runs/seq2seq_b16_seed42/best.pt",
        help="Checkpoint đã chọn trên dev",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="Thư mục dữ liệu và tokenizer tương ứng với checkpoint",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Thiết bị suy luận",
    )
    parser.add_argument("--port", type=int, default=7860, help="Cổng chạy demo cục bộ")
    args = parser.parse_args(argv)
    if not args.checkpoint.is_file():
        parser.error(f"Không tìm thấy checkpoint: {args.checkpoint}")
    if not (args.data_dir / "manifest.json").is_file():
        parser.error(f"Không tìm thấy data/manifest.json trong: {args.data_dir}")
    if not (args.data_dir / "bpe/metadata.json").is_file():
        parser.error(f"Không tìm thấy tokenizer BPE trong: {args.data_dir}")
    if args.port < 1 or args.port > 65535:
        parser.error("port phải nằm trong khoảng 1–65535")
    return args


def build_demo(predictor: Seq2SeqPredictor) -> gr.Blocks:
    """Tạo giao diện; giữ predictor trong bộ nhớ để dùng lại cho mỗi câu."""

    def translate_and_plot(text: str, decoding_choice: str):
        if not text or not text.strip():
            raise gr.Error("Hãy nhập một câu tiếng Anh.")
        strategy = "beam4" if decoding_choice.startswith("Beam Search") else "greedy"
        try:
            result = predictor.translate(
                text,
                return_attention=True,
                strategy=strategy,
            )
        except ValueError as error:
            raise gr.Error(str(error)) from error
        figure = build_attention_figure(
            result, title="", cmap="Blues", show_colorbar=False
        )
        finish_status = (
            "Đã sinh token kết thúc câu."
            if result["finished"]
            else "Bản dịch đã chạm giới hạn số token sinh."
        )
        strategy_status = (
            "Beam Search (k=4, alpha=0.6, tối đa 149 token). "
            if strategy == "beam4"
            else "Greedy. "
        )
        status = strategy_status + finish_status
        return result["translation"], figure, status

    with gr.Blocks(title="Dịch máy Anh–Việt | Seq2seq LSTM") as demo:
        gr.HTML(
            '<div class="mt-hero">'
            '<span class="mt-badge">Minh họa giao diện</span>'
            '<h1>Demo dịch máy Anh–Việt</h1>'
            '<p>Seq2seq LSTM với Bahdanau attention</p>'
            '</div>'
        )
        with gr.Group(elem_classes="mt-input-card"):
            gr.HTML('<div class="mt-input-heading">Câu tiếng Anh</div>')
            with gr.Row(elem_classes="mt-input-row"):
                source = gr.Textbox(
                    show_label=False,
                    lines=1,
                    placeholder="Nhập câu tiếng Anh...",
                    elem_id="mt-source",
                    scale=5,
                )
                submit = gr.Button(
                    "Dịch câu",
                    variant="primary",
                    elem_id="mt-submit",
                    scale=1,
                    min_width=150,
                )
        with gr.Group(elem_classes="mt-result-card"):
            gr.HTML('<div class="mt-result-heading">Seq2seq LSTM</div>')
            decoding = gr.Radio(
                choices=("Greedy", "Beam Search (k=4, alpha=0.6)"),
                value="Greedy",
                label="Chiến lược giải mã",
            )
            translation = gr.Textbox(
                show_label=False,
                lines=2,
                interactive=False,
                placeholder="Bản dịch sẽ xuất hiện ở đây.",
                elem_id="mt-translation",
            )
            gr.HTML('<div class="mt-attention-heading">Attention map</div>')
            plot = gr.Plot(
                show_label=False,
                format="png",
                elem_id="mt-attention",
            )
            gr.Markdown(
                "Màu đậm hơn nghĩa là decoder chú ý nhiều hơn đến token nguồn. "
                "Biểu đồ hiển thị token BPE nên một từ có thể được tách thành nhiều phần.",
                elem_classes="mt-plot-note",
            )
            status = gr.Markdown(elem_classes="mt-status")
        outputs = [translation, plot, status]
        submit.click(translate_and_plot, inputs=[source, decoding], outputs=outputs)
        source.submit(translate_and_plot, inputs=[source, decoding], outputs=outputs)
    return demo


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(2)
    predictor = Seq2SeqPredictor.from_checkpoint(
        args.checkpoint,
        data_dir=args.data_dir,
        device=args.device,
    )
    demo = build_demo(predictor)
    demo.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="cyan"),
        css_paths=ROOT / "demo/theme.css",
    )


if __name__ == "__main__":
    # PowerShell có thể dùng cp1252 khi stdout bị chuyển hướng.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    main()
