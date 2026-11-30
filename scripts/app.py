"""Ứng dụng Web Demo dịch máy Anh - Việt bằng Transformer và trực quan hóa Attention Heatmap.

Cách chạy:
    .venv\\Scripts\\python scripts/app.py
Sau đó mở trình duyệt tại: http://localhost:7860
"""

import os
import sys
from pathlib import Path

# Khắc phục xung đột thư viện đa luồng trên Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Thêm project root vào sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import gradio as gr

from src.data import ROOT, read_json
from src.models import Transformer
from src.tokenizer import SharedTokenizer, BOS, EOS


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint_path = ROOT / "checkpoints/transformer-42.pt"
config_path = ROOT / "configs/transformer.json"
data_dir = ROOT / "data"

print(f"--- Đang nạp mô hình cho Web Demo từ {checkpoint_path.name} ({device}) ---")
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

checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print("Mô hình đã sẵn sàng cho Demo!\n")


def plot_attention_map(src_tokens, tgt_tokens, attention_matrix):
    """Vẽ biểu đồ nhiệt (Heatmap) thể hiện trọng số Cross-Attention giữa tiếng Anh và tiếng Việt."""
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(max(6, len(src_tokens) * 0.6), max(5, len(tgt_tokens) * 0.45)))
    cax = ax.matshow(attention_matrix, cmap="Blues")
    fig.colorbar(cax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(src_tokens)))
    ax.set_yticks(range(len(tgt_tokens)))

    ax.set_xticklabels(src_tokens, rotation=45, ha="left", fontsize=9)
    ax.set_yticklabels(tgt_tokens, fontsize=9)

    ax.set_xlabel("Từ tiếng Anh (Source)", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("Từ tiếng Việt (Target)", fontsize=11, fontweight="bold")
    ax.set_title("Bản đồ liên kết chú ý (Cross-Attention Alignment)", fontsize=12, pad=15)
    plt.tight_layout()
    return fig


def translate(text: str, decoding_choice: str = "Beam Search (k=4)"):
    """Dịch câu tiếng Anh sang tiếng Việt bằng Greedy hoặc Beam Search và vẽ bản đồ chú ý."""
    if not text or not text.strip():
        return "Vui lòng nhập câu tiếng Anh cần dịch.", None

    text = text.strip()
    src_ids = tokenizer.encode(text)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_mask = torch.zeros_like(src_tensor, dtype=torch.bool, device=device)

    with torch.no_grad():
        if "Beam" in decoding_choice:
            generated_ids = model.generate_beam_search(
                src=src_tensor,
                src_padding_mask=src_mask,
                beam_size=4,
                max_len=150,
                alpha=0.6,
            )
        else:
            generated_ids = model.generate_greedy(
                src=src_tensor,
                src_padding_mask=src_mask,
                max_len=150,
            )

    out_ids = generated_ids[0].cpu().tolist()
    vi_translation = tokenizer.decode(out_ids)

    # Trích xuất ma trận Cross-Attention từ tầng Decoder cuối cùng
    try:
        tgt_in = generated_ids[:, :-1] if generated_ids.size(1) > 1 else generated_ids
        cross_attns = model.get_cross_attention_weights(src=src_tensor, tgt_in=tgt_in, src_padding_mask=src_mask)
        # Lấy tầng decoder cuối cùng, trung bình cộng 4 head chú ý: [tgt_len, src_len]
        last_layer_attn = cross_attns[-1][0].mean(dim=0).cpu().numpy()

        # Lấy nhãn token hiển thị từ từ điển vocabulary
        src_token_labels = [tokenizer.tokens[i] for i in src_ids]
        tgt_token_labels = [tokenizer.tokens[i] for i in tgt_in[0].cpu().tolist()]

        attn_fig = plot_attention_map(src_token_labels, tgt_token_labels, last_layer_attn)
    except Exception as e:
        print("Lỗi tạo bản đồ attention:", e)
        attn_fig = None

    return vi_translation, attn_fig


# Giao diện Gradio Web
demo = gr.Interface(
    fn=translate,
    inputs=[
        gr.Textbox(
            lines=3,
            placeholder="Nhập câu tiếng Anh tại đây... (Ví dụ: I love studying deep learning and neural networks .)",
            label="Câu tiếng Anh (English)",
        ),
        gr.Radio(
            choices=["Beam Search (k=4)", "Greedy Search"],
            value="Beam Search (k=4)",
            label="Chiến lược giải mã (Decoding Strategy)",
        ),
    ],
    outputs=[
        gr.Textbox(lines=3, label="Bản dịch tiếng Việt (Vietnamese Translation)"),
        gr.Plot(label="Trực quan hóa Bản đồ chú ý (Cross-Attention Heatmap)"),
    ],
    title="🤖 MT-ANH-VIET: Dịch máy Anh - Việt (Transformer)",
    description=(
        "<b>Bài tập lớn môn Học sâu (Đề tài 8)</b><br>"
        "<b>Thành viên phụ trách Transformer:</b> Ngô Trọng Hiệp (MSSV: 24022325)<br>"
        "<b>Kiến trúc:</b> Transformer thu gọn (3 tầng Encoder, 3 tầng Decoder, 4 Heads, d_model = 256, ~9.8M tham số).<br>"
        "<b>Giải mã & Đánh giá:</b> Hỗ trợ cả <i>Beam Search (k=4, length penalty=0.6)</i> và <i>Greedy Search</i>.<br>"
        "<i>Mẹo: Hãy nhập một câu hoàn chỉnh (có chủ ngữ, vị ngữ và dấu câu) hoặc chọn câu ví dụ mẫu bên dưới.</i>"
    ),
    examples=[
        ["When I was little , I thought my country was the best on the planet .", "Beam Search (k=4)"],
        ["I love studying deep learning and neural networks .", "Beam Search (k=4)"],
        ["Artificial intelligence will change the world in the future .", "Beam Search (k=4)"],
        ["Although I often wondered about the outside world , I thought I would spend my entire life in North Korea .", "Beam Search (k=4)"],
    ],
    theme=gr.themes.Soft(),
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)

