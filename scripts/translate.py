"""Công cụ dịch câu tương tác bằng mô hình Transformer đã huấn luyện.

Cách dùng:
  1. Dịch trực tiếp từ dòng lệnh:
     python scripts/translate.py --text "Hello, how are you today?"

  2. Chế độ tương tác nhập trực tiếp trên terminal:
     python scripts/translate.py
"""

import argparse
import os
import sys
from pathlib import Path

# Khắc phục lỗi xung đột thư viện libiomp5md.dll trên Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Thêm thư mục gốc vào sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.data import ROOT, read_json
from src.models import Transformer
from src.tokenizer import SharedTokenizer


def load_model(checkpoint_path: Path, config_path: Path, data_dir: Path, device: torch.device):
    """Nạp tokenizer và mô hình Transformer từ checkpoint đã lưu."""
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

    return model, tokenizer


def translate_sentence(
    text: str,
    model: Transformer,
    tokenizer: SharedTokenizer,
    device: torch.device,
    max_len: int = 150,
    decoding: str = "greedy",
    beam_size: int = 4,
    alpha: float = 0.6,
) -> str:
    """Dịch một câu tiếng Anh sang tiếng Việt bằng Greedy hoặc Beam Search."""
    token_ids = tokenizer.encode(text)
    src = torch.tensor([token_ids], dtype=torch.long, device=device)
    src_mask = torch.zeros_like(src, dtype=torch.bool, device=device)

    with torch.no_grad():
        if decoding in ("beam", "beam4", "beam_search"):
            generated_ids = model.generate_beam_search(
                src=src,
                src_padding_mask=src_mask,
                beam_size=beam_size,
                max_len=max_len,
                alpha=alpha,
            )
        else:
            generated_ids = model.generate_greedy(
                src=src,
                src_padding_mask=src_mask,
                max_len=max_len,
            )

    output_ids = generated_ids[0].cpu().tolist()
    translation = tokenizer.decode(output_ids)
    return translation


def main():
    parser = argparse.ArgumentParser(description="Dịch máy Anh - Việt tương tác với Transformer")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/transformer-42.pt", help="Đường dẫn file checkpoint")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/transformer.json", help="Đường dẫn file cấu hình JSON")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Thư mục chứa dữ liệu và BPE")
    parser.add_argument("--text", type=str, default=None, help="Câu tiếng Anh cần dịch trực tiếp")
    parser.add_argument("--decoding", type=str, default="greedy", choices=["greedy", "beam", "beam4"], help="Chiến lược giải mã: greedy hoặc beam")
    parser.add_argument("--beam-size", type=int, default=4, help="Kích thước chùm tia (beam size) khi dùng beam search")
    parser.add_argument("--alpha", type=float, default=0.6, help="Hệ số chuẩn hóa độ dài GNMT cho beam search")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        print(f"Lỗi: Không tìm thấy checkpoint tại {args.checkpoint}. Hãy chạy huấn luyện trước!")
        return

    device = torch.device(args.device)
    print(f"--- Đang nạp mô hình từ {args.checkpoint.name} ({device}) ---")
    model, tokenizer = load_model(args.checkpoint, args.config, args.data_dir, device)
    print(f"Mô hình đã sẵn sàng! (Chiến lược giải mã: {args.decoding.upper()}{f', beam={args.beam_size}' if 'beam' in args.decoding else ''})\n")

    if args.text:
        vi_text = translate_sentence(args.text, model, tokenizer, device, decoding=args.decoding, beam_size=args.beam_size, alpha=args.alpha)
        print(f"[Tiếng Anh] : {args.text}")
        print(f"[Tiếng Việt]: {vi_text}")
        return

    print("=== CHẾ ĐỘ DỊCH TƯƠNG TÁC (Nhập 'q' hoặc 'exit' để thoát) ===")
    while True:
        try:
            en_text = input("\nNhập câu tiếng Anh: ").strip()
            if not en_text:
                continue
            if en_text.lower() in ("q", "quit", "exit"):
                print("Tạm biệt!")
                break

            vi_text = translate_sentence(en_text, model, tokenizer, device, decoding=args.decoding, beam_size=args.beam_size, alpha=args.alpha)
            print(f" Dịch tiếng Việt : {vi_text}")
        except KeyboardInterrupt:
            print("\nTạm biệt!")
            break


if __name__ == "__main__":
    main()

