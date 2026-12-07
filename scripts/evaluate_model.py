"""Đánh giá độc lập checkpoint Transformer trên tập Dev và Test theo giao thức src.evaluate.

Hỗ trợ đánh giá Beam Search (beam_size=4) hoặc Greedy Decoding, tự động khóa selection và cập nhật bảng tổng kết kết quả.
"""

import os
import sys
from pathlib import Path

# Thêm thư mục gốc vào sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import time
import torch
from torch.utils.data import DataLoader

from src.data import ROOT, read_json, write_lines, sha256
from src.dataset import TranslationDataset, collate_batch
from src.models import Transformer
from src.evaluate import score, freeze
from src.train import generate_translations
from scripts.summarize_results import summarize


def main():
    parser = argparse.ArgumentParser(description="Đánh giá checkpoint Transformer với Beam Search hoặc Greedy")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/transformer-42.pt")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/transformer_beam4.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--decoding", type=str, default="beam4")
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--length-penalty", type=float, default=0.6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true", help="Tắt autocast FP16 khi giải mã trên CUDA (đo tốc độ FP32)")
    args = parser.parse_args()

    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    config = read_json(args.config)

    print(f"=== ĐÁNH GIÁ MÔ HÌNH TRANSFORMER (Decoding: {args.decoding.upper()}) ===")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Config: {args.config} (SHA256: {sha256(args.config)[:10]}...)")
    print(f"Seed: {args.seed}")
    print(f"Thiết bị: {device_name} ({device}) | AMP giải mã: {'tắt' if args.no_amp or device.type != 'cuda' else 'bật'}")

    # Nạp dữ liệu
    dev_dataset = TranslationDataset(args.data_dir, "dev")
    test_dataset = TranslationDataset(args.data_dir, "test")
    tokenizer = dev_dataset.tokenizer
    vocab_size = len(tokenizer)

    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    # Nạp mô hình
    model = Transformer(
        vocab_size=vocab_size,
        d_model=config.get("d_model", 256),
        nhead=config.get("nhead", 4),
        num_encoder_layers=config.get("num_encoder_layers", 3),
        num_decoder_layers=config.get("num_decoder_layers", 3),
        d_ff=config.get("dim_feedforward", 1024),
        dropout=config.get("dropout", 0.1),
        max_len=5000,
        share_embeddings=config.get("share_embeddings", True),
    ).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    total_params = model.count_parameters()

    # Lấy thông tin train_seconds từ run trước nếu có
    train_seconds = 6197.77
    existing_greedy = args.results_dir / f"runs/transformer-{args.seed}.test.json"
    if existing_greedy.exists():
        train_seconds = read_json(existing_greedy).get("train_seconds", 6197.77)

    suffix = f"-{args.decoding}" if args.decoding != "greedy" else ""
    runs_dir = args.results_dir / "runs"
    selections_dir = args.results_dir / "selections"
    runs_dir.mkdir(parents=True, exist_ok=True)
    selections_dir.mkdir(parents=True, exist_ok=True)

    dev_hyp_path = args.results_dir / f"transformer-{args.seed}{suffix}.dev.txt"
    test_hyp_path = args.results_dir / f"transformer-{args.seed}{suffix}.test.txt"
    dev_run_output = runs_dir / f"transformer-{args.seed}{suffix}.dev.json"
    selection_output = selections_dir / f"transformer-{args.seed}{suffix}.json"
    test_run_output = runs_dir / f"transformer-{args.seed}{suffix}.test.json"

    # 1. Sinh bản dịch và chấm điểm DEV
    print("\n[1/3] Đang sinh bản dịch trên tập DEV...")
    dev_hyps, dev_decode_seconds = generate_translations(
        model=model,
        dataloader=dev_loader,
        tokenizer=tokenizer,
        device=device,
        max_len=config.get("max_len", 150),
        decoding=args.decoding,
        beam_size=args.beam_size,
        alpha=args.length_penalty,
        use_amp=not args.no_amp,
    )
    write_lines(dev_hyp_path, dev_hyps)
    print(f"Dev: {len(dev_hyps)} câu hoàn thành trong {dev_decode_seconds:.2f}s ({len(dev_hyps) / dev_decode_seconds:.1f} câu/giây)")

    if dev_run_output.exists():
        dev_run_output.unlink()

    score_dev_args = argparse.Namespace(
        split="dev",
        model="transformer",
        seed=args.seed,
        checkpoint=args.checkpoint,
        config=args.config,
        decoding=args.decoding,
        hyp=dev_hyp_path,
        hyp_format="text",
        output=dev_run_output,
        data_dir=args.data_dir,
        selection=None,
        train_seconds=train_seconds,
        decode_seconds=dev_decode_seconds,
        parameters=total_params,
        device=device_name,
    )
    dev_res = score(score_dev_args)
    print(f"-> DEV SacreBLEU: {dev_res['bleu']:.2f}")

    # 2. Khóa Selection
    print("\n[2/3] Đang khóa selection...")
    if selection_output.exists():
        selection_output.unlink()
    freeze([str(dev_run_output)], selection_output)
    print(f"-> Đã khóa selection tại {selection_output}")

    # 3. Sinh bản dịch và chấm điểm TEST
    print("\n[3/3] Đang sinh bản dịch trên tập TEST...")
    test_hyps, test_decode_seconds = generate_translations(
        model=model,
        dataloader=test_loader,
        tokenizer=tokenizer,
        device=device,
        max_len=config.get("max_len", 150),
        decoding=args.decoding,
        beam_size=args.beam_size,
        alpha=args.length_penalty,
        use_amp=not args.no_amp,
    )
    write_lines(test_hyp_path, test_hyps)
    print(f"Test: {len(test_hyps)} câu hoàn thành trong {test_decode_seconds:.2f}s ({len(test_hyps) / test_decode_seconds:.1f} câu/giây)")

    if test_run_output.exists():
        test_run_output.unlink()

    score_test_args = argparse.Namespace(
        split="test",
        model="transformer",
        seed=args.seed,
        checkpoint=args.checkpoint,
        config=args.config,
        decoding=args.decoding,
        hyp=test_hyp_path,
        hyp_format="text",
        output=test_run_output,
        data_dir=args.data_dir,
        selection=selection_output,
        train_seconds=train_seconds,
        decode_seconds=test_decode_seconds,
        parameters=total_params,
        device=device_name,
    )
    test_res = score(score_test_args)
    print(f"-> TEST SacreBLEU: {test_res['bleu']:.2f}")

    # 4. Cập nhật summary.md và runs.csv
    all_test_runs = sorted(runs_dir.glob("*.test.json"))
    summarize(all_test_runs, args.results_dir)
    print("\nĐã cập nhật bảng tổng kết tại results/summary.md và results/runs.csv!")
    print(f"=======================================================")
    print(f" KẾT QUẢ ĐÁNH GIÁ BEAM SEARCH (k={args.beam_size})")
    print(f"Mô hình: Transformer (Ngô Trọng Hiệp - 24022325)")
    print(f"Tập TEST (tst2013) BLEU: {test_res['bleu']:.2f}")
    print(f"Tốc độ giải mã: {len(test_hyps) / test_decode_seconds:.1f} câu/giây")
    print(f"=======================================================")


if __name__ == "__main__":
    main()
