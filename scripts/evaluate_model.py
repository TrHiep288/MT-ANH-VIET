"""Đánh giá độc lập checkpoint Transformer trên tập Dev và Test theo giao thức src.evaluate.

Hỗ trợ đánh giá Beam Search (beam_size=4) hoặc Greedy Decoding, tự động khóa selection và cập nhật bảng tổng kết kết quả.
"""

import sys
from pathlib import Path

# Thêm thư mục gốc vào sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import math
import torch
from torch.utils.data import DataLoader

from src.data import ROOT, read_json, write_lines, sha256
from src.dataset import TranslationDataset, collate_batch
from src.models import Transformer
from src.evaluate import score, freeze
from src.tokenizer import resolve_tokenizer_dir
from src.train_transformer import generate_translations
from scripts.summarize_results import summarize

FIXED_BEAMS = {"beam2": 2, "beam4": 4, "beam6": 6}
ARCHITECTURE_DEFAULTS = {
    "d_model": 256,
    "nhead": 4,
    "num_encoder_layers": 3,
    "num_decoder_layers": 3,
    "dim_feedforward": 1024,
    "dropout": 0.1,
    "share_embeddings": True,
}


def _validate_checkpoint_config(config: dict, checkpoint: dict) -> None:
    """Đối chiếu kiến trúc và warm-up; cấu hình giải mã có thể thay đổi."""
    checkpoint_config = checkpoint.get("config")
    if not isinstance(checkpoint_config, dict) or not checkpoint_config:
        raise ValueError("Checkpoint thiếu cấu hình huấn luyện để đối chiếu với --config.")

    defaults = {"model": "transformer", "tokenizer": "bpe", **ARCHITECTURE_DEFAULTS, "warmup_steps": 4000}
    differences = []
    for key, default in defaults.items():
        configured = config.get(key, default)
        trained = checkpoint_config.get(key, default)
        if configured != trained:
            differences.append(f"{key} (--config={configured!r}, checkpoint={trained!r})")
    if differences:
        raise ValueError("Cấu hình không khớp checkpoint Transformer: " + ", ".join(differences))


def _resolve_decoding_settings(args, config: dict) -> tuple[str, int, float]:
    """Hợp nhất cấu hình giải mã từ CLI và config, phát hiện xung đột beam_size."""
    raw_alpha = args.length_penalty if args.length_penalty is not None else config.get("length_penalty", 0.6)
    if isinstance(raw_alpha, bool) or not isinstance(raw_alpha, (int, float)):
        raise ValueError("length_penalty (alpha) phải là số thực hữu hạn không âm")
    alpha = float(raw_alpha)
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("length_penalty (alpha) phải hữu hạn và không âm")

    if args.decoding is not None:
        decoding = args.decoding
    elif args.beam_size is not None:
        if isinstance(args.beam_size, bool) or not isinstance(args.beam_size, int) or args.beam_size < 1:
            raise ValueError("beam_size phải là số nguyên dương")
        if args.beam_size == 1:
            decoding = "greedy"
        elif args.beam_size in FIXED_BEAMS.values():
            decoding = f"beam{args.beam_size}"
        else:
            decoding = "beam"
    else:
        decoding = config.get("decoding", "beam4")

    if args.beam_size is not None:
        beam_size = args.beam_size
    elif decoding in FIXED_BEAMS:
        beam_size = FIXED_BEAMS[decoding]
    elif decoding == "greedy":
        beam_size = 1
    else:
        beam_size = config.get("beam_size", 4)

    if isinstance(beam_size, bool) or not isinstance(beam_size, int) or beam_size < 1:
        raise ValueError("beam_size phải là số nguyên dương")
    if decoding in FIXED_BEAMS and beam_size != FIXED_BEAMS[decoding]:
        raise ValueError(f"--decoding {decoding} yêu cầu --beam-size {FIXED_BEAMS[decoding]} (nhận {beam_size})")
    return decoding, beam_size, alpha


def _resolve_train_seconds(checkpoint: dict, results_dir: Path, run_stem: str, seed: int):
    """Lấy thời gian train thật từ checkpoint hoặc JSON kết quả cũ; không điền số giả."""
    value = checkpoint.get("total_train_seconds")
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    for candidate in (
        results_dir / f"runs/{run_stem}.test.json",
        ROOT / f"reports/transformer_seed{seed}/scores/{run_stem}.test.json",
    ):
        if candidate.exists():
            recorded = read_json(candidate).get("train_seconds")
            if isinstance(recorded, (int, float)) and recorded > 0:
                return float(recorded)
    return None


def parse_args(argv=None):
    """Đọc cấu hình lệnh cho quá trình đánh giá mô hình Transformer."""
    parser = argparse.ArgumentParser(description="Đánh giá checkpoint Transformer với Beam Search hoặc Greedy")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/transformer-42.pt")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/transformer_beam4.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--tokenizer-dir", type=Path, default=None, help="Thư mục tokenizer (mặc định <data-dir>/bpe)")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--decoding", choices=("greedy", "beam", "beam2", "beam4", "beam6"), default=None)
    parser.add_argument("--beam-size", type=int, default=None)
    parser.add_argument("--length-penalty", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true", help="Tắt autocast FP16 khi giải mã trên CUDA (đo tốc độ FP32)")
    parser.add_argument("--no-warmup", action="store_true", help="Tắt bước CUDA warm-up trước khi bấm giờ giải mã")
    parser.add_argument("--dev-only", action="store_true", help="Chỉ chấm tập dev (dùng khi sweep beam size trên dev)")
    parser.add_argument(
        "--update-summary",
        action="store_true",
        help="Cập nhật lại results/summary.md và results/runs.csv từ results/runs/*.test.json (mặc định tắt để tránh ghi đè bảng chung)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = read_json(args.config)
    if not isinstance(config, dict):
        raise ValueError("--config phải chứa một đối tượng JSON.")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state_dict"), dict):
        raise ValueError("Checkpoint Transformer phải chứa model_state_dict hợp lệ.")
    _validate_checkpoint_config(config, checkpoint)

    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    decoding, beam_size, alpha = _resolve_decoding_settings(args, config)
    amp_enabled = (not args.no_amp) and device.type == "cuda"

    print(f"=== ĐÁNH GIÁ MÔ HÌNH TRANSFORMER (Decoding: {decoding.upper()}, k={beam_size}) ===")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Config: {args.config} (SHA256: {sha256(args.config)[:10]}...)")
    print(f"Seed: {args.seed}")
    print(f"Thiết bị: {device_name} ({device}) | Precision: {'AMP FP16' if amp_enabled else 'FP32'} | Warm-up: {'tắt' if args.no_warmup else 'bật'}")

    # Nạp dữ liệu
    tokenizer_dir = resolve_tokenizer_dir(args.data_dir, config, args.tokenizer_dir)
    ckpt_tok_hash = checkpoint.get("tokenizer_metadata_sha256")
    actual_tok_hash = sha256(tokenizer_dir / "metadata.json")
    if ckpt_tok_hash is not None and ckpt_tok_hash != actual_tok_hash:
        raise ValueError(
            f"Tokenizer không khớp checkpoint Transformer (checkpoint={ckpt_tok_hash[:12]}, --tokenizer-dir={actual_tok_hash[:12]})."
        )
    dev_dataset = TranslationDataset(args.data_dir, "dev", tokenizer_dir=tokenizer_dir)
    tokenizer = dev_dataset.tokenizer
    vocab_size = len(tokenizer)
    print(f"Tokenizer: {tokenizer.metadata.get('algorithm', 'bpe')} ({tokenizer_dir}, vocab={vocab_size})")
    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    # Nạp mô hình
    model = Transformer(
        vocab_size=vocab_size,
        d_model=config.get("d_model", ARCHITECTURE_DEFAULTS["d_model"]),
        nhead=config.get("nhead", ARCHITECTURE_DEFAULTS["nhead"]),
        num_encoder_layers=config.get("num_encoder_layers", ARCHITECTURE_DEFAULTS["num_encoder_layers"]),
        num_decoder_layers=config.get("num_decoder_layers", ARCHITECTURE_DEFAULTS["num_decoder_layers"]),
        d_ff=config.get("dim_feedforward", ARCHITECTURE_DEFAULTS["dim_feedforward"]),
        dropout=config.get("dropout", ARCHITECTURE_DEFAULTS["dropout"]),
        max_len=5000,
        share_embeddings=config.get("share_embeddings", ARCHITECTURE_DEFAULTS["share_embeddings"]),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    total_params = model.count_parameters()

    stem = args.checkpoint.stem
    seed_str = str(args.seed)
    run_stem = stem if stem == seed_str or stem.endswith((f"-{seed_str}", f"_{seed_str}")) else f"transformer-{seed_str}"
    train_seconds = _resolve_train_seconds(checkpoint, args.results_dir, run_stem, args.seed)

    if decoding == "beam":
        suffix = f"-beam{beam_size}"
    else:
        suffix = f"-{decoding}" if decoding != "greedy" else ""
    runs_dir = args.results_dir / "runs"
    selections_dir = args.results_dir / "selections"
    runs_dir.mkdir(parents=True, exist_ok=True)
    selections_dir.mkdir(parents=True, exist_ok=True)

    dev_hyp_path = args.results_dir / f"{run_stem}{suffix}.dev.txt"
    test_hyp_path = args.results_dir / f"{run_stem}{suffix}.test.txt"
    dev_run_output = runs_dir / f"{run_stem}{suffix}.dev.json"
    selection_output = selections_dir / f"{run_stem}{suffix}.json"
    test_run_output = runs_dir / f"{run_stem}{suffix}.test.json"

    protected_outputs = [dev_run_output] if args.dev_only else [dev_run_output, selection_output, test_run_output]
    for protected in protected_outputs:
        if protected.exists():
            raise FileExistsError(f"Kết quả đánh giá đã tồn tại (write_once): {protected}")

    # 1. Sinh bản dịch và chấm điểm DEV
    print("\n[1/3] Đang sinh bản dịch trên tập DEV...")
    dev_hyps, dev_decode_seconds = generate_translations(
        model=model,
        dataloader=dev_loader,
        tokenizer=tokenizer,
        device=device,
        max_len=config.get("max_len", 150),
        decoding=decoding,
        beam_size=beam_size,
        alpha=alpha,
        use_amp=not args.no_amp,
        warmup=not args.no_warmup,
    )
    write_lines(dev_hyp_path, dev_hyps)
    dev_speed = len(dev_hyps) / dev_decode_seconds if dev_decode_seconds > 0 else 0.0
    print(f"Dev: {len(dev_hyps)} câu hoàn thành trong {dev_decode_seconds:.2f}s ({dev_speed:.1f} câu/giây)")

    score_dev_args = argparse.Namespace(
        split="dev",
        model="transformer",
        seed=args.seed,
        checkpoint=args.checkpoint,
        config=args.config,
        decoding=decoding,
        hyp=dev_hyp_path,
        hyp_format="text",
        output=dev_run_output,
        data_dir=args.data_dir,
        tokenizer_dir=tokenizer_dir,
        selection=None,
        train_seconds=train_seconds,
        decode_seconds=dev_decode_seconds,
        parameters=total_params,
        device=device_name,
    )
    dev_res = score(score_dev_args)
    print(f"-> DEV SacreBLEU: {dev_res['bleu']:.2f} ({dev_run_output})")

    if args.dev_only:
        print("\nĐã hoàn tất đánh giá DEV (--dev-only); bỏ qua khóa và chấm TEST.")
        return

    # 2. Khóa Selection (tuân thủ write_once của src.evaluate, không unlink ghi đè)
    print("\n[2/3] Đang khóa selection...")
    freeze([str(dev_run_output)], selection_output)
    print(f"-> Đã khóa selection tại {selection_output}")

    # 3. Sinh bản dịch và chấm điểm TEST
    test_dataset = TranslationDataset(args.data_dir, "test", tokenizer_dir=tokenizer_dir)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
    print("\n[3/3] Đang sinh bản dịch trên tập TEST...")
    test_hyps, test_decode_seconds = generate_translations(
        model=model,
        dataloader=test_loader,
        tokenizer=tokenizer,
        device=device,
        max_len=config.get("max_len", 150),
        decoding=decoding,
        beam_size=beam_size,
        alpha=alpha,
        use_amp=not args.no_amp,
        warmup=not args.no_warmup,
    )
    write_lines(test_hyp_path, test_hyps)
    test_speed = len(test_hyps) / test_decode_seconds if test_decode_seconds > 0 else 0.0
    print(f"Test: {len(test_hyps)} câu hoàn thành trong {test_decode_seconds:.2f}s ({test_speed:.1f} câu/giây)")

    score_test_args = argparse.Namespace(
        split="test",
        model="transformer",
        seed=args.seed,
        checkpoint=args.checkpoint,
        config=args.config,
        decoding=decoding,
        hyp=test_hyp_path,
        hyp_format="text",
        output=test_run_output,
        data_dir=args.data_dir,
        tokenizer_dir=tokenizer_dir,
        selection=selection_output,
        train_seconds=train_seconds,
        decode_seconds=test_decode_seconds,
        parameters=total_params,
        device=device_name,
    )
    test_res = score(score_test_args)
    print(f"-> TEST SacreBLEU: {test_res['bleu']:.2f}")

    # 4. Cập nhật summary.md và runs.csv chỉ khi được yêu cầu tường minh
    if args.update_summary:
        all_test_runs = sorted(runs_dir.glob("*.test.json"))
        if all_test_runs:
            summarize(all_test_runs, args.results_dir)
            print("\nĐã cập nhật bảng tổng kết tại results/summary.md và results/runs.csv!")
    else:
        print("\nGiữ nguyên results/summary.md và results/runs.csv (dùng scripts/summarize_results.py hoặc --update-summary để tổng hợp bảng chung).")
    print(f"=======================================================")
    print(f" KẾT QUẢ ĐÁNH GIÁ {decoding.upper()} (k={beam_size})")
    print(f"Mô hình: Transformer (Ngô Trọng Hiệp - 24022325)")
    print(f"Tập TEST (tst2013) BLEU: {test_res['bleu']:.2f}")
    print(f"Tốc độ giải mã: {test_speed:.1f} câu/giây")
    print(f"=======================================================")


if __name__ == "__main__":
    main()
