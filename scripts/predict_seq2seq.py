"""Tạo bản dịch dev/test từ checkpoint Seq2seq đã huấn luyện."""

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
from time import perf_counter

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import read_json, sha256, write_json, write_lines
from src.dataset import TranslationDataset, collate_batch
from src.inference.predictor import (
    FIXED_BEAM_SIZES,
    VALID_DECODING_STRATEGIES,
    Seq2SeqPredictor,
    _validate_strategy_and_beam,
    decode_batch,
)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _load_decoding_config(config_path: Path) -> tuple[dict, str]:
    """Đọc và kiểm tra cấu hình suy luận từ file JSON."""
    config = read_json(config_path)
    if not isinstance(config, dict) or config.get("model") != "seq2seq":
        raise ValueError("File cấu hình phải là JSON object với model='seq2seq'")
    decoding = config.get("decoding")
    if not isinstance(decoding, dict):
        raise ValueError("File cấu hình thiếu mục decoding")
    strategy = decoding.get("strategy")
    if strategy not in VALID_DECODING_STRATEGIES:
        raise ValueError(f"decoding.strategy trong config phải thuộc {VALID_DECODING_STRATEGIES}")
    precision = decoding.get("precision", "float32")
    if precision != "float32":
        raise ValueError("decoding.precision trong config phải là 'float32'")
    suppress_tokens = decoding.get("suppress_tokens")
    if suppress_tokens is not None and (
        not isinstance(suppress_tokens, list) or set(suppress_tokens) != {"<pad>", "<bos>"}
    ):
        raise ValueError("decoding.suppress_tokens phải chặn đúng <pad> và <bos>")
    max_new_tokens = decoding.get("max_new_tokens")
    if max_new_tokens is not None and (
        isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1
    ):
        raise ValueError("decoding.max_new_tokens trong config phải là số nguyên dương")
    if strategy != "greedy":
        beam_size = decoding.get("beam_size", FIXED_BEAM_SIZES.get(strategy, 4))
        alpha = decoding.get("alpha", 0.6)
        _validate_strategy_and_beam(strategy, beam_size, alpha)
        if decoding.get("length_penalty", "gnmt") != "gnmt":
            raise ValueError(f"decoding.length_penalty cho {strategy} phải là 'gnmt'")
    return config, sha256(config_path)


def parse_args(argv=None):
    """Đọc checkpoint, tập cần dịch và nơi lưu các câu dự đoán."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Đường dẫn tới best.pt hoặc checkpoint tương thích")
    parser.add_argument("--config", type=Path, default=None,
                        help="File cấu hình JSON tùy chọn để lấy mặc định decoding và kiểm tra nhất quán")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="Thư mục dữ liệu đã chuẩn bị")
    parser.add_argument("--split", choices=("dev", "test"), required=True,
                        help="Tập cần dịch; thứ tự đầu ra giữ nguyên thứ tự tập")
    parser.add_argument("--output", type=Path, required=True,
                        help="File văn bản đầu ra, mỗi dòng là một bản dịch")
    parser.add_argument("--metrics-output", type=Path, default=None,
                        help="File JSON tùy chọn lưu thiết bị, số tham số và thời gian giải mã")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Số câu giải mã cùng lúc (mặc định theo --config hoặc 16)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Thiết bị suy luận; auto tự chọn CUDA nếu có")
    parser.add_argument("--cpu-threads", type=int, default=2,
                        help="Số luồng CPU dùng khi chạy suy luận")
    parser.add_argument("--decoding", choices=VALID_DECODING_STRATEGIES, default=None,
                        help="Chiến lược giải mã (mặc định theo --config hoặc greedy)")
    parser.add_argument("--beam-size", type=int, default=None,
                        help="Số giả thuyết giữ lại cho Beam Search (2, 4, 6 hoặc tùy chọn với --decoding beam)")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Alpha của length penalty GNMT khi dùng beam4")
    parser.add_argument("--max-new-tokens", type=int, default=None,
                        help="Giới hạn token sinh; mặc định theo --config, greedy lấy từ checkpoint, beam4 là 149")
    parser.add_argument("--no-warmup", action="store_true",
                        help="Không chạy bước warm-up trên CUDA trước khi đo thời gian")
    parser.add_argument("--quiet", action="store_true",
                        help="Không in tiến độ theo batch")
    args = parser.parse_args(argv)

    if args.batch_size is not None and args.batch_size < 1:
        parser.error("batch_size phải lớn hơn 0")
    if args.cpu_threads < 1:
        parser.error("cpu_threads phải lớn hơn 0")
    if args.alpha is not None and (not math.isfinite(args.alpha) or args.alpha < 0):
        parser.error("--alpha phải là số hữu hạn không âm")
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error("--max-new-tokens phải lớn hơn 0")
    if not args.checkpoint.is_file():
        parser.error(f"Không tìm thấy checkpoint: {args.checkpoint}")
    if args.config is not None and not args.config.is_file():
        parser.error(f"Không tìm thấy config: {args.config}")
    if args.output.exists():
        parser.error(f"File đầu ra đã tồn tại; chọn đường dẫn khác: {args.output}")
    if args.metrics_output is not None and args.metrics_output.exists():
        parser.error(f"File metrics đã tồn tại; chọn đường dẫn khác: {args.metrics_output}")
    return args


def _resolve_settings(args, predictor: Seq2SeqPredictor):
    """Hợp nhất tham số từ --config, CLI và checkpoint, từ chối cấu hình mâu thuẫn."""
    config = None
    config_sha256 = None
    batch_size = 16
    strategy = predictor.strategy
    beam_size = predictor.beam_size
    alpha = predictor.alpha
    config_max_tokens = None

    if args.config is not None:
        config, config_sha256 = _load_decoding_config(args.config)
        decoding_cfg = config["decoding"]
        strategy = decoding_cfg["strategy"]
        beam_size = decoding_cfg.get("beam_size", FIXED_BEAM_SIZES.get(strategy, 4))
        alpha = float(decoding_cfg.get("alpha", 0.6))
        config_max_tokens = decoding_cfg.get("max_new_tokens")
        batching_cfg = config.get("batching")
        if isinstance(batching_cfg, dict) and isinstance(batching_cfg.get("batch_size"), int):
            batch_size = batching_cfg["batch_size"]

        if args.decoding is not None and args.decoding != strategy:
            raise ValueError(f"--decoding={args.decoding} mâu thuẫn với config ({strategy})")
        if (args.max_new_tokens is not None and config_max_tokens is not None
                and args.max_new_tokens != config_max_tokens):
            raise ValueError(f"--max-new-tokens={args.max_new_tokens} mâu thuẫn với config ({config_max_tokens})")
        if strategy != "greedy":
            if args.beam_size is not None and args.beam_size != beam_size:
                raise ValueError(f"--beam-size={args.beam_size} mâu thuẫn với config ({beam_size})")
            if args.alpha is not None and not math.isclose(args.alpha, alpha, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"--alpha={args.alpha} mâu thuẫn với config ({alpha})")

    if args.batch_size is not None:
        batch_size = args.batch_size
    if args.decoding is not None:
        strategy = args.decoding
        if args.config is None and args.beam_size is None and strategy in FIXED_BEAM_SIZES:
            beam_size = FIXED_BEAM_SIZES[strategy]
    if args.beam_size is not None:
        beam_size = args.beam_size
    if args.alpha is not None:
        alpha = float(args.alpha)

    if strategy != "greedy":
        _validate_strategy_and_beam(strategy, beam_size, alpha)

    if args.max_new_tokens is not None:
        max_new_tokens = args.max_new_tokens
    elif config_max_tokens is not None:
        max_new_tokens = config_max_tokens
    elif strategy == predictor.strategy:
        max_new_tokens = predictor.max_new_tokens
    else:
        max_new_tokens = 149 if strategy == "beam4" else 150

    return {
        "batch_size": batch_size,
        "strategy": strategy,
        "beam_size": beam_size,
        "alpha": alpha,
        "max_new_tokens": max_new_tokens,
        "config_sha256": config_sha256,
    }


def predict(args):
    """Dịch theo thứ tự dữ liệu và ghi predictions thành một dòng mỗi câu."""
    torch.set_num_threads(args.cpu_threads)
    predictor = Seq2SeqPredictor.from_checkpoint(
        args.checkpoint,
        data_dir=args.data_dir,
        device=args.device,
    )
    settings = _resolve_settings(args, predictor)
    dataset = TranslationDataset(args.data_dir, args.split)
    model_device = predictor.model.encoder.embedding.weight.device
    device_name = torch.cuda.get_device_name(model_device) if model_device.type == "cuda" else "CPU"
    parameters = sum(p.numel() for p in predictor.model.parameters())

    loader = DataLoader(
        dataset,
        batch_size=settings["batch_size"],
        shuffle=False,
        drop_last=False,
        collate_fn=collate_batch,
        num_workers=0,
        pin_memory=model_device.type == "cuda",
    )

    warmup_performed = False
    if model_device.type == "cuda" and not args.no_warmup and len(dataset) > 0:
        warmup_batch = collate_batch([dataset[0]])
        decode_batch(
            predictor.model,
            predictor.tokenizer,
            warmup_batch["src"],
            warmup_batch["src_lengths"],
            warmup_batch["src_padding_mask"],
            strategy=settings["strategy"],
            beam_size=settings["beam_size"],
            alpha=settings["alpha"],
            max_new_tokens=min(8, settings["max_new_tokens"]),
        )
        _synchronize(model_device)
        warmup_performed = True

    hypotheses = []
    unfinished_sentences = 0
    _synchronize(model_device)
    started = perf_counter()
    for batch_number, batch in enumerate(loader, start=1):
        translations, result = decode_batch(
            predictor.model,
            predictor.tokenizer,
            batch["src"],
            batch["src_lengths"],
            batch["src_padding_mask"],
            strategy=settings["strategy"],
            beam_size=settings["beam_size"],
            alpha=settings["alpha"],
            max_new_tokens=settings["max_new_tokens"],
        )
        hypotheses.extend(translations)
        unfinished_sentences += int((~result.finished).sum().item())
        if not args.quiet and (batch_number % 10 == 0 or batch_number == len(loader)):
            print(f"Đã dịch {len(hypotheses)}/{len(dataset)} câu", flush=True)
    _synchronize(model_device)
    decode_seconds = perf_counter() - started

    if len(hypotheses) != len(dataset):
        raise RuntimeError(
            f"Số bản dịch không khớp: tạo {len(hypotheses)}, cần {len(dataset)}"
        )
    write_lines(args.output, hypotheses)
    sentences_per_second = len(hypotheses) / decode_seconds if decode_seconds > 0 else 0.0
    print(f"Đã lưu {len(hypotheses)} câu vào {args.output}", flush=True)
    print(
        f"Giải mã: {decode_seconds:.4f}s | "
        f"{sentences_per_second:.2f} câu/giây | "
        f"device={device_name} | params={parameters} | "
        f"strategy={settings['strategy']} | max_new_tokens={settings['max_new_tokens']} | "
        f"unfinished={unfinished_sentences}",
        flush=True,
    )
    if args.metrics_output is not None:
        metrics = {
            "schema_version": 1,
            "model": "seq2seq",
            "split": args.split,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": sha256(args.checkpoint),
            "config": str(args.config) if args.config is not None else None,
            "config_sha256": settings["config_sha256"],
            "output": str(args.output),
            "output_sha256": sha256(args.output),
            "device": device_name,
            "device_type": model_device.type,
            "parameters": parameters,
            "batch_size": settings["batch_size"],
            "decoding": settings["strategy"],
            "precision": "float32",
            "beam_size": settings["beam_size"] if settings["strategy"] != "greedy" else None,
            "alpha": settings["alpha"] if settings["strategy"] != "greedy" else None,
            "max_new_tokens": settings["max_new_tokens"],
            "warmup_performed": warmup_performed,
            "sentences": len(hypotheses),
            "unfinished_sentences": unfinished_sentences,
            "decode_seconds": decode_seconds,
            "sentences_per_second": sentences_per_second,
        }
        write_json(args.metrics_output, metrics)
        print(f"Đã lưu thông số giải mã vào {args.metrics_output}", flush=True)
    return hypotheses


def main(argv=None):
    args = parse_args(argv)
    try:
        predict(args)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
