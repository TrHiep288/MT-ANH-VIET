"""Tạo bản dịch dev/test từ checkpoint Seq2seq đã huấn luyện."""

import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import write_lines
from src.dataset import TranslationDataset, collate_batch
from src.inference.predictor import Seq2SeqPredictor, translate_batch


def parse_args(argv=None):
    """Đọc checkpoint, tập cần dịch và nơi lưu các câu dự đoán."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Đường dẫn tới best.pt hoặc checkpoint tương thích")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="Thư mục dữ liệu đã chuẩn bị")
    parser.add_argument("--split", choices=("dev", "test"), required=True,
                        help="Tập cần dịch; thứ tự đầu ra giữ nguyên thứ tự tập")
    parser.add_argument("--output", type=Path, required=True,
                        help="File văn bản đầu ra, mỗi dòng là một bản dịch")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Số câu giải mã cùng lúc")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Thiết bị suy luận; auto tự chọn CUDA nếu có")
    parser.add_argument("--cpu-threads", type=int, default=2,
                        help="Số luồng CPU dùng khi chạy suy luận")
    parser.add_argument("--quiet", action="store_true",
                        help="Không in tiến độ theo batch")
    args = parser.parse_args(argv)

    for name in ("batch_size", "cpu_threads"):
        if getattr(args, name) < 1:
            parser.error(f"{name} phải lớn hơn 0")
    if not args.checkpoint.is_file():
        parser.error(f"Không tìm thấy checkpoint: {args.checkpoint}")
    if args.output.exists():
        parser.error(f"File đầu ra đã tồn tại; chọn đường dẫn khác: {args.output}")
    return args


def predict(args):
    """Dịch theo thứ tự dữ liệu và ghi predictions thành một dòng mỗi câu."""
    torch.set_num_threads(args.cpu_threads)
    predictor = Seq2SeqPredictor.from_checkpoint(
        args.checkpoint,
        data_dir=args.data_dir,
        device=args.device,
    )
    dataset = TranslationDataset(args.data_dir, args.split)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_batch,
        num_workers=0,
        pin_memory=predictor.model.encoder.embedding.weight.device.type == "cuda",
    )

    hypotheses = []
    for batch_number, batch in enumerate(loader, start=1):
        translations, _ = translate_batch(
            predictor.model,
            predictor.tokenizer,
            batch["src"],
            batch["src_lengths"],
            batch["src_padding_mask"],
            max_new_tokens=predictor.max_new_tokens,
        )
        hypotheses.extend(translations)
        if not args.quiet and (batch_number % 10 == 0 or batch_number == len(loader)):
            print(f"Đã dịch {len(hypotheses)}/{len(dataset)} câu", flush=True)

    if len(hypotheses) != len(dataset):
        raise RuntimeError(
            f"Số bản dịch không khớp: tạo {len(hypotheses)}, cần {len(dataset)}"
        )
    write_lines(args.output, hypotheses)
    print(f"Đã lưu {len(hypotheses)} câu vào {args.output}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    predict(args)


if __name__ == "__main__":
    main()
