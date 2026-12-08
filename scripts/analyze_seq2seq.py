"""Chọn 20 câu test theo độ dài và vẽ attention từ checkpoint đã khóa."""

import argparse
import csv
from pathlib import Path
import random
import sys

import torch
from sacrebleu.metrics import BLEU

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.attention_maps import save_attention_map
from src.data import read_lines
from src.inference.predictor import Seq2SeqPredictor


BUCKETS = (
    ("1–10 từ", 1, 10),
    ("11–20 từ", 11, 20),
    ("21–40 từ", 21, 40),
    (">40 từ", 41, float("inf")),
)
ATTENTION_ROWS = (571, 141, 319)  # Số dòng 1-based trong test.


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "runs/seq2seq_b16_seed42/best.pt",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=ROOT / "reports/seq2seq_b16_seed42/test_predictions.txt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports/seq2seq_b16_seed42",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args(argv)


def select_rows(sources: list[str]) -> list[tuple[str, int, int]]:
    """Chọn ngẫu nhiên có seed cố định, năm câu cho mỗi nhóm độ dài."""
    lengths = [len(source.split()) for source in sources]
    rng = random.Random(42)
    selected = []
    for label, low, high in BUCKETS:
        candidates = [
            index for index, length in enumerate(lengths) if low <= length <= high
        ]
        if len(candidates) < 5:
            raise ValueError(f"Nhóm {label} có ít hơn năm câu")
        for index in sorted(rng.sample(candidates, 5)):
            selected.append((label, index, lengths[index]))
    return selected


def analyze(args):
    """Ghi 20 ví dụ và ba ảnh, giữ nguyên câu gốc/reference/dự đoán."""
    processed = args.data_dir / "processed"
    sources = read_lines(processed / "test.en")
    references = read_lines(args.data_dir / "references/test.vi")
    ids = read_lines(processed / "test.ids")
    predictions = read_lines(args.predictions)
    sizes = (len(sources), len(references), len(ids), len(predictions))
    if len(set(sizes)) != 1:
        raise ValueError(f"Số dòng test không khớp: {sizes}")

    selected = select_rows(sources)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metric = BLEU(
        tokenize="13a", lowercase=False, smooth_method="exp",
        effective_order=False, force=True,
    )
    length_csv = args.output_dir / "length_bleu.csv"
    with length_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("length_group", "sentences", "corpus_bleu"))
        for label, low, high in BUCKETS:
            indices = [
                index for index, source in enumerate(sources)
                if low <= len(source.split()) <= high
            ]
            score = metric.corpus_score(
                [predictions[index] for index in indices],
                [[references[index] for index in indices]],
            )
            writer.writerow((label, len(indices), f"{score.score:.4f}"))
    print(f"Saved length groups: {length_csv}", flush=True)

    csv_path = args.output_dir / "analysis_examples.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("test_row", "original_id", "length_group", "source_words",
             "source", "reference", "prediction")
        )
        for label, index, length in selected:
            writer.writerow(
                (index + 1, ids[index], label, length,
                 sources[index], references[index], predictions[index])
            )
    print(f"Saved {len(selected)} examples: {csv_path}", flush=True)

    selected_rows = {index + 1 for _, index, _ in selected}
    if not set(ATTENTION_ROWS).issubset(selected_rows):
        raise ValueError("Các dòng vẽ attention phải nằm trong 20 ví dụ")
    torch.set_num_threads(2)
    predictor = Seq2SeqPredictor.from_checkpoint(
        args.checkpoint, data_dir=args.data_dir, device=args.device
    )
    for row in ATTENTION_ROWS:
        index = row - 1
        result = predictor.translate(sources[index], return_attention=True)
        if result["translation"] != predictions[index]:
            raise RuntimeError(
                f"Dòng {row}: suy luận một câu không khớp file predictions; "
                "cần kiểm tra trước khi liên hệ heatmap với bản dịch đã chấm."
            )
        image_path = args.output_dir / f"attention_test_{row:04d}.png"
        save_attention_map(result, image_path, title=f"Test dòng {row}")
        print(f"Saved attention for row {row}: {image_path}", flush=True)


if __name__ == "__main__":
    analyze(parse_args())
