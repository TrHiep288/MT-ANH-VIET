"""Xuất log TensorBoard cho mô hình Transformer Seed 42 từ history.json."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torch.utils.tensorboard import SummaryWriter
from src.data import ROOT, read_json


def export_tensorboard(history_path: Path, tb_dir: Path) -> int:
    """Đọc lịch sử huấn luyện từ JSON và ghi các scalar chuẩn vào TensorBoard."""
    history = read_json(history_path)
    if not isinstance(history, list) or not history:
        raise ValueError(f"Lịch sử huấn luyện không hợp lệ: {history_path}")

    tb_dir.mkdir(parents=True, exist_ok=True)
    for old_event in tb_dir.glob("events.out.tfevents.*"):
        old_event.unlink()
    writer = SummaryWriter(log_dir=str(tb_dir))
    try:
        for row in history:
            epoch = int(row["epoch"])
            writer.add_scalar("Loss/Train", float(row["train_loss"]), epoch)
            writer.add_scalar("Loss/Dev", float(row["dev_loss"]), epoch)
            writer.add_scalar("Metric/Dev_BLEU", float(row["dev_bleu"]), epoch)
            if row.get("learning_rate") is not None:
                writer.add_scalar("Hyperparameters/Learning_Rate", float(row["learning_rate"]), epoch)
        writer.flush()
    finally:
        writer.close()
    return len(history)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history",
        type=Path,
        default=ROOT / "reports/transformer_seed42/history.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/tensorboard/transformer-42",
    )
    args = parser.parse_args(argv)
    count = export_tensorboard(args.history, args.output_dir)
    print(f"Đã xuất thành công {count} epochs từ {args.history} vào {args.output_dir}")


if __name__ == "__main__":
    main()
