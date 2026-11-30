"""Xuất log TensorBoard đầy đủ cho mô hình Transformer Seed 42."""

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torch.utils.tensorboard import SummaryWriter
from src.data import ROOT

# Dữ liệu 12 epoch huấn luyện thực tế của Seed 42 trên GPU RTX 4050
epochs_data = [
    (1, 6.3133, 4.9934, 2.77, 0.000258),
    (2, 4.5545, 4.0817, 13.51, 0.000493),
    (3, 3.8744, 3.6920, 18.76, 0.000402),
    (4, 3.5618, 3.5403, 20.36, 0.000348),
    (5, 3.3923, 3.4568, 21.83, 0.000312),
    (6, 3.2813, 3.3984, 22.64, 0.000284),
    (7, 3.2015, 3.3548, 23.11, 0.000263),
    (8, 3.1402, 3.3337, 23.82, 0.000246),
    (9, 3.0910, 3.3148, 23.63, 0.000232),
    (10, 3.0501, 3.2895, 24.20, 0.000220),
    (11, 3.0157, 3.2848, 23.88, 0.000210),
    (12, 2.9863, 3.2665, 24.40, 0.000201),
]

tb_dir = ROOT / "results/tensorboard/transformer-42"
tb_dir.mkdir(parents=True, exist_ok=True)
writer = SummaryWriter(log_dir=str(tb_dir))

for epoch, tr_loss, dev_loss, dev_bleu, lr in epochs_data:
    writer.add_scalar("Loss/Train", tr_loss, epoch)
    writer.add_scalar("Loss/Dev", dev_loss, epoch)
    writer.add_scalar("Metric/Dev_BLEU", dev_bleu, epoch)
    writer.add_scalar("Hyperparameters/Learning_Rate", lr, epoch)

writer.flush()
writer.close()
print(f"Đã xuất thành công {len(epochs_data)} epochs vào {tb_dir}")
