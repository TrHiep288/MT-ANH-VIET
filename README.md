# MT-ANH-VIET: Dịch máy Anh–Việt – Seq2seq Attention vs Transformer

Bài tập lớn môn Học sâu – Đề tài 8.

## Thành viên
| Họ tên | MSSV | Phụ trách | Tài liệu bàn giao |
|---|---|---|---|
| Văn Đức Hiếu | 24022331 | Dữ liệu, Shared BPE tokenizer, pipeline đánh giá (`src.evaluate`) | [docs/data-and-evaluation.md](docs/data-and-evaluation.md) |
| Lương Quang Hoàng | 24022337 | Baseline Seq2seq BiLSTM + Bahdanau Attention, huấn luyện & phân tích | [reports/seq2seq_b16_seed42/](reports/seq2seq_b16_seed42/) |
| Ngô Trọng Hiệp | 24022325 | Transformer thu gọn, đa seed, Beam Search, Ablation, Phân tích, Demo & Báo cáo ACL | [docs/transformer-handover.md](docs/transformer-handover.md) |

## Bài toán & Dữ liệu
- **Đầu vào:** Câu tiếng Anh (`en`).
- **Đầu ra:** Bản dịch tiếng Việt (`vi`) kèm bản đồ chú ý (*Attention Map*).
- **Dữ liệu:** IWSLT'15 En–Vi (`train`: **132.137** cặp sau lọc, `dev`: **1.553** `tst2012`, `test`: **1.268** `tst2013`).
- **Tokenizer dùng chung:** Shared BPE **8.000** phép gộp (**8.360** tokens, `PAD=0, UNK=1, BOS=2, EOS=3`).
- **Thước đo chính thức:** SacreBLEU (`tokenize=13a`, phân biệt hoa/thường) theo quy trình khóa test `dev → freeze → test`.

## Cài đặt & Chuẩn bị dữ liệu
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (hoặc source .venv/bin/activate trên Linux/macOS)
# Cài PyTorch phù hợp CUDA tại pytorch.org, sau đó:
pip install -r requirements.txt
pip install tensorboard gradio

python scripts/download_data.py    # Thêm --source mirror nếu Stanford timeout
python scripts/prepare_data.py
python scripts/train_bpe.py
python -m pytest -q
```

## Huấn luyện & Đánh giá nhanh
```bash
# 1. Seq2seq BiLSTM + Bahdanau (Hoàng)
python scripts/train_seq2seq.py --device cuda --seed 42

# 2. Transformer thu gọn — đa seed 42, 123, 999 (Hiệp)
python src/train.py --seed 42 --epochs 12
python scripts/evaluate_model.py --checkpoint checkpoints/transformer-42.pt --config configs/transformer_beam4.json --seed 42 --decoding beam4 --beam-size 4

# 3. Demo giao diện web (Gradio)
python scripts/app.py              # Transformer (chú ý đặt checkpoint vào checkpoints/)
python demo/app_seq2seq.py         # Seq2seq (chú ý đặt best.pt vào runs/seq2seq_b16_seed42/)
```

Chi tiết toàn bộ lệnh train đa seed, 2 thí nghiệm Ablation, xuất biểu đồ và tái lập xem tại [docs/transformer-handover.md](docs/transformer-handover.md) và [docs/data-and-evaluation.md](docs/data-and-evaluation.md).

## Kết quả đối chiếu toàn nhóm
| Mô hình / Biến thể | Giải mã | Seeds | Dev BLEU | Test BLEU | Tham số |
|---|---|---|---:|---:|---:|
| Seq2seq BiLSTM + Bahdanau (Hoàng) | Greedy | 42 | 19,36 | 21,28 | 10.805.672 |
| Transformer chuẩn ($h=4$) (Hiệp) | Greedy | 42, 123, 999 | 24,32 ± 0,10 | 26,93 ± 0,05 | 9.818.280 |
| **Transformer chuẩn ($h=4$) (Hiệp)** | **Beam4 ($k=4, \alpha=0,6$)** | **42, 123, 999** | **25,40 ± 0,19** | **27,96 ± 0,06** | **9.818.280** |
| Ablation: Giảm Head ($h=2$) | Greedy | 42 | 24,14 | 26,65 | 9.818.280 |
| Ablation: Bỏ Warm-up | Greedy | 42 | 1,57 | 1,96 | 9.818.280 |

Xem chi tiết tại [trạng thái kết quả](results/README.md), [bảng tổng kết](results/summary.md), [bảng chạy chi tiết](results/runs.csv), [phân tích lỗi 20 câu & độ dài](reports/error_analysis.md) và [bản nháp báo cáo ACL](reports/draft_report_acl.tex).

## Cấu trúc thư mục
- `src/`: dữ liệu, tokenizer, batch, `evaluate.py`, mô hình Transformer (`src/models/`) và Seq2seq (`src/models/seq2seq/`, `src/inference/`, `src/analysis/`).
- `scripts/`: chuẩn bị dữ liệu, train/đánh giá, dịch CLI (`translate.py`), Gradio demo (`app.py`), phân tích & vẽ biểu đồ.
- `demo/`: giao diện Gradio cho Seq2seq (`app_seq2seq.py`).
- `configs/`: cấu hình mô hình (`transformer*.json`, `seq2seq.json`) và metadata dữ liệu/checksum.
- `docs/`: tài liệu bàn giao riêng từng phần (`data-and-evaluation.md`, `transformer-handover.md`).
- `reports/`: bản ghi bàn giao (`seq2seq_b16_seed42/`, `transformer_seed42/`, `transformer_multiseed/`), phân tích lỗi, biểu đồ và báo cáo ACL.
- `results/`: kết quả tổng hợp (`README.md`, `summary.md`, `runs.csv`) và các tệp bản dịch `.txt`.
- `tests/`: kiểm thử đơn vị (`92` test cases với dữ liệu fixture nhỏ).
