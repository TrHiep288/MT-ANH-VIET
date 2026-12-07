# MT-ANH-VIET: Dịch máy Anh–Việt – Seq2seq Attention vs Transformer

Bài tập lớn môn Học sâu – Đề tài 8.

## Thành viên
| Họ tên | MSSV | Phụ trách | Tài liệu bàn giao |
|---|---|---|---|
| Văn Đức Hiếu | 24022331 | Dữ liệu, Shared BPE tokenizer, pipeline đánh giá (`src.evaluate`) | [docs/data-and-evaluation.md](docs/data-and-evaluation.md) |
| Lương Quang Hoàng | 24022337 | Seq2seq BiLSTM + Bahdanau Attention, Beam Search, huấn luyện & phân tích | [reports/seq2seq_b16_seed42/](reports/seq2seq_b16_seed42/) |
| Ngô Trọng Hiệp | 24022325 | Transformer thu gọn, Beam Search, Ablation & phân tích đối chiếu | [docs/transformer-handover.md](docs/transformer-handover.md) |

## Bài toán & Dữ liệu
- **Đầu vào:** Câu tiếng Anh (`en`).
- **Đầu ra:** Bản dịch tiếng Việt (`vi`) kèm bản đồ chú ý (*Attention Map*).
- **Dữ liệu:** IWSLT'15 En–Vi (`train`: **132.137** cặp sau lọc từ 133.317 gốc, `dev`: **1.553** `tst2012`, `test`: **1.268** `tst2013`), xác minh SHA-256 của cả 6 file gốc; reference dev/test giữ nguyên byte và thứ tự.
- **Tokenizer dùng chung:** Shared BPE học **8.000** phép gộp chỉ trên `train` (**8.360** tokens, `PAD=0, UNK=1, BOS=2, EOS=3`).
- **Thước đo chính thức:** Corpus SacreBLEU (`tokenize=13a`, phân biệt hoa/thường) theo quy trình khóa test `dev → freeze → test`.

Xem [hướng dẫn tái lập dữ liệu & đánh giá](docs/data-and-evaluation.md), [kiểm tra căn chỉnh](reports/alignment_audit.md), [thống kê dữ liệu](reports/data_statistics.json) và [thống kê BPE](reports/bpe_statistics.json).

## Cài đặt & Chuẩn bị dữ liệu
Chạy từ thư mục gốc của repository (Python 3.11+):

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (hoặc source .venv/bin/activate trên Linux/macOS)
# Cài PyTorch phù hợp CPU/CUDA tại pytorch.org, sau đó:
pip install -r requirements.txt

python scripts/download_data.py    # Thêm --source mirror nếu Stanford timeout
python scripts/prepare_data.py
python scripts/train_bpe.py
python -m pytest -q
```

## Huấn luyện & Đánh giá (Seed 42)
### 1. Seq2seq BiLSTM + Bahdanau Attention
- Train toàn bộ 132.137 cặp trên GPU (batch 16, length bucketing, AMP, dừng sớm theo dev BLEU):

```bash
python scripts/train_seq2seq.py --device cuda --seed 42
```

- Sinh bản dịch từ checkpoint với Greedy (`configs/seq2seq.json`) hoặc Beam Search `k=4, α=0,6` (`configs/seq2seq_beam4.json`, tối đa 149 token sinh):

```bash
python scripts/predict_seq2seq.py --checkpoint runs/seq2seq_b16_seed42/best.pt --config configs/seq2seq_beam4.json --split dev --output runs/seq2seq_b16_seed42/dev_beam4_predictions.txt --metrics-output runs/seq2seq_b16_seed42/dev_beam4_metrics.json
```

### 2. Transformer thu gọn
- Train trên GPU (`max_train_len=128`, tích lũy gradient batch hiệu dụng 64, Noam warm-up 4.000 bước, label smoothing 0,1) và đánh giá Beam Search `k=4`:

```bash
python src/train.py --seed 42 --epochs 12
python scripts/evaluate_model.py --checkpoint checkpoints/transformer-42.pt --config configs/transformer_beam4.json --seed 42 --decoding beam4 --beam-size 4
```

Chi tiết các cấu hình ablation Transformer (`h=2`, bỏ warm-up) xem tại [docs/transformer-handover.md](docs/transformer-handover.md).

### 3. Theo dõi TensorBoard & Quy ước đánh giá
```bash
tensorboard --logdir results/tensorboard
```

- Mọi kết quả chính thức phải đi qua [quy trình `dev → freeze → test`](docs/data-and-evaluation.md#chấm-điểm-và-khóa-test): `python -m src.evaluate score` (`dev`) → `python -m src.evaluate freeze` → `python -m src.evaluate score` (`test` kèm `--selection`).
- `scripts/summarize_results.py` tạo `results/runs.csv` và `results/summary.md` chỉ từ file kết quả thật; **không dùng kết quả fixture unit test làm kết quả báo cáo**.
- Hai mô hình phải dùng cùng dữ liệu, Shared BPE và giao thức chấm; khi so thời gian/tốc độ giải mã cần đo trên **cùng thiết bị và cùng batch size**; báo cáo đúng số seed thực tế (đối chiếu chính và demo của nhóm sử dụng **Seed 42**).

## Kết quả đối chiếu (Seed 42)
| Mô hình / Biến thể | Giải mã | Seed | Dev BLEU | Test BLEU | Tham số |
|---|---|---:|---:|---:|---:|
| Seq2seq BiLSTM + Bahdanau | Greedy | 42 | 19,36 | 21,28 | 10.805.672 |
| Seq2seq BiLSTM + Bahdanau | Beam4 (`k=4, α=0,6`) | 42 | 20,92 | 23,00 | 10.805.672 |
| Transformer thu gọn (`h=4`) | Greedy | 42 | 24,24 | 26,97 | 9.818.280 |
| **Transformer thu gọn (`h=4`)** | **Beam4 (`k=4, α=0,6`)** | **42** | **25,43** | **27,94** | **9.818.280** |
| Ablation Transformer (`h=2`) | Greedy | 42 | 24,14 | 26,65 | 9.818.280 |
| Ablation Transformer (Bỏ Warm-up) | Greedy | 42 | 1,57 | 1,96 | 9.818.280 |

*Ghi chú phạm vi hiện tại:*
- Kết quả Seq2seq Beam4 (`20,92 / 23,00`) là bản chạy local trong `runs/seq2seq_b16_seed42/`, chưa đưa vào `results/summary.md` và cần chạy lại cùng GPU với Transformer để ghi đủ tốc độ giải mã (`decode_seconds`) công bằng (cùng với Seq2seq Greedy hiện đang ghi `CPU`).
- Phần Transformer có thêm bản chạy tham khảo ở seed `123` và `999` (`reports/transformer_multiseed/`), nhưng đối chiếu chính và demo thống nhất dùng **Seed 42**.

Xem chi tiết tại [bảng tổng kết](results/summary.md), [bảng chạy chi tiết](results/runs.csv), [báo cáo Seq2seq](reports/seq2seq_b16_seed42/analysis.md), [phân tích lỗi 20 câu & độ dài](reports/error_analysis.md) và [bản nháp báo cáo ACL](reports/draft_report_acl.tex).

## Minh họa Demo & Phân tích
- **Demo:** Trước khi đưa lên `main`, nhóm sẽ hợp nhất thành **một giao diện Demo chung** cho cả Seq2seq và Transformer (Seed 42). Hiện tại có thể chạy kiểm thử các script phân tích đang có:

```bash
python scripts/analyze_seq2seq.py --device cpu
python scripts/error_analysis.py
python scripts/plot_week4_figures.py
python scripts/plot_week5_figures.py
```

*(Các giao diện demo riêng tạm thời nằm ở `demo/app_seq2seq.py` và `scripts/app.py`, yêu cầu đặt checkpoint Seed 42 tương ứng trước khi chạy).*

## Bàn giao dữ liệu & checkpoint
`data/`, `runs/`, `checkpoints/`, `results/tensorboard/` và các file `.pt` nằm trong `.gitignore`. Để tái lập suy luận và chạy demo trên Seed 42, cần chuẩn bị dữ liệu theo mục trên và nhận 2 checkpoint ngoài Git:
- `runs/seq2seq_b16_seed42/best.pt` (Seq2seq LSTM, epoch 14)
- `checkpoints/transformer-42.pt` (Transformer thu gọn, epoch 12)

Các bản ghi đánh giá và predictions nhỏ trong `reports/seq2seq_b16_seed42/`, `reports/transformer_seed42/` và `results/` được lưu trên Git để đối chiếu hash mà không đưa trọng số lớn vào repository.

## Cấu trúc thư mục
- `src/`: dữ liệu, tokenizer, batch, `samplers.py`, `evaluate.py`, mô hình Transformer (`src/models/`) và Seq2seq (`src/models/seq2seq/`, `src/inference/`, `src/analysis/`).
- `scripts/`: tải/chuẩn bị dữ liệu, học BPE, train/predict/đánh giá, phân tích, vẽ biểu đồ và tổng hợp `summarize_results.py`.
- `demo/`: giao diện demo web Gradio (sẽ hợp nhất thành demo chung cho cả 2 mô hình trước khi đưa lên `main`).
- `configs/`: nguồn dữ liệu/checksum, cấu hình Seq2seq (`seq2seq.json`, `seq2seq_beam4.json`) và Transformer (`transformer*.json`).
- `docs/`: tài liệu bàn giao kỹ thuật (`data-and-evaluation.md`, `transformer-handover.md`).
- `reports/`: thống kê dữ liệu/BPE, bản ghi khóa test (`seq2seq_b16_seed42/`, `transformer_seed42/`, `transformer_multiseed/`), phân tích lỗi, biểu đồ và báo cáo ACL.
- `results/`: bảng tổng hợp (`summary.md`, `runs.csv`), các tệp dự đoán và log TensorBoard.
- `tests/`: kiểm thử đơn vị bằng fixture nhỏ (`104` test cases; CI chạy CPU không cần tải corpus).
