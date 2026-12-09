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

- Sinh bản dịch từ checkpoint với Greedy (`configs/seq2seq.json`) hoặc Beam Search `k ∈ {2, 4, 6}`, `α=0,6` (`configs/seq2seq_beam{2,4,6}.json`):

```bash
python scripts/predict_seq2seq.py --checkpoint runs/seq2seq_b16_seed42/best.pt --config configs/seq2seq_beam4.json --split dev --batch-size 32 --output runs/seq2seq_b16_seed42/dev_beam4_predictions.txt --metrics-output runs/seq2seq_b16_seed42/dev_beam4_metrics.json
```

### 2. Transformer thu gọn
- Train trên GPU (`max_train_len=128`, tích lũy gradient batch hiệu dụng 64, Noam warm-up 4.000 bước, label smoothing 0,1) và đánh giá công bằng trên GPU FP32 (`--no-amp --batch-size 32`):

```bash
python src/train_transformer.py --seed 42 --epochs 12
python scripts/evaluate_model.py --checkpoint checkpoints/transformer-42.pt --config configs/transformer_beam4.json --seed 42 --batch-size 32 --no-amp
```

Để chạy lại toàn bộ bảng đối chiếu, beam sweep trên dev và hai ablation trên cùng GPU, chuẩn bị [đủ 4 checkpoint](#bàn-giao-dữ-liệu--checkpoint-seed-42) rồi chạy:

```bash
python scripts/run_stage3_eval.py --device cuda --batch-size 32
```

Để chấm riêng hai ablation Transformer hoặc tạo lại checkpoint, xem [lệnh tái lập ablation](docs/transformer-handover.md#tái-lập-ablation-transformer-seed-42).

### 3. Theo dõi TensorBoard & Quy ước đánh giá
```bash
tensorboard --logdir results/tensorboard
```

- Mọi kết quả chính thức phải đi qua [quy trình `dev → freeze → test`](docs/data-and-evaluation.md#chấm-điểm-và-khóa-test): `python -m src.evaluate score` (`dev`) → `python -m src.evaluate freeze` → `python -m src.evaluate score` (`test` kèm `--selection`).
- `scripts/summarize_results.py` tạo `results/runs.csv` và `results/summary.md` chỉ từ file kết quả thật; **không dùng kết quả fixture unit test làm kết quả báo cáo**.
- Hai mô hình phải dùng cùng dữ liệu, Shared BPE và giao thức chấm; khi so thời gian/tốc độ giải mã cần đo trên **cùng thiết bị và cùng batch size**; báo cáo đúng số seed thực tế (đối chiếu chính và demo của nhóm sử dụng **Seed 42**).

## Kết quả đối chiếu công bằng trên Tesla T4 (Seed 42, `batch_size=32`, `FP32`)
| Mô hình / Biến thể | Giải mã | Dev BLEU | Test BLEU | Tốc độ Test (câu/giây) | Tham số |
|---|---|---:|---:|---:|---:|
| Seq2seq BiLSTM + Bahdanau | Greedy | 19,36 | 21,29 | 273,61 | 10.805.672 |
| Seq2seq BiLSTM + Bahdanau | Beam4 (`k=4, α=0,6`) | 20,92 | 23,00 | 179,75 | 10.805.672 |
| Transformer thu gọn (`h=4`) | Greedy | 24,41 | 27,30 | 76,56 | 9.818.280 |
| **Transformer thu gọn (`h=4`)** | **Beam4 (`k=4, α=0,6`)** | **25,41** | **27,96** | 19,41 | **9.818.280** |
| Ablation Transformer (`h=2`) | Greedy | 24,28 | 26,98 | 75,37 | 9.818.280 |
| Ablation Transformer (Bỏ Warm-up) | Greedy | 1,55 | 1,95 | 65,13 | 9.818.280 |

*Ablation Beam Size (`k ∈ {2, 4, 6}` trên tập `dev`, so với mốc `Greedy`):*
- **Seq2seq:** Greedy `19,36` → Beam2 `20,47` → Beam4 `20,92` → Beam6 `21,07`.
- **Transformer:** Greedy `24,41` → Beam2 `25,03` → Beam4 **`25,41`** → Beam6 `25,24`.

Bảng test dùng Beam4 cố định cho cả hai mô hình để đối chiếu ở cùng `k=4` và `α=0,6`. Trên dev, Beam6 cho BLEU cao nhất với Seq2seq (21,07), còn Beam4 cho BLEU cao nhất với Transformer (25,41) trong các cấu hình đã thử. Beam6 của Seq2seq chỉ được chấm trên dev.

*Ghi chú phạm vi & thiết lập:*
- Toàn bộ bảng kết quả Seed 42 ở trên đều đã đánh giá đồng nhất trên **cùng GPU `Tesla T4`, `batch_size=32`, `FP32`, bật CUDA warm-up**.
- Về phần cứng huấn luyện: Seq2seq train trên Tesla T4 (`20.095s`, epoch 14), Transformer train trên RTX 4050 Laptop 6GB (`12.712s`, epoch 12, lọc `len ≤ 128` giữ `99,74%` tập `train`); khi đối chiếu suy luận, hai checkpoint đều được đưa lên cùng Tesla T4. Chi tiết đối chiếu thiết lập kỹ thuật xem tại [docs/transformer-handover.md](docs/transformer-handover.md).

Xem chi tiết tại [bảng tổng kết](results/summary.md), [bảng chạy chi tiết](results/runs.csv), [báo cáo Seq2seq](reports/seq2seq_b16_seed42/analysis.md) và [phân tích lỗi 20 câu & độ dài](reports/error_analysis.md).

## Minh họa Demo chung & Phân tích
- **Chạy Demo web so sánh song song Seq2seq và Transformer (Seed 42):**

```bash
python demo/app.py
```

*(Mở trình duyệt tại `http://127.0.0.1:7860`, chọn `Greedy` hoặc `Beam Search` với `k ∈ {2, 4, 6}` để xem đồng thời bản dịch, thời gian giải mã và hai bản đồ attention cùng ẩn `<eos>`).*

- **Tái tạo phân tích lỗi và toàn bộ biểu đồ:**

```bash
python scripts/error_analysis.py
python scripts/plot_week4_figures.py
python scripts/plot_week5_figures.py --verify-predictions
```

## Bàn giao dữ liệu & checkpoint (Seed 42)
`data/`, `runs/`, `checkpoints/`, và các tệp `.pt` không đưa trực tiếp vào kho Git theo quy định kích thước tệp. Để chạy Web Demo và tái lập đánh giá Seed 42 sau khi `git clone`:

1. Chuẩn bị dữ liệu và BPE: chạy 3 lệnh `download_data.py` → `prepare_data.py` → `train_bpe.py` ở mục cài đặt phía trên.
2. Tải checkpoint Seed 42 từ [thư mục Google Drive](https://drive.google.com/drive/folders/19DIwwFCMO-q4Pyk5AUT3rVk5HqKXuMk9?usp=drive_link) và đặt theo các đường dẫn dưới đây. Demo và bảng đối chiếu hai mô hình dùng hai tệp đầu. Bảng đầy đủ gồm cả hai ablation cần thêm hai tệp cuối.
   - `runs/seq2seq_b16_seed42/best.pt` — Seq2seq BiLSTM + Bahdanau (`41,2 MB`, epoch 14)
   - `checkpoints/transformer-42.pt` — Transformer thu gọn (`122,3 MB`, epoch 12)
   - `checkpoints/transformer_h2-42.pt` — ablation `h=2`.
   - `checkpoints/transformer_no_warmup-42.pt` — ablation `warmup_steps=1`.

   Nếu thiếu checkpoint ablation, dùng [lệnh huấn luyện lại](docs/transformer-handover.md#tái-lập-ablation-transformer-seed-42).
3. Chạy kiểm tra và khởi động giao diện demo:

```bash
python -m pytest -q
python demo/app.py
```

Các bản ghi đánh giá và predictions nhẹ trong `reports/seq2seq_b16_seed42/`, `reports/transformer_seed42/` và `results/` được lưu trên Git để đối chiếu SHA-256 mà không đưa trọng số lớn vào repository.

## Cấu trúc thư mục
- `src/`: dữ liệu, tokenizer, batch, `samplers.py`, `evaluate.py`, mô hình Transformer (`src/models/transformer/`) và Seq2seq (`src/models/seq2seq/`, `src/inference/`, `src/analysis/`).
- `scripts/`: tải/chuẩn bị dữ liệu, học BPE, train/predict/đánh giá (`run_stage3_eval.py`), phân tích, vẽ biểu đồ và tổng hợp `summarize_results.py`.
- `demo/`: giao diện demo web Gradio hợp nhất (`demo/app.py`) so sánh song song Seq2seq và Transformer (Seed 42).
- `configs/`: nguồn dữ liệu/checksum, cấu hình Seq2seq (`seq2seq*.json`) và Transformer (`transformer*.json`).
- `docs/`: tài liệu bàn giao kỹ thuật (`data-and-evaluation.md`, `transformer-handover.md`).
- `reports/`: thống kê dữ liệu/BPE, bản ghi khóa test Seed 42 (`seq2seq_b16_seed42/`, `transformer_seed42/`), phân tích lỗi và biểu đồ.
- `results/`: bảng tổng hợp (`summary.md`, `runs.csv`), các tệp dự đoán Seed 42 và log TensorBoard.
- `tests/`: kiểm thử bằng fixture nhỏ. CI chạy trên CPU và dùng dữ liệu mẫu.
