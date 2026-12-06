# MT-ANH-VIET: Dịch máy Anh–Việt – Seq2seq Attention vs Transformer

Bài tập lớn môn Học sâu – Đề tài 8.

## Thành viên & Phân công

| Họ tên | MSSV | Phụ trách | Trạng thái |
|---|---|---|---|
| Văn Đức Hiếu | 24022331 | Dữ liệu, Shared BPE tokenizer, pipeline đánh giá (`src.evaluate`) | Đã hoàn thành |
| Ngô Trọng Hiệp | 24022325 | Mô hình Transformer, huấn luyện, Beam Search, TensorBoard, Demo Web/CLI | Đã hoàn thành baseline & Tuần 4 |
| Lương Quang Hoàng | 24022337 | Baseline Seq2seq BiLSTM + Bahdanau Attention, huấn luyện & đối chiếu | Tiếp nhận bàn giao |

---

## Bài toán & Dữ liệu

- **Đầu vào:** Câu tiếng Anh (`en`).
- **Đầu ra:** Bản dịch tiếng Việt (`vi`) kèm ma trận trọng số chú ý (*Attention Map*) giữa câu nguồn và câu đích.
- **Bộ dữ liệu:** IWSLT'15 En–Vi (`dev`: `tst2012`, `test`: `tst2013`).
- **Thước đo chính thức:** SacreBLEU (`tokenize=13a`, phân biệt hoa/thường, `smooth_method=exp`, `effective_order=False`).

---

## 1. Cài đặt môi trường & Khởi tạo dữ liệu

Chạy từ thư mục gốc của dự án trên Windows PowerShell / Terminal:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (hoặc source .venv/bin/activate trên Linux/macOS)
# Cài PyTorch theo CUDA của máy tại pytorch.org, sau đó:
pip install -r requirements.txt
pip install tensorboard gradio
```

Chuẩn bị dữ liệu và bộ tách từ BPE dùng chung (chỉ cần chạy một lần):

```bash
python scripts/download_data.py
# Nếu Stanford timeout: python scripts/download_data.py --source mirror
python scripts/prepare_data.py
python scripts/train_bpe.py
python -m pytest -q
```

**Thông số dữ liệu cố định (không tự ý chỉnh sửa):**
- Sau làm sạch: **132.137 cặp train**, **1.553 dev**, **1.268 test**.
- Shared BPE học **8.000 phép gộp** chỉ từ tập `train`; kích thước từ vựng: **8.360 tokens**.
- Mã ID đặc biệt cố định: `PAD = 0`, `UNK = 1`, `BOS = 2`, `EOS = 3`.
- Giữ nguyên quy ước văn bản như dữ liệu gốc (không tự lowercase, bỏ dấu hay unescape HTML entity; khi sinh câu chỉ dùng `tokenizer.decode(ids)`).
- Chi tiết quy chuẩn xem thêm tại [docs/data-and-evaluation.md](docs/data-and-evaluation.md), [reports/alignment_audit.md](reports/alignment_audit.md), [reports/data_statistics.json](reports/data_statistics.json) và [reports/bpe_statistics.json](reports/bpe_statistics.json).

---

## 2. Hướng dẫn bàn giao cho Hoàng (Seq2seq BiLSTM + Bahdanau Attention)

Hoàng vui lòng tuân thủ đúng **4 quy ước tích hợp** dưới đây để hai mô hình (`seq2seq` và `transformer`) dùng chung dữ liệu, log biểu đồ và bảng tổng hợp kết quả hoàn toàn tương thích với nhau.

### A. Hợp đồng dữ liệu & Batch (`src.dataset` & `src.tokenizer`)

**Tuyệt đối không** tự train lại BPE/tokenizer, không tự thêm `BOS`/`EOS` lần nữa, không lọc bỏ hay xáo trộn thứ tự mẫu trên `dev`/`test`. Dùng trực tiếp `TranslationDataset` và `collate_batch`:

```python
from torch.utils.data import DataLoader
from src.dataset import TranslationDataset, collate_batch
from src.tokenizer import PAD, BOS, EOS

train_dataset = TranslationDataset("data", "train")
dev_dataset = TranslationDataset("data", "dev")
test_dataset = TranslationDataset("data", "test")

tokenizer = train_dataset.tokenizer
vocab_size = len(tokenizer)  # 8360 (không hard-code)

# Chính sách độ dài thống nhất trên tập train:
# Transformer lọc câu train > 128 tokens (max_train_len=128) để tránh OOM do outlier dài tới 850 tokens,
# giữ lại 131.796 / 132.137 cặp (99,74% dữ liệu). Dev/Test tuyệt đối KHÔNG lọc.
# Nếu Hoàng áp dụng cùng ngưỡng max_train_len=128, nhớ ghi rõ vào file config JSON của seq2seq.
```

**Cấu trúc mỗi `batch` trả về từ `collate_batch` (tất cả đều `batch_first=True`):**

| Key trong `batch` | Kiểu & Kích thước | Ghi chú dành cho Seq2seq BiLSTM + Bahdanau Attention |
|---|---|---|
| `src` | `LongTensor [B, S]` | Câu nguồn tiếng Anh đã có `EOS` ở cuối, right-pad bằng `PAD=0` |
| `src_lengths` | `LongTensor [B]` | Độ dài thực của từng câu nguồn (gồm `EOS`, **chưa sort**) → dùng `pack_padded_sequence(..., enforce_sorted=False)` |
| `tgt_in` | `LongTensor [B, T]` | Bắt đầu bằng `BOS`, bỏ `EOS` (input cho Decoder khi Teacher Forcing) |
| `tgt_out` | `LongTensor [B, T]` | Bỏ `BOS`, kết thúc bằng `EOS` (nhãn mục tiêu tính Loss) |
| `src_padding_mask` | `BoolTensor [B, S]` | `True` tại vị trí `PAD` → dùng mask điểm attention (`-1e9` / `-inf`) trong Bahdanau Attention |
| `ids` | `LongTensor [B]` | ID dòng gốc để sắp xếp lại bản dịch đúng thứ tự file tham chiếu khi `shuffle=False` |

**Tính Loss chuẩn (không tính `PAD`):**
```python
criterion = torch.nn.CrossEntropyLoss(ignore_index=PAD)
loss = criterion(logits.reshape(-1, vocab_size), batch["tgt_out"].reshape(-1))
```

### B. Quy chuẩn đặt file mã nguồn & cấu hình cho Seq2seq

- Đặt kiến trúc mô hình trong `src/models/` (ví dụ: `src/models/seq2seq.py`), hỗ trợ trả về ma trận trọng số attention (`[tgt_len, src_len]`) để vẽ Attention Heatmap so sánh với Transformer.
- Đặt file cấu hình siêu tham số trong `configs/` (ví dụ: `configs/seq2seq.json`), không hard-code seed hay đường dẫn checkpoint trong config chung.
- Lưu bản dịch trên dev/test bằng `tokenizer.decode(token_ids)` (mỗi dòng 1 câu, đúng thứ tự gốc, không còn `<bos>`, `<eos>`, `<pad>`, `@@`) tại `results/seq2seq-<seed>.dev.txt` và `results/seq2seq-<seed>.test.txt`.

### C. Đồng bộ TensorBoard để vẽ chung biểu đồ so sánh (Seq2seq vs Transformer)

Phần Transformer đang log vào `results/tensorboard/transformer-42`. Để mở TensorBoard lên có thể **vẽ đè hai đường cong Seq2seq và Transformer trên cùng một đồ thị**, Hoàng vui lòng log đúng chuẩn sau:

- **Thư mục log của Seq2seq:** `results/tensorboard/seq2seq-<seed>` (ví dụ `results/tensorboard/seq2seq-42`)
- **Tần suất & Trục hoành (`global_step`):** Ghi log **1 lần vào cuối mỗi epoch**, dùng chính **`epoch`** (`1, 2, 3, ...`) làm `global_step`.
- **Tên 4 tag bắt buộc giống hệt nhau:**
  - `Loss/Train`: Trung bình loss theo **tổng số token không phải `PAD`** trong toàn epoch (`sum(loss * non_pad_tokens) / sum(non_pad_tokens)`).
  - `Loss/Dev`: Trung bình loss theo **tổng số token không phải `PAD`** trên toàn bộ tập dev (`tst2012`).
  - `Metric/Dev_BLEU`: SacreBLEU tính trên **toàn bộ 1.553 câu dev** (`BLEU(tokenize="13a", lowercase=False, smooth_method="exp", effective_order=False)`).
  - `Hyperparameters/Learning_Rate`: Tốc độ học hiện tại của optimizer cuối epoch.

Đoạn code mẫu ghi log:

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter(log_dir=f"results/tensorboard/seq2seq-{seed}")
# Cuối mỗi epoch:
writer.add_scalar("Loss/Train", train_loss, epoch)
writer.add_scalar("Loss/Dev", dev_loss, epoch)
writer.add_scalar("Metric/Dev_BLEU", dev_bleu, epoch)
writer.add_scalar("Hyperparameters/Learning_Rate", current_lr, epoch)
writer.flush()
```

Xem chung hai mô hình trên TensorBoard:
```bash
tensorboard --logdir results/tensorboard
```

### D. Quy trình chấm điểm khóa Test (`src.evaluate`) & Tổng hợp kết quả

`src.evaluate` chỉ nhận `--model` là `seq2seq` hoặc `transformer`, và bắt buộc khóa selection trên `dev` trước khi mở `test`. Sau khi train xong, chạy đúng 4 lệnh sau:

```bash
# 1. Chấm điểm tập DEV (tst2012)
python -m src.evaluate score \
  --split dev --model seq2seq --seed 42 \
  --checkpoint checkpoints/seq2seq-42.pt \
  --config configs/seq2seq.json \
  --decoding greedy \
  --hyp results/seq2seq-42.dev.txt --hyp-format text \
  --output results/runs/seq2seq-42.dev.json \
  --parameters <TONG_SO_THAM_SO> \
  --train-seconds <THOI_GIAN_TRAIN> \
  --decode-seconds <THOI_GIAN_DECODE_DEV> \
  --device "<TEN_GPU_HOAC_CPU>"

# 2. Khóa selection từ DEV
python -m src.evaluate freeze \
  --dev-results results/runs/seq2seq-42.dev.json \
  --output results/selections/seq2seq-42.json

# 3. Chấm điểm tập TEST (tst2013) với selection đã khóa
python -m src.evaluate score \
  --split test --model seq2seq --seed 42 \
  --checkpoint checkpoints/seq2seq-42.pt \
  --config configs/seq2seq.json \
  --decoding greedy \
  --hyp results/seq2seq-42.test.txt --hyp-format text \
  --selection results/selections/seq2seq-42.json \
  --output results/runs/seq2seq-42.test.json \
  --parameters <TONG_SO_THAM_SO> \
  --train-seconds <THOI_GIAN_TRAIN> \
  --decode-seconds <THOI_GIAN_DECODE_TEST> \
  --device "<TEN_GPU_HOAC_CPU>"

# 4. Cập nhật bảng tổng kết chung cho cả nhóm (gồm Transformer + Seq2seq)
python scripts/summarize_results.py \
  --results results/runs/seq2seq-42.test.json results/runs/transformer-42.test.json results/runs/transformer-42-beam4.test.json \
  --output-dir results
```

Sau khi Hoàng chạy xong, gửi file `results/seq2seq-42.test.txt` và ma trận attention của Seq2seq để hai thành viên đối chiếu từng câu (20 câu theo độ dài nguồn + Attention Maps) cho mục **Phân tích lỗi (Error Analysis)** trong báo cáo ACL Tuần 5–6.

---

## 3. Phần Transformer đã triển khai (Ngô Trọng Hiệp – 24022325)

### Kiến trúc & Mã nguồn (`src/models/`)
Mô hình Transformer thu gọn (`9.818.280` tham số: 3 tầng Encoder, 3 tầng Decoder, $d_{\text{model}}=256$, $h=4$, $d_{\text{ff}}=1024$, `dropout=0.1`, chia sẻ embedding nguồn/đích) được module hóa rõ ràng:
- `src/models/embeddings.py`: `PositionalEncoding` (Sin/Cos, tự mở rộng khi gặp câu dài).
- `src/models/attention.py`: `MultiHeadAttention` (Scaled Dot-Product, xử lý padding & causal mask, xuất trọng số Cross-Attention).
- `src/models/feedforward.py`: `PositionwiseFeedForward`.
- `src/models/encoder.py`: `EncoderLayer`, `TransformerEncoder`.
- `src/models/decoder.py`: `DecoderLayer`, `TransformerDecoder`.
- `src/models/transformer.py`: `Transformer` (kèm `generate_greedy` và `generate_beam_search` với chuẩn hóa độ dài GNMT $\alpha = 0.6$).

### Huấn luyện, Đánh giá & Demo
- **Huấn luyện (`src/train.py`):** Adam ($\beta_1=0.9, \beta_2=0.98$) + Noam Warm-up (`warmup_steps=4000`, `peak_lr=5e-4`), Label Smoothing `0.1`, Mixed Precision FP16 AMP, Batch hiệu dụng `64` (`batch_size=32`, `gradient_accumulation_steps=2`), hỗ trợ `--resume` và xuất log TensorBoard.
- **Kết quả thực nghiệm hiện tại (Seed 42 trên NVIDIA GeForce RTX 4050 Laptop GPU):**

| Mô hình | Tập | Giải mã | SacreBLEU | Số tham số | Tốc độ giải mã |
|---|---|---|---:|---:|---:|
| Transformer | `test` (`tst2013`) | Greedy (`beam=1`) | **27.34** | 9.818.280 | 13.8 câu/s |
| Transformer | `dev` (`tst2012`) | Beam Search (`k=4, α=0.6`) | **25.01** | 9.818.280 | 21.6 câu/s |
| Transformer | `test` (`tst2013`) | Beam Search (`k=4, α=0.6`) | **28.03** | 9.818.280 | 18.0 câu/s |

*(Xem chi tiết trong [results/summary.md](results/summary.md) và [results/runs.csv](results/runs.csv)).*

**Các lệnh chạy nhanh cho phần Transformer:**
```bash
# Huấn luyện (mặc định configs/transformer.json, hỗ trợ --resume nếu gián đoạn)
python src/train.py --seed 42

# Đánh giá lại checkpoint với Beam Search k=4
python scripts/evaluate_model.py --checkpoint checkpoints/transformer-42.pt --config configs/transformer_beam4.json --decoding beam4 --beam-size 4

# Dịch thử trên terminal (Greedy hoặc Beam)
python scripts/translate.py --text "I love studying deep learning and neural networks ." --decoding beam --beam-size 4

# Chạy Web Demo Gradio kèm Cross-Attention Heatmap (http://localhost:7860)
python scripts/app.py

# Mở TensorBoard (http://localhost:6006)
tensorboard --logdir results/tensorboard
```

---

## 4. Cấu trúc thư mục dự án

```text
MT-ANH-VIET/
├── configs/                 # Cấu hình dữ liệu (data_sources, exclusions) & siêu tham số (transformer*.json)
├── docs/                    # Tài liệu giao diện tích hợp & quy trình khóa test (data-and-evaluation.md)
├── reports/                 # Thống kê dữ liệu/BPE & biểu đồ hội nghị ACL (reports/figures/*.png)
├── results/                 # Kết quả đánh giá (runs/, selections/, summary.md, runs.csv, tensorboard/)
├── scripts/                 # Download, tiền xử lý, train BPE, evaluate_model, summarize, app.py, translate.py
├── src/
│   ├── models/              # Các module kiến trúc (Transformer đã hoàn thiện; chờ thêm seq2seq của Hoàng)
│   ├── data.py              # Tải, làm sạch, kiểm tra SHA-256
│   ├── tokenizer.py         # Shared BPE tokenizer (8.360 tokens)
│   ├── dataset.py           # TranslationDataset & collate_batch
│   ├── evaluate.py          # Giao thức chấm SacreBLEU & khóa tập test
│   └── train.py             # Pipeline huấn luyện Transformer
└── tests/                   # Unit tests kiểm thử dữ liệu, BPE, batch, evaluate & Transformer
```

## Công cụ AI đã dùng
Nhóm sử dụng công cụ AI hỗ trợ triển khai và kiểm thử pipeline dữ liệu, BPE, batch, `src.evaluate`, module hóa mã nguồn Transformer, tối ưu hóa bộ nhớ huấn luyện trên GPU 6GB, giao diện demo và tài liệu bàn giao. Toàn bộ mã nguồn và kết quả thực nghiệm đều được thành viên trực tiếp chạy, kiểm tra bằng unit test (`pytest`) và xác minh số liệu thực tế trước khi báo cáo.
