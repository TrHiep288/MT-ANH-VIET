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

## Huấn luyện Seq2seq
LSTM encoder hai chiều, LSTM decoder và Bahdanau attention đã được triển khai
trong `src/models/seq2seq/`. `scripts/train_seq2seq.py` dùng
`TranslationDataset`, batch theo độ dài, teacher forcing, AMP, TensorBoard,
checkpoint tốt nhất theo dev BLEU và dừng sớm. Lượt train chính thức dùng
toàn bộ 132.137 cặp, batch 16, seed 42 trên Tesla T4. Checkpoint được chọn
ở epoch 14; training dừng sau epoch 18.

Nếu tái huấn luyện trên GPU, chạy từ một bản project có quyền ghi và dữ liệu
đã chuẩn bị. Script tự tạo thư mục kết quả mới trong `runs/`:

```bash
python scripts/train_seq2seq.py --device cuda --seed 42
```

Config mặc định hiện dùng batch 16. Config của lượt train gốc được lưu cùng
checkpoint trong `runs/seq2seq_b16_seed42/config.json`; bản sao để đối chiếu
nằm trong `reports/seq2seq_b16_seed42/config.json`.
Log TensorBoard nằm trong `results/tensorboard/`. Model Transformer là phần
riêng do thành viên còn lại phụ trách.

Để xem đường train loss, dev loss, dev BLEU và learning rate:

```bash
tensorboard --logdir results/tensorboard
```

## Đánh giá
`python -m src.evaluate score` chấm file dự đoán bằng SacreBLEU 13a, phân biệt hoa/thường.
`python -m src.evaluate freeze` chọn checkpoint/cấu hình chỉ từ kết quả **dev**.
Chấm **test** bắt buộc có selection đã khóa và các hash trùng khớp.
Xem lệnh đầy đủ trong [tài liệu](docs/data-and-evaluation.md#chấm-điểm-và-khóa-test).

`scripts/predict_seq2seq.py` sinh bản dịch từ checkpoint, giữ đúng thứ tự
dev/test. Bản gốc của predictions và kết quả chấm nằm trong
`runs/seq2seq_b16_seed42/`; bản sao các file nhỏ để bàn giao nằm trong
`reports/seq2seq_b16_seed42/`. Thư mục báo cáo có `dev_score.json`,
`selection.json`, `test_score.json`, predictions, config, lịch sử train và
bảng tổng hợp. Các file này giữ nguyên nội dung để có thể đối chiếu hash.

## Kết quả
| Mô hình | Seed | Dev BLEU | Test BLEU | Số tham số |
|---|---:|---:|---:|---:|
| Seq2seq LSTM + Bahdanau | 42 | 19,36 | 21,28 | 10.805.672 |

Đây là corpus SacreBLEU với greedy decoding. Một seed nên chưa có độ lệch
chuẩn. Test được giải mã trên CPU, chưa ghi thời gian; không so tốc độ này với
dev giải mã trên T4. Xem [bảng kết quả](reports/seq2seq_b16_seed42/summary.md)
và [phân tích 20 câu cùng attention maps](reports/seq2seq_b16_seed42/analysis.md).

## Minh họa và phân tích
Sau khi đặt `best.pt` trong `runs/seq2seq_b16_seed42/` và dữ liệu ở `data/`:

```bash
python demo/app_seq2seq.py
```

Mở `http://127.0.0.1:7860` để nhập câu tiếng Anh, xem bản dịch và heatmap
attention theo token BPE. App chỉ nạp checkpoint một lần khi khởi động.
Nếu muốn tái tạo 20 ví dụ test, BLEU theo độ dài và ba heatmap:

```bash
python scripts/analyze_seq2seq.py --device cpu
```

Lệnh phân tích cần `test_predictions.txt` và `best.pt` đã tải về. Bảng
20 câu dùng chọn mẫu cố định, không dùng để chọn lại model theo test.

Xem thêm [trạng thái kết quả của nhóm](results/README.md).

### Bàn giao dữ liệu và checkpoint
`data/`, `runs/`, `results/tensorboard/` và các file `.pt` được bỏ qua bởi
Git. Người nhận nhánh cần chuẩn bị dữ liệu theo mục **Dữ liệu** và nhận
`best.pt` riêng để chạy demo; không cần `last.pt` nếu chỉ suy luận.
Các bản ghi và predictions nhỏ trong `reports/seq2seq_b16_seed42/` được đưa
lên Git để kiểm tra kết quả mà không cần đưa checkpoint lớn vào repository.

## Cấu trúc thư mục
- `scripts/`: download, tiền xử lý, học BPE, train/predict Seq2seq, phân tích và tổng hợp bảng.
- `src/`: dữ liệu, tokenizer, batch, scorer; `src/models/seq2seq/`, `src/inference/` và `src/analysis/` là phần LSTM.
- `demo/`: giao diện Gradio dịch một câu và hiển thị attention.
- `configs/`: nguồn dữ liệu/checksum và danh sách loại có lý do.
- `reports/`: thống kê, kiểm tra căn chỉnh và báo cáo Seq2seq.
- `docs/`: giao diện tích hợp và quy trình không dùng test để tuning.
- `tests/`: kiểm thử bằng fixture nhỏ; CI không cần tải corpus.
