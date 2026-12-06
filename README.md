# MT-ANH-VIET: Dịch máy Anh–Việt – Seq2seq Attention vs Transformer

Bài tập lớn môn Học sâu – Đề tài 8.

## Thành viên
| Họ tên | MSSV | Phụ trách |
|---|---|---|
| Văn Đức Hiếu | 24022331 | Dữ liệu, tokenizer, đánh giá |
| Lương Quang Hoàng | 24022337 | Seq2seq LSTM + attention |
| Ngô Trọng Hiệp | 24022325 | Transformer |

## Bài toán
Đầu vào: câu tiếng Anh. Đầu ra: câu dịch tiếng Việt + attention map.
Dữ liệu: IWSLT'15 En–Vi (dev: tst2012, test: tst2013). Đánh giá: SacreBLEU.

## Cài đặt
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# cài torch theo hướng dẫn tại pytorch.org (chọn đúng CUDA), sau đó:
pip install -r requirements.txt
```

## Dữ liệu
Phần dữ liệu/tokenizer/đánh giá do Văn Đức Hiếu phụ trách đã được triển khai.
Chạy từ thư mục gốc:

```bash
python scripts/download_data.py
# Nếu Stanford timeout: python scripts/download_data.py --source mirror
python scripts/prepare_data.py
python scripts/train_bpe.py
python -m pytest -q
```

Dữ liệu không nằm trong repo. Download xác minh SHA-256 của cả 6 file.
Sau xử lý: **132.137 cặp train**, **1.553 dev**, **1.268 test**.
BPE chung học **8.000 phép gộp chỉ từ train**; vocabulary gồm 8.360 token.
Reference dev/test giữ nguyên byte và thứ tự.

Xem [hướng dẫn tái lập và bàn giao cho Hoàng/Hiệp](docs/data-and-evaluation.md),
[kiểm tra căn chỉnh](reports/alignment_audit.md),
[thống kê dữ liệu](reports/data_statistics.json) và [thống kê BPE](reports/bpe_statistics.json).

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
dev/test. Script hỗ trợ Greedy và Beam Search k=4 với GNMT alpha=0,6; Beam
Search dùng lại checkpoint đã train và giới hạn 149 token sinh. Cấu hình Beam
Search được lưu riêng trong `configs/seq2seq_beam4.json`; hướng dẫn chấm dev,
freeze rồi chấm test nằm trong [tài liệu đánh giá](docs/data-and-evaluation.md).
Bản gốc của predictions và kết quả chấm Greedy nằm trong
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
attention theo token BPE. Có thể chọn Greedy hoặc Beam Search k=4, alpha=0,6.
App chỉ nạp checkpoint một lần khi khởi động.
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
