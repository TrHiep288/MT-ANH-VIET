# MT-ANH-VIET: Dịch máy Anh–Việt – Seq2seq Attention vs Transformer

Bài tập lớn môn Học sâu – Đề tài 8.

## Thành viên
| Họ tên | MSSV | Phụ trách | Tài liệu bàn giao |
|---|---|---|---|
| Văn Đức Hiếu | 24022331 | Dữ liệu, Shared BPE tokenizer, pipeline đánh giá (`src.evaluate`) | [docs/data-and-evaluation.md](docs/data-and-evaluation.md) |
| Lương Quang Hoàng | 24022337 | Seq2seq BiLSTM + Bahdanau Attention, Beam Search, Demo UI và mở rộng EnViT5 + LoRA | [reports/seq2seq_b16_seed42/](reports/seq2seq_b16_seed42/), [reports/envit5_seed42/](reports/envit5_seed42/) |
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
python src/train_transformer.py --seed 42 --epochs 12 --checkpoint-dir runs/transformer_epoch12/checkpoints --results-dir runs/transformer_epoch12
```

**Chạy tiếp từ checkpoint epoch 12 để kiểm tra dừng sớm.** Lệnh đầu tạo checkpoint epoch 12 trong thư mục riêng. Để dùng checkpoint epoch 12 đã lưu, đặt nó tại `checkpoints/transformer-epoch12-42.pt`. Sau đó chạy:

```powershell
$run = "runs/transformer_seed42_resume_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
New-Item -ItemType Directory -Path "$run/checkpoints"
Copy-Item -LiteralPath checkpoints/transformer-epoch12-42.pt -Destination "$run/checkpoints/transformer-42.pt"
python src/train_transformer.py --resume --seed 42 --epochs 50 --device cuda --checkpoint-dir "$run/checkpoints" --results-dir "$run"
```

Script theo dõi BLEU dev và dừng khi điểm này không cải thiện trong 4 epoch liên tiếp, hoặc khi đạt giới hạn 50 epoch. Lượt chạy tiếp seed 42 đã dừng sớm ở epoch 25 và chọn checkpoint epoch 21 với **25,10 BLEU dev**.

**Tiếp tục sau khi bị ngắt.** Với lượt train mới, thư mục checkpoint có hai file cho mỗi seed.

| File | Mục đích |
|---|---|
| `transformer-42.pt` | Trọng số có BLEU dev cao nhất, dùng cho demo và đánh giá. |
| `transformer-42.last.pt` | Trạng thái cuối epoch gần nhất đã hoàn thành, dùng cho `--resume`. |

Nếu bị ngắt, dùng lại thư mục của lượt đang chạy và lặp lại **chỉ lệnh Python có `--resume`** ở trên. Trong cửa sổ PowerShell mới, đặt `$run` bằng đường dẫn thư mục cũ. Nếu lần ngắt xảy ra giữa epoch 17 thì script bắt đầu lại epoch 17 từ trạng thái cuối epoch 16. `--epochs` là tổng số epoch tối đa, tính cả các epoch đã chạy.

File `.last.pt` lưu trọng số hiện tại, Adam, bước learning rate, AMP, trạng thái ngẫu nhiên, lịch sử, bộ đếm dừng sớm và bản tốt nhất. Script kiểm tra seed, cấu hình, dữ liệu, tokenizer và thiết bị khi chạy tiếp. Nếu thiếu checkpoint, script báo lỗi. Để bắt đầu một lượt khác, chọn thư mục checkpoint mới.

Các checkpoint cũ của epoch 12 và 21 được lưu trước khi có `.last.pt`. Khi chỉ có bản cũ, script cảnh báo và chạy tiếp từ epoch ghi trong file. Do thiếu trạng thái ngẫu nhiên và AMP, kết quả có thể khác lượt train liên tục.

Để chạy lại bảng đối chiếu chính và beam sweep trên dev, chuẩn bị [hai checkpoint chính](#bàn-giao-dữ-liệu--checkpoint-seed-42) rồi chạy:

```bash
python scripts/run_stage3_eval.py --device cuda --batch-size 32 --skip-ablation
```

Để chấm riêng hai ablation Transformer hoặc tạo lại checkpoint, xem [lệnh tái lập ablation](docs/transformer-handover.md#tái-lập-ablation-transformer-seed-42).

### 3. Theo dõi TensorBoard & Quy ước đánh giá
```bash
tensorboard --logdir results/tensorboard
```

Log bàn giao nằm trong thư mục `tensorboard` trên [Drive của nhóm](https://drive.google.com/drive/folders/19DIwwFCMO-q4Pyk5AUT3rVk5HqKXuMk9). Giải nén `tensorboard_logs.zip` để xem giai đoạn ban đầu, và `tensorboard_ablation_and_warmup_logs.zip` để xem các lượt ablation (`h=2`, `no_warmup`, `warmup4000`, `warmup1` sau sửa) cùng các seed phụ. File `events.out.tfevents.1796878462.PC-Trhiep.25100.0` ghi loss, BLEU dev và learning rate của Transformer từ epoch 13 đến 25. Có thể đặt các lượt vào các thư mục con cùng một thư mục log rồi truyền thư mục đó cho `tensorboard --logdir`.

- Mọi kết quả chính thức phải đi qua [quy trình `dev → freeze → test`](docs/data-and-evaluation.md#chấm-điểm-và-khóa-test): `python -m src.evaluate score` (`dev`) → `python -m src.evaluate freeze` → `python -m src.evaluate score` (`test` kèm `--selection`).
- `scripts/summarize_results.py` tạo `results/runs.csv` và `results/summary.md` chỉ từ file kết quả thật; **không dùng kết quả fixture unit test làm kết quả báo cáo**.
- Hai mô hình phải dùng cùng dữ liệu, Shared BPE và giao thức chấm; khi so thời gian/tốc độ giải mã cần đo trên **cùng thiết bị và cùng batch size**; báo cáo đúng số seed thực tế (đối chiếu chính và demo của nhóm sử dụng **Seed 42**).

## Kết quả đối chiếu trên RTX 4050 Laptop (Seed 42, batch 32, FP32)

Hai checkpoint (Seq2seq epoch 14 và Transformer epoch 21) được đánh giá trên cùng RTX 4050 Laptop, batch 32, FP32, có lượt khởi động CUDA trước khi đo tốc độ. Seq2seq được huấn luyện trên Tesla T4, Transformer trên RTX 4050 Laptop.

| Mô hình | Giải mã | Dev BLEU | Test BLEU | Tốc độ test (câu/giây) | Tham số |
|---|---|---:|---:|---:|---:|
| Seq2seq BiLSTM + Bahdanau | Greedy | 19,36 | 21,26 | 191,13 | 10.805.672 |
| Seq2seq BiLSTM + Bahdanau | Beam4 | 20,92 | 23,05 | 72,90 | 10.805.672 |
| Transformer (epoch 21) | Greedy | 25,10 | 27,89 | 28,72 | 9.818.280 |
| Transformer (epoch 21) | Beam4 | 25,85 | 28,49 | 30,44 | 9.818.280 |

BLEU dev theo thứ tự Greedy / Beam2 / Beam4 / Beam6.

- Seq2seq 19,36 / 20,48 / 20,92 / 21,09.
- Transformer 25,10 / 25,58 / 25,85 / 25,90.

Beam6 đạt BLEU dev cao nhất cho cả Seq2seq (21,09) và Transformer (25,90) trong các cấu hình đã thử. Bảng test dùng cố định Greedy và Beam4 để đối chiếu hai mô hình với cùng chiến lược giải mã. Beam2 và Beam6 chỉ chấm trên dev.

Transformer seed 42 được chạy tiếp từ epoch 12. BLEU dev theo log huấn luyện đạt đỉnh 25,10 ở epoch 21. Bốn epoch tiếp theo lần lượt đạt 24,93 / 24,62 / 24,99 / 25,01, nên lượt chạy dừng sớm ở epoch 25. Điểm trong bảng đến từ lượt chấm riêng trên checkpoint đã lưu.

Bảng ablation lịch sử trên Tesla T4 dùng mốc Transformer chuẩn epoch 12 (27,30 BLEU test Greedy). Biến thể h=2 đạt 26,98; lượt chạy `warmup_steps=1` cũ đạt 1,95 trên Tesla T4 (và 2,13 trên RTX 4050) do hệ số Noam trước khi sửa làm LR giảm theo $\sqrt{1/\text{step}}$ (thấp hơn 63,25× tại bước 4.000). Sau khi sửa `WarmupLRScheduler` giữ nguyên `peak_lr = 5e-4` khi `warmup_steps <= 1`, đối chứng cùng ngân sách 12 epoch trên RTX 4050 Laptop đạt **27,07 BLEU** (`24,30` dev) với lịch 4.000 bước và **26,32 BLEU** (`23,70` dev) khi bỏ warm-up (chênh lệch **+0,75 BLEU**).

Xem [bảng tổng kết](results/summary.md), [phân tích lỗi](reports/error_analysis.md), [so sánh tokenizer (BPE / SPM / Word)](reports/tokenizer_comparison.md), [lịch sử train](reports/transformer_seed42/history.json), [đối chứng warm-up](reports/transformer_seed42/warmup_control.json) và [bản ghi dừng sớm](reports/transformer_seed42/training_outcome.json).

### Mô hình tham chiếu pretrained: EnViT5-base + LoRA (Seed 42, FP32)

Nhánh mở rộng fine-tune `VietAI/envit5-base` (`50.100` tokens SentencePiece, `max_train_len=128`, `max_new_tokens=150`) bằng LoRA (`r=16`, `lora_alpha=32`, `target_modules=["q", "v"]`, `1.769.472 / 276.872.448` tham số huấn luyện — `0,64%`) trong `3` epoch (`110,75` phút trên Kaggle `Tesla T4`, `FP32`, batch hiệu dụng `32`) trên đúng cùng bộ dữ liệu IWSLT'15 sạch và reference SHA-256 của nhóm, đồng thời đo lại tốc độ inference ở chuẩn `FP32`, `batch_size=32` (kèm CUDA warm-up) trên `RTX 4050 Laptop`:

| Mô hình | Giải mã (khóa Dev) | Dev BLEU | Test BLEU | Tốc độ test RTX 4050 / T4 (câu/giây) | Tham số (tổng / train) |
|---|---|---:|---:|---:|---:|
| EnViT5-base + LoRA (`epoch 3`) | Beam6 | 28,14 | 31,86 | **1,48** (`RTX 4050`, `bs=32`) / 6,77 (`Tesla T4`) | 276.872.448 / 1.769.472 |

- **BLEU dev (Greedy / Beam2 / Beam4 / Beam6):** `26,81 / 27,46 / 27,95 / 28,14` (`freeze` khóa `beam6`).
  - **Tốc độ dev (`RTX 4050 Laptop`, `FP32`, `batch_size=32`):** `3,15 / 3,37 / 2,31 / 1,57` câu/giây.
  - **Tốc độ dev (`Tesla T4 Kaggle`, `FP32`, `batch_size=32`):** `18,94 / 15,03 / 11,49 / 8,16` câu/giây.
- **BLEU test theo độ dài câu nguồn (`test.en`):** `<15` từ (`485` câu) **`31,85`**, `15–30` từ (`530` câu) **`32,03`**, `>30` từ (`253` câu) **`31,70`** (khớp ranh giới nhóm với `scripts/error_analysis.py`).
- **Đối chiếu phần cứng công bằng:** Trên cùng `RTX 4050 Laptop` (`FP32`, `batch_size=32`), EnViT5 (`276,87M` tham số) đạt `31,86 BLEU` (`+3,37` so với Transformer `28,49` và `+8,81` so với Seq2Seq `23,05`), nhưng tốc độ suy luận Beam6 chỉ đạt **`1,48` câu/giây** — chậm hơn nhiều so với Transformer (`30,44` câu/giây) và Seq2Seq (`72,90` câu/giây) do mô hình pretrained lớn hơn ~26–28× và áp lực bộ nhớ trên GPU 6GB VRAM.
- **Tái lập nhánh mở rộng:** Thực hiện độc lập qua [notebook thực nghiệm](reports/envit5_seed42/envi-t5.ipynb) với môi trường tách riêng khỏi `requirements.txt` (`transformers>=4.55,<5`, `peft>=0.14,<0.18`, `accelerate`, `sentencepiece`, `datasets`).

Xem [thư mục kết quả EnViT5](reports/envit5_seed42/), [kết quả đo RTX 4050](reports/envit5_seed42/rtx4050/), [notebook thực nghiệm](reports/envit5_seed42/envi-t5.ipynb), [cấu hình LoRA](reports/envit5_seed42/envit5_lora.json), [lịch sử train](reports/envit5_seed42/history.json), [bản ghi khóa dev (RTX 4050)](reports/envit5_seed42/rtx4050/selection.json) và [kết quả test (RTX 4050)](reports/envit5_seed42/rtx4050/envit5_lora-42.beam6.test.score.json).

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
`data/`, `runs/`, `checkpoints/`, các tệp `.pt` và `.safetensors` không đưa trực tiếp vào kho Git theo quy định kích thước tệp. Để chạy Web Demo và tái lập đánh giá Seed 42 sau khi `git clone`:

1. Chuẩn bị dữ liệu và BPE: chạy 3 lệnh `download_data.py` → `prepare_data.py` → `train_bpe.py` ở mục cài đặt phía trên.
2. Đặt các checkpoint chính dùng cho demo và đánh giá (tải từ [Drive của nhóm](https://drive.google.com/drive/folders/19DIwwFCMO-q4Pyk5AUT3rVk5HqKXuMk9), sau đó đối chiếu SHA-256):
   - `runs/seq2seq_b16_seed42/best.pt` — Seq2seq epoch 14. SHA-256 `c29ea0d61fc9b8683bf19e785fffa5e47d5c3ed75e44f8a4e8cf87a86269166d`.
   - `checkpoints/transformer-42.pt` — Transformer epoch 21 (nằm tại `checkpoints/transformer-42.pt` trên Drive). SHA-256 `1ed75c5bed408bf63a35eeedf05a739b5f587d63d4e76896dcd7249d4a7f2629`.
   - `checkpoints/transformer-epoch12-42.pt` — Transformer epoch 12 (nằm tại `checkpoints/transformer-epoch12-42.pt` trên Drive, dùng khi cần chạy `--resume`). SHA-256 `e1d851e0193dd11f72202b0b1620e2a853383c9e6a791be1568d924d9a49d776`.
   - LoRA Adapter `EnViT5-base` (`envit5_best_adapter_for_drive.zip`, không đưa `.safetensors` lên Git) — `adapter_model.safetensors` SHA-256 `509d0dd1f8d3c67cb565c92e79bff55088490715d1e8d912e0b12d5a3f0cbb02`.

   Các checkpoint ablation (`transformer_h2-42.pt`, `transformer_no_warmup-42.pt`, `warmup_control_seed42/`) và seed phụ (`transformer-123.pt`, `transformer-999.pt`) cũng nằm trong thư mục `checkpoints/` trên [Drive của nhóm](https://drive.google.com/drive/folders/19DIwwFCMO-q4Pyk5AUT3rVk5HqKXuMk9). Xem [lệnh tái lập ablation](docs/transformer-handover.md#tái-lập-ablation-transformer-seed-42) để dùng đúng checkpoint và cấu hình.

3. Chạy kiểm tra và khởi động giao diện demo:

```bash
python -m pytest -q
python demo/app.py
```

Các bản ghi đánh giá và predictions nhẹ trong `reports/seq2seq_b16_seed42/`, `reports/transformer_seed42/`, `reports/envit5_seed42/` và `results/` được lưu trên Git để đối chiếu SHA-256 mà không đưa trọng số lớn vào repository.

## Cấu trúc thư mục
- `src/`: dữ liệu, tokenizer, batch, `samplers.py`, `evaluate.py`, mô hình Transformer (`src/models/transformer/`) và Seq2seq (`src/models/seq2seq/`, `src/inference/`, `src/analysis/`).
- `scripts/`: tải/chuẩn bị dữ liệu, học BPE, train/predict/đánh giá (`run_stage3_eval.py`), phân tích, vẽ biểu đồ và tổng hợp `summarize_results.py`.
- `demo/`: giao diện demo web Gradio hợp nhất (`demo/app.py`) so sánh song song Seq2seq và Transformer (Seed 42).
- `configs/`: nguồn dữ liệu/checksum, cấu hình Seq2seq (`seq2seq*.json`) và Transformer (`transformer*.json`).
- `docs/`: tài liệu bàn giao kỹ thuật (`data-and-evaluation.md`, `transformer-handover.md`).
- `reports/`: thống kê dữ liệu/BPE, bản ghi khóa test Seed 42 (`seq2seq_b16_seed42/`, `transformer_seed42/`, `envit5_seed42/`), phân tích lỗi và biểu đồ.
- `results/`: bảng tổng hợp (`summary.md`, `runs.csv`), các tệp dự đoán Seed 42 và log TensorBoard.
- `tests/`: kiểm thử bằng fixture nhỏ. CI chạy trên CPU và dùng dữ liệu mẫu.
