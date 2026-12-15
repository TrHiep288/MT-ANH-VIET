# Bàn giao mô hình Transformer & phân tích đối chiếu — Ngô Trọng Hiệp (24022325)

Tài liệu này bàn giao chi tiết phần kiến trúc Transformer (Seed 42), thí nghiệm triệt tiêu (Ablation Study), phân tích đối chiếu công bằng với baseline Seq2seq BiLSTM + Bahdanau Attention (Lương Quang Hoàng) và hướng dẫn tái lập/chạy demo.

## 1. Phạm vi và giao diện dùng chung

Transformer tuân thủ hoàn toàn giao diện dữ liệu và chấm điểm từ [bàn giao dữ liệu và đánh giá](data-and-evaluation.md):
- Sử dụng chung bộ dữ liệu đã làm sạch (`data/processed/`), Shared BPE tokenizer (`8.360` tokens, `PAD=0`, `UNK=1`, `BOS=2`, `EOS=3`) và các tham chiếu `data/references/{dev,test}.vi`.
- Mọi kết quả đều đi qua quy trình khóa `src.evaluate`: chấm `dev` → `freeze` → chấm `test`, lưu đầy đủ SHA-256 của `data/manifest.json`, `data/bpe/metadata.json`, `config`, `checkpoint` và tập tham chiếu.
- Tập `train` lọc câu dài `max_train_len=128`, giữ lại **`131.796 / 132.137`** cặp câu (`99,74%`); tập `dev` (`1.553` câu) và `test` (`1.268` câu) giữ nguyên toàn bộ.

## 2. Kiến trúc & Mã nguồn đã triển khai

- **Module mô hình (`src/models/transformer/`):** `embeddings.py` (Sinusoidal Positional Encoding + shared embedding), `attention.py` (Multi-Head Self/Cross Attention), `feedforward.py`, `encoder.py`, `decoder.py`, `transformer.py`.
  - Cấu hình chuẩn (`configs/transformer.json`): `3` tầng Encoder, `3` tầng Decoder, $d_{\text{model}}=256$, $h=4$, $d_{\text{ff}}=1024$, `dropout=0.1`, chia sẻ trọng số Embedding giữa Encoder và Decoder (`generator` tách riêng) → **`9.818.280` tham số**.
- **Huấn luyện (`src/train_transformer.py`):** Adam + Noam warm-up (`4000` steps), Label Smoothing `0.1`, FP16 AMP, `batch_size=32`, `gradient_accumulation_steps=2` (batch hiệu dụng `64`), hỗ trợ `--resume`, `--run-name` (tự tách tên run theo config), `--decoding beam4` và log TensorBoard vào `results/tensorboard/`.
- **Đánh giá & Suy luận:** `scripts/evaluate_model.py` (hỗ trợ Greedy và Beam Search `k ∈ {2, 4, 6}, alpha=0.6`, tùy chọn `--no-amp`, `--dev-only`, `--no-warmup` từ checkpoint có sẵn theo quy trình `dev -> freeze -> test`), `scripts/run_stage3_eval.py` (đánh giá đồng nhất hai mô hình trên cùng GPU), `demo/app.py` (Gradio Web UI thống nhất so sánh song song Seq2seq và Transformer qua `TransformerPredictor`).
- **Phân tích & Biểu đồ:** `scripts/error_analysis.py`, `scripts/plot_week4_figures.py`, `scripts/plot_week5_figures.py`, `scripts/summarize_results.py`.

## 3. Kết quả đối chiếu trên RTX 4050 Laptop (Seed 42, batch 32, FP32)

Hai checkpoint (Seq2seq epoch 14 và Transformer epoch 21) được đánh giá trên cùng RTX 4050 Laptop, batch 32, FP32, có lượt khởi động CUDA trước khi đo tốc độ. Seq2seq được huấn luyện trên Tesla T4, Transformer trên RTX 4050 Laptop.

| Mô hình | Giải mã | Dev BLEU | Test BLEU | Tốc độ test (câu/giây) | Tham số | Config |
|---|---|---:|---:|---:|---:|---|
| Seq2seq BiLSTM + Bahdanau | Greedy | 19,36 | 21,26 | 191,13 | 10.805.672 | `configs/seq2seq.json` |
| Seq2seq BiLSTM + Bahdanau | Beam4 | 20,92 | 23,05 | 72,90 | 10.805.672 | `configs/seq2seq_beam4.json` |
| Transformer (epoch 21) | Greedy | 25,10 | 27,89 | 28,72 | 9.818.280 | `configs/transformer.json` |
| Transformer (epoch 21) | Beam4 | 25,85 | 28,49 | 30,44 | 9.818.280 | `configs/transformer_beam4.json` |

BLEU dev theo thứ tự Greedy / Beam2 / Beam4 / Beam6.

- Seq2seq 19,36 / 20,48 / 20,92 / 21,09.
- Transformer 25,10 / 25,58 / 25,85 / 25,90.

Beam6 đạt BLEU dev cao nhất cho Seq2seq (21,09) và Beam6 cao nhất cho Transformer (25,90) trong các cấu hình đã thử. Bảng test dùng cố định Greedy và Beam4 để đối chiếu hai mô hình với cùng chiến lược giải mã. Beam2 và Beam6 chỉ chấm trên dev.

Transformer seed 42 được chạy tiếp từ epoch 12. BLEU dev theo log huấn luyện đạt đỉnh 25,10 ở epoch 21. Bốn epoch tiếp theo lần lượt đạt 24,93 / 24,62 / 24,99 / 25,01, nên lượt chạy dừng sớm ở epoch 25. Điểm trong bảng đến từ lượt chấm riêng trên checkpoint đã lưu.

Bảng ablation lịch sử trên Tesla T4 dùng mốc Transformer chuẩn epoch 12 (27,30 BLEU test Greedy). Biến thể h=2 đạt 26,98; lượt chạy `warmup_steps=1` cũ đạt 1,95 trên Tesla T4 (và 2,13 trên RTX 4050) do hệ số Noam trước khi sửa làm LR giảm $\sqrt{1/\text{step}}$ (thấp hơn 63,25× tại bước 4.000). Sau khi sửa `WarmupLRScheduler` giữ nguyên `peak_lr = 5e-4` khi `warmup_steps <= 1`, đối chứng cùng ngân sách 12 epoch trên RTX 4050 Laptop đạt **27,07 BLEU** (`24,30` dev) với lịch 4.000 bước và **26,32 BLEU** (`23,70` dev) khi bỏ warm-up (chênh lệch **+0,75 BLEU**).

Các bản ghi gốc của ablation được lưu trong [epoch12_ablation](../reports/transformer_seed42/scores/epoch12_ablation/). BLEU là corpus SacreBLEU, tokenizer 13a, phân biệt hoa/thường.

## 4. Đối chiếu thiết lập thực tế giữa 2 nhánh mô hình (Tài liệu thống nhất vấn đáp)

| Khía cạnh | Seq2seq BiLSTM + Bahdanau | Transformer thu gọn (`h=4`) | Lý do / Hệ quả cần nắm |
|---|---|---|---|
| **Embedding sharing** | `share_embeddings=false` | `share_embeddings=true` | Transformer dùng chung embedding EN/VI tiết kiệm `8.360 × 256 = 2.140.160` tham số (`9,82M` tổng thể so với `10,81M` của Seq2seq, nhưng phần lõi Transformer thực tế nhiều hơn ~`1,15M` tham số). |
| **Hàm loss & Label Smoothing** | Cross-Entropy (`label_smoothing=0,0`) | Cross-Entropy (`label_smoothing=0,1`) | Label Smoothing giúp Transformer giảm tự tin thái quá và cải thiện khái quát hóa; cần ghi nhận khác biệt này trong *Limitations*. |
| **Lọc câu dài khi train** | Giữ đủ `132.137` câu (`max_train_length=null`) | Lọc `len ≤ 128`, còn `131.796` câu (`99,74%`) | Tránh tràn VRAM 6GB khi train trên RTX 4050; tập `dev` (`1.553`) và `test` (`1.268`) giữ nguyên 100% ở cả hai mô hình. |
| **Gom batch & hiệu dụng** | `BucketBatchSampler`, `batch_size=16` | `shuffle=True`, `batch_size=32 × 2 = 64` | Độ dài bucket giảm padding cho RNN tuần tự; Transformer tận dụng tích lũy gradient để đạt batch hiệu dụng 64 khớp cấu hình Noam. |
| **Giới hạn sinh `beam4`** | `max_new_tokens=149` | `max_len=150` | Lệch 1 token ở `configs/seq2seq_beam4.json` được giữ nguyên để bảo toàn mã băm `config_sha256` đã khóa (`efa9e077d7e1`). |
| **Tốc độ suy luận trên RTX 4050 (Greedy / Beam4)** | `191,13` / `72,90` câu/s | `28,72` / `30,44` câu/s | Transformer chỉ song song khi **huấn luyện**; lúc **suy luận tự hồi quy** cài đặt hiện chưa dùng **KV-Cache**, nên mỗi bước phải tính lại Self-Attention cho toàn bộ chuỗi đã sinh `1..t`, khiến chậm hơn LSTM vốn chỉ truyền trạng thái `(h_t, c_t)`. |

## 5. Danh mục tệp bàn giao (Seed 42)

### 5.1. Các tệp có sẵn trên Git (để đối chiếu & viết báo cáo)
- **Bản ghi JSON điểm & selection khóa test (Seed 42):**
  - `reports/transformer_seed42/`: điểm dev cho Greedy và Beam2/4/6, bản ghi khóa test cho Greedy và Beam4, lịch sử 25 epoch, bản ghi dừng sớm và các kết quả ablation gốc.
  - `reports/seq2seq_b16_seed42/`: bản dịch và điểm dev cho Greedy và Beam2/4/6. Greedy và Beam4 có bản ghi khóa test, điểm test và bản dịch test.
- **Bảng tổng hợp & bản dịch xuất ra:**
  - `results/summary.md`, `results/runs.csv`.
  - Các tệp bản dịch `.dev.txt` / `.test.txt` trong `results/` cho `transformer-42` (Greedy, Beam 2/4/6), `transformer_h2-42` và `transformer_no_warmup-42`.
- **Phân tích lỗi & biểu đồ:**
  - `reports/error_analysis.md`, `reports/error_analysis_stats.json` (đối chiếu 4 hệ thống Seq2seq Greedy/Beam4 và Transformer Greedy/Beam4 trên 3/5 nhóm độ dài và 20 câu test cố định).
  - `reports/figures/`: `loss_curves.png`, `bleu_curve.png`, `decoding_comparison.png`, `beam_sweep.png`, `length_bleu.png`, `ablation_comparison.png`, `seq2seq_vs_transformer_bleu.png`, `attention_heatmap_sample.png` và 3 heatmap đối chiếu 1–1 với Seq2seq trên cùng câu test: `transformer_attention_{0571,0141,0319}.png`.

### 5.2. Các tệp nặng nằm trong `.gitignore` (bàn giao qua link ngoài)
- `checkpoints/transformer-42.pt` (epoch 21, SHA-256 `1ed75c5bed408bf63a35eeedf05a739b5f587d63d4e76896dcd7249d4a7f2629`).
- `checkpoints/transformer_h2-42.pt`, `checkpoints/transformer_no_warmup-42.pt` (~`122,3 MB`/tệp — dùng nếu cần chạy lại ablation).
- `runs/seq2seq_b16_seed42/best.pt` (~`41,2 MB` — checkpoint Seq2seq Seed 42 cho đánh giá & Web Demo).

## Tái lập ablation Transformer (Seed 42)

Chuẩn bị IWSLT’15 và Shared BPE theo [README](../README.md#cài-đặt--chuẩn-bị-dữ-liệu). Đặt hai checkpoint ablation theo đường dẫn ở mục 5.2 rồi chạy hai lệnh sau từ gốc repo trên GPU. Mỗi lệnh chạy Greedy FP32 với batch 32, khởi động CUDA trước khi đo giờ và chấm theo thứ tự dev → freeze → test. Để chạy lại, chọn một thư mục kết quả mới vì các bản ghi chấm điểm chỉ được tạo một lần.

Script kiểm tra cấu hình kiến trúc và `warmup_steps` trong checkpoint trước khi nạp dữ liệu. Dùng đúng cặp checkpoint và config bên dưới. Checkpoint cần có trường `config` ghi lại cấu hình huấn luyện.

```bash
python scripts/evaluate_model.py --config configs/transformer_h2.json --checkpoint checkpoints/transformer_h2-42.pt --seed 42 --device cuda --batch-size 32 --no-amp --results-dir runs/ablation_eval
python scripts/evaluate_model.py --config configs/transformer_no_warmup.json --checkpoint checkpoints/transformer_no_warmup-42.pt --seed 42 --device cuda --batch-size 32 --no-amp --results-dir runs/ablation_eval
```

Đối chiếu hai tệp `*.test.json` trong `runs/ablation_eval/runs/` với [điểm đã lưu](../reports/transformer_seed42/scores/). Số liệu tham chiếu trên Tesla T4 là **26,98 BLEU** cho `h=2` và **1,95 BLEU** cho `warmup_steps=1`.

Nếu cần tự tạo checkpoint, các lệnh sau dùng ngân sách epoch của bảng hiện có. Checkpoint mới và log nằm trong `runs/ablation_train/`. Khi chấm, truyền đường dẫn mới qua `--checkpoint` và chọn thư mục kết quả mới.

```bash
python src/train_transformer.py --config configs/transformer_h2.json --seed 42 --epochs 12 --device cuda --checkpoint-dir runs/ablation_train/checkpoints --results-dir runs/ablation_train/results
python src/train_transformer.py --config configs/transformer_no_warmup.json --seed 42 --epochs 10 --device cuda --checkpoint-dir runs/ablation_train/checkpoints --results-dir runs/ablation_train/results
```

Checkpoint chuẩn và `h=2` trong bảng lưu ở epoch 12, còn `warmup_steps=1` lưu ở epoch 10. Để đo riêng ảnh hưởng của warm-up trong một lần chạy mới, dùng cùng ngân sách huấn luyện, phần cứng và quy tắc chọn checkpoint theo dev cho cả cấu hình chuẩn và biến thể.

### Đối chứng warm-up với cùng ngân sách 12 epoch

Hai cấu hình dưới đây chỉ khác `warmup_steps`. Cả hai dùng seed 42, 12 epoch, cùng dữ liệu/BPE và chọn checkpoint theo BLEU dev Greedy. Bản ghi thí nghiệm lưu mã băm checkpoint, phiên bản mã và kết quả của từng lượt (`warmup4000`: `27,07` BLEU test, `warmup1` với scheduler đã sửa giữ `peak_lr=5e-4`: `26,32` BLEU test). [Kết quả đối chứng](../reports/transformer_seed42/warmup_control.json)

```bash
python src/train_transformer.py --config configs/transformer_warmup_control_4000.json --run-name warmup4000 --seed 42 --device cuda --checkpoint-dir runs/warmup_repro/checkpoints --results-dir runs/warmup_repro/train_4000
python src/train_transformer.py --config configs/transformer_warmup_control_1.json --run-name warmup1 --seed 42 --device cuda --checkpoint-dir runs/warmup_repro/checkpoints --results-dir runs/warmup_repro/train_1
```

Để chỉ chấm lại, tải hai file `.pt` trong thư mục `warmup_control_seed42` trên Drive và đặt vào `runs/warmup_repro/checkpoints/`. Dùng thư mục kết quả mới cho mỗi lần chấm.

```bash
python scripts/evaluate_model.py --config configs/transformer_warmup_control_4000.json --checkpoint runs/warmup_repro/checkpoints/warmup4000-42.pt --seed 42 --device cuda --batch-size 32 --no-amp --results-dir runs/warmup_repro/eval
python scripts/evaluate_model.py --config configs/transformer_warmup_control_1.json --checkpoint runs/warmup_repro/checkpoints/warmup1-42.pt --seed 42 --device cuda --batch-size 32 --no-amp --results-dir runs/warmup_repro/eval
```

## Chạy lại bảng đối chiếu, biểu đồ và demo (Seed 42)

Chuẩn bị hai checkpoint chính để tạo lại bảng và biểu đồ trong `results/` và `reports/`. Bảng ablation thời epoch 12 sử dụng bản ghi lịch sử.

```bash
python scripts/run_stage3_eval.py --device cuda --batch-size 32 --skip-ablation

# Tái tạo biểu đồ từ các kết quả đã lưu
python scripts/error_analysis.py
python scripts/plot_week4_figures.py
python scripts/plot_week5_figures.py --verify-predictions

# Chạy demo web với hai checkpoint chính
python demo/app.py
```
