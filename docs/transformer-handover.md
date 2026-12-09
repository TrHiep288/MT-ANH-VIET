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

## 3. Kết quả đối chiếu công bằng trên Tesla T4 (Seed 42, `batch_size=32`, `FP32`)

Toàn bộ bảng đối chiếu chính thống nhất sử dụng **Seed 42**, sau khi chuẩn hóa mặt nạ 3D trong `Transformer.decode`, chặn sinh `PAD`/`BOS` và chạy lại phần giải mã/đánh giá trên **cùng GPU `Tesla T4`, `batch_size=32`, `FP32`, bật CUDA warm-up** (khớp 100% với [README.md](../README.md) và [results/summary.md](../results/summary.md)):

| Cấu hình / Mô hình | Giải mã | Dev BLEU (`tst2012`) | Test BLEU (`tst2013`) | Tốc độ Test (câu/giây) | Tham số | Config |
|---|---|---:|---:|---:|---:|---|
| Seq2seq BiLSTM + Bahdanau | Greedy | 19,36 | 21,29 | 273,61 | 10.805.672 | `configs/seq2seq.json` |
| Seq2seq BiLSTM + Bahdanau | Beam4 (`k=4, α=0,6`) | 20,92 | 23,00 | 179,75 | 10.805.672 | `configs/seq2seq_beam4.json` |
| Transformer thu gọn (`h=4`) | Greedy | 24,41 | 27,30 | 76,56 | 9.818.280 | `configs/transformer.json` |
| **Transformer thu gọn (`h=4`)** | **Beam4 (`k=4, α=0,6`)** | **25,41** | **27,96** | 19,41 | **9.818.280** | `configs/transformer_beam4.json` |
| Ablation Transformer (`h=2`) | Greedy | 24,28 | 26,98 | 75,37 | 9.818.280 | `configs/transformer_h2.json` |
| Ablation Transformer (Bỏ Warm-up) | Greedy | 1,55 | 1,95 | 65,13 | 9.818.280 | `configs/transformer_no_warmup.json` |

*Ablation Beam Size trên tập `dev` (Seed 42, Tesla T4, so với mốc `Greedy`):*
- **Seq2seq:** Greedy `19,36` → Beam2 `20,47` → Beam4 `20,92` → Beam6 `21,07`.
- **Transformer:** Greedy `24,41` → Beam2 `25,03` → Beam4 **`25,41`** → Beam6 `25,24`.

Bảng test dùng Beam4 cố định cho cả hai mô hình để đối chiếu ở cùng `k=4` và `α=0,6`. Trên dev, Beam6 cao nhất với Seq2seq (21,07), còn Beam4 cao nhất với Transformer (25,41) trong các cấu hình đã thử. Beam6 của Seq2seq chỉ được chấm trên dev.

*(BLEU là corpus SacreBLEU `tokenize=13a`, phân biệt hoa/thường. Phần cứng huấn luyện: Seq2seq train trên Tesla T4 (`20.095s`, epoch 14); Transformer train trên RTX 4050 Laptop 6GB (`12.712s`, epoch 12) trước khi đưa cả hai checkpoint về cùng Tesla T4 để chấm điểm & đo tốc độ suy luận công bằng.)*

## 4. Đối chiếu thiết lập thực tế giữa 2 nhánh mô hình (Tài liệu thống nhất vấn đáp)

| Khía cạnh | Seq2seq BiLSTM + Bahdanau | Transformer thu gọn (`h=4`) | Lý do / Hệ quả cần nắm |
|---|---|---|---|
| **Embedding sharing** | `share_embeddings=false` | `share_embeddings=true` | Transformer dùng chung embedding EN/VI tiết kiệm `8.360 × 256 = 2.140.160` tham số (`9,82M` tổng thể so với `10,81M` của Seq2seq, nhưng phần lõi Transformer thực tế nhiều hơn ~`1,15M` tham số). |
| **Hàm loss & Label Smoothing** | Cross-Entropy (`label_smoothing=0,0`) | Cross-Entropy (`label_smoothing=0,1`) | Label Smoothing giúp Transformer giảm tự tin thái quá và cải thiện khái quát hóa; cần ghi nhận khác biệt này trong *Limitations*. |
| **Lọc câu dài khi train** | Giữ đủ `132.137` câu (`max_train_length=null`) | Lọc `len ≤ 128`, còn `131.796` câu (`99,74%`) | Tránh tràn VRAM 6GB khi train trên RTX 4050; tập `dev` (`1.553`) và `test` (`1.268`) giữ nguyên 100% ở cả hai mô hình. |
| **Gom batch & hiệu dụng** | `BucketBatchSampler`, `batch_size=16` | `shuffle=True`, `batch_size=32 × 2 = 64` | Độ dài bucket giảm padding cho RNN tuần tự; Transformer tận dụng tích lũy gradient để đạt batch hiệu dụng 64 khớp cấu hình Noam. |
| **Giới hạn sinh `beam4`** | `max_new_tokens=149` | `max_len=150` | Lệch 1 token ở `configs/seq2seq_beam4.json` được giữ nguyên để bảo toàn mã băm `config_sha256` đã khóa (`efa9e077d7e1`). |
| **Tốc độ suy luận trên T4** | Greedy `273,61` / Beam4 `179,75` câu/s | Greedy `76,56` / Beam4 `19,41` câu/s | Transformer chỉ song song khi **huấn luyện**; lúc **suy luận tự hồi quy** cài đặt hiện chưa dùng **KV-Cache**, nên mỗi bước phải tính lại Self-Attention cho toàn bộ chuỗi đã sinh `1..t`, khiến chậm hơn LSTM vốn chỉ truyền trạng thái `(h_t, c_t)`. |

## 5. Danh mục tệp bàn giao (Seed 42)

### 5.1. Các tệp có sẵn trên Git (để đối chiếu & viết báo cáo)
- **Bản ghi JSON điểm & selection khóa test (Seed 42):**
  - `reports/transformer_seed42/` (`scores/` và `selections/`): 14 tệp JSON cho Seed 42 (Greedy, Beam 2/4/6, Ablation `h2`, Ablation `no_warmup`).
  - `reports/seq2seq_b16_seed42/`: đầy đủ bản ghi khóa test Seed 42 cho Greedy và Beam 2/4/6.
- **Bảng tổng hợp & bản dịch xuất ra:**
  - `results/summary.md`, `results/runs.csv`.
  - Các tệp bản dịch `.dev.txt` / `.test.txt` trong `results/` cho `transformer-42` (Greedy, Beam 2/4/6), `transformer_h2-42` và `transformer_no_warmup-42`.
- **Phân tích lỗi & biểu đồ:**
  - `reports/error_analysis.md`, `reports/error_analysis_stats.json` (đối chiếu 4 hệ thống Seq2seq Greedy/Beam4 và Transformer Greedy/Beam4 trên 3/5 nhóm độ dài và 20 câu test cố định).
  - `reports/figures/`: `loss_curves.png`, `bleu_curve.png`, `decoding_comparison.png`, `beam_sweep.png`, `length_bleu.png`, `ablation_comparison.png`, `seq2seq_vs_transformer_bleu.png`, `attention_heatmap_sample.png` và 3 heatmap đối chiếu 1–1 với Seq2seq trên cùng câu test: `transformer_attention_{0571,0141,0319}.png`.

### 5.2. Các tệp nặng nằm trong `.gitignore` (bàn giao qua link ngoài)
- `checkpoints/transformer-42.pt` (~`122,3 MB` — checkpoint chính cho đánh giá & Web Demo Seed 42).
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

## Chạy lại bảng đối chiếu, biểu đồ và demo (Seed 42)

Chuẩn bị hai checkpoint chính và hai checkpoint ablation để chạy lại bảng đầy đủ. Nếu tự huấn luyện ablation vào thư mục riêng, truyền đường dẫn bằng `--transformer-h2-checkpoint` và `--transformer-no-warmup-checkpoint`. Lệnh đánh giá toàn bộ sẽ tạo lại kết quả và biểu đồ trong `results/` và `reports/`.

```bash
python scripts/run_stage3_eval.py --device cuda --batch-size 32

# Tái tạo biểu đồ từ các kết quả đã lưu
python scripts/error_analysis.py
python scripts/plot_week4_figures.py
python scripts/plot_week5_figures.py --verify-predictions

# Chạy demo web với hai checkpoint chính
python demo/app.py
```
