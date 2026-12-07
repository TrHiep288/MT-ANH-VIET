# Bàn giao mô hình Transformer & phân tích đối chiếu — Ngô Trọng Hiệp (24022325)

Tài liệu này bàn giao chi tiết phần kiến trúc Transformer, các lượt huấn luyện đa seed, thí nghiệm triệt tiêu (Ablation Study), phân tích đối chiếu với baseline Seq2seq BiLSTM + Bahdanau Attention (Lương Quang Hoàng) và hướng dẫn tái lập/chạy demo.

## 1. Phạm vi và giao diện dùng chung

Transformer tuân thủ hoàn toàn giao diện dữ liệu và chấm điểm từ [bàn giao dữ liệu và đánh giá](data-and-evaluation.md):
- Sử dụng chung bộ dữ liệu đã làm sạch (`data/processed/`), Shared BPE tokenizer (`8.360` tokens, `PAD=0`, `UNK=1`, `BOS=2`, `EOS=3`) và các tham chiếu `data/references/{dev,test}.vi`.
- Mọi kết quả đều đi qua quy trình khóa `src.evaluate`: chấm `dev` → `freeze` → chấm `test`, lưu đầy đủ SHA-256 của `data/manifest.json`, `data/bpe/metadata.json`, `config`, `checkpoint` và tập tham chiếu.
- Tập `train` lọc câu dài `max_train_len=128`, giữ lại **`131.796 / 132.137`** cặp câu (`99,74%`); tập `dev` (`1.553` câu) và `test` (`1.268` câu) giữ nguyên toàn bộ.

## 2. Kiến trúc & Mã nguồn đã triển khai

- **Module mô hình (`src/models/`):** `embeddings.py` (Sinusoidal Positional Encoding + shared embedding), `attention.py` (Multi-Head Self/Cross Attention), `feedforward.py`, `encoder.py`, `decoder.py`, `transformer.py`.
  - Cấu hình chuẩn (`configs/transformer.json`): `3` tầng Encoder, `3` tầng Decoder, $d_{\text{model}}=256$, $h=4$, $d_{\text{ff}}=1024$, `dropout=0.1`, chia sẻ trọng số Embedding giữa Encoder và Decoder (`generator` tách riêng) → **`9.818.280` tham số**.
- **Huấn luyện (`src/train.py`):** Adam + Noam warm-up (`4000` steps), Label Smoothing `0.1`, FP16 AMP, `batch_size=32`, `gradient_accumulation_steps=2` (batch hiệu dụng `64`), hỗ trợ `--resume`, `--run-name` (tự tách tên run theo config), `--decoding beam4` và log TensorBoard vào `results/tensorboard/`.
- **Đánh giá & Suy luận:** `scripts/evaluate_model.py` (hỗ trợ Greedy và Beam Search `k ∈ {2, 4, 6}, alpha=0.6`, tùy chọn `--no-amp`, `--dev-only`, `--no-warmup` từ checkpoint có sẵn theo quy trình `dev -> freeze -> test`), `scripts/translate.py` (CLI dịch một câu), `scripts/app.py` (Gradio Web UI tạm thời kèm biểu đồ Cross-Attention).
- **Phân tích & Biểu đồ:** `scripts/error_analysis.py`, `scripts/plot_week4_figures.py`, `scripts/plot_week5_figures.py`, `scripts/summarize_results.py`.

## 3. Kết quả thực nghiệm trên RTX 4050 Laptop (6 GB VRAM)

| Cấu hình | Giải mã | Seed | Dev BLEU (`tst2012`) | Test BLEU (`tst2013`) | Tốc độ Test (câu/giây) | Config |
|---|---|---:|---:|---:|---:|---|
| Seq2seq BiLSTM (Hoàng) | Greedy | 42 | 19,36 | 21,28 | -- (CPU eval) | `configs/seq2seq.json` |
| Transformer chuẩn ($h=4$) | Greedy | 42 | 24,24 | 26,97 | 77,6 | `configs/transformer.json` |
| Transformer chuẩn ($h=4$) | Greedy | 123 | 24,30 | 26,94 | 76,5 | `configs/transformer.json` |
| Transformer chuẩn ($h=4$) | Greedy | 999 | 24,43 | 26,87 | 73,1 | `configs/transformer.json` |
| **Transformer Greedy (Mean ± Std)** | **Greedy** | **42, 123, 999** | **`24,32 ± 0,10`** | **`26,93 ± 0,05`** | -- | `configs/transformer.json` |
| Transformer chuẩn ($h=4$) | Beam4 (`k=4, α=0,6`) | 42 | 25,43 | 27,94 | 53,5 | `configs/transformer_beam4.json` |
| Transformer chuẩn ($h=4$) | Beam4 (`k=4, α=0,6`) | 123 | 25,20 | 27,92 | 52,0 | `configs/transformer_beam4.json` |
| Transformer chuẩn ($h=4$) | Beam4 (`k=4, α=0,6`) | 999 | **25,58** | **28,03** | 54,8 | `configs/transformer_beam4.json` |
| **Transformer Beam4 (Mean ± Std)** | **Beam4** | **42, 123, 999** | **`25,40 ± 0,19`** | **`27,96 ± 0,06`** | -- | `configs/transformer_beam4.json` |
| Ablation: Giảm Head ($h=2$) | Greedy | 42 | 24,14 | 26,65 | 20,9 | `configs/transformer_h2.json` |
| Ablation: Bỏ Warm-up (`1` step) | Greedy | 42 | 1,57 | 1,96 | 45,3 | `configs/transformer_no_warmup.json` |

*(Ghi chú: BLEU là corpus SacreBLEU `tokenize=13a`, phân biệt hoa/thường; `Std` là sample standard deviation qua 3 seed. Lưu ý sau bản vá mask 3D và chặn `PAD`/`BOS` khi giải mã trong Chặng 2, các con số Transformer Seed 42 ở bảng trên sẽ được chấm lại từ checkpoint gốc ở Chặng 3 cùng sweep `beam_size ∈ {2, 4, 6}` để đồng nhất với mã nguồn cuối.)*

## 4. Danh mục tệp bàn giao

### 4.1. Các tệp có sẵn trên Git (để đối chiếu & viết báo cáo)
- **Bản ghi JSON điểm & selection khóa test:**
  - `reports/transformer_seed42/` (`scores/` và `selections/`): 12 tệp JSON cho Seed 42 (Greedy, Beam4, Ablation `h2`, Ablation `no_warmup`).
  - `reports/transformer_multiseed/` (`scores/` và `selections/`): 12 tệp JSON cho Seed `123` và Seed `999` (Greedy và Beam4).
- **Bảng tổng hợp & bản dịch xuất ra:**
  - `results/summary.md`, `results/runs.csv`.
  - Các tệp bản dịch `.dev.txt` / `.test.txt` trong `results/` cho `transformer-{42,123,999}`, `transformer-{42,123,999}-beam4`, `transformer_h2-42`, `transformer_no_warmup-42`.
- **Phân tích lỗi, biểu đồ & báo cáo LaTeX:**
  - `reports/error_analysis.md`, `reports/error_analysis_stats.json` (đối chiếu 3 hệ thống trên 5 nhóm độ dài và 20 câu test cố định).
  - `reports/figures/`: `loss_curves.png`, `bleu_curve.png`, `decoding_comparison.png`, `length_bleu.png`, `ablation_comparison.png`, `seq2seq_vs_transformer_bleu.png`, `attention_heatmap_sample.png` và 3 heatmap đối chiếu 1–1 với Seq2seq trên cùng câu test: `transformer_attention_{0571,0141,0319}.png`.
  - `reports/draft_report_acl.tex` & `reports/references.bib`.

### 4.2. Các tệp nặng nằm trong `.gitignore` (bàn giao riêng qua Drive nếu cần)
- `checkpoints/transformer-42.pt`, `checkpoints/transformer-123.pt`, `checkpoints/transformer-999.pt` (~128 MB/tệp).
- `checkpoints/transformer_h2-42.pt`, `checkpoints/transformer_no_warmup-42.pt` (~128 MB/tệp).
- `results/tensorboard/transformer-{42,123,999}` và 2 thư mục ablation.

## 5. Lệnh tái lập và kiểm chứng nhanh

```bash
# 1. Huấn luyện đa seed và đánh giá Beam4
python src/train.py --seed 42 --epochs 12
python src/train.py --seed 123 --epochs 12
python src/train.py --seed 999 --epochs 12
python scripts/evaluate_model.py --checkpoint checkpoints/transformer-42.pt --config configs/transformer_beam4.json --seed 42 --decoding beam4 --beam-size 4
python scripts/evaluate_model.py --checkpoint checkpoints/transformer-123.pt --config configs/transformer_beam4.json --seed 123 --decoding beam4 --beam-size 4
python scripts/evaluate_model.py --checkpoint checkpoints/transformer-999.pt --config configs/transformer_beam4.json --seed 999 --decoding beam4 --beam-size 4

# 2. Ablation
python src/train.py --config configs/transformer_h2.json --seed 42 --epochs 12
python src/train.py --config configs/transformer_no_warmup.json --seed 42 --epochs 10

# 3. Tổng hợp bảng, phân tích lỗi & biểu đồ
python scripts/summarize_results.py --results reports/seq2seq_b16_seed42/test_score.json reports/transformer_seed42/scores/transformer-42.test.json reports/transformer_multiseed/scores/transformer-123.test.json reports/transformer_multiseed/scores/transformer-999.test.json reports/transformer_seed42/scores/transformer-42-beam4.test.json reports/transformer_multiseed/scores/transformer-123-beam4.test.json reports/transformer_multiseed/scores/transformer-999-beam4.test.json reports/transformer_seed42/scores/transformer_h2-42.test.json reports/transformer_seed42/scores/transformer_no_warmup-42.test.json --output-dir results
python scripts/error_analysis.py
python scripts/plot_week4_figures.py
python scripts/plot_week5_figures.py

# 4. Chạy demo trực tiếp (yêu cầu đã đặt checkpoint vào checkpoints/)
python scripts/translate.py --text "I love studying deep learning and neural networks ." --decoding beam --beam-size 4
python scripts/app.py
```
