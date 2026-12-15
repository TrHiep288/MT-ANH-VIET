# MT-ANH-VIET — Dịch máy Anh–Việt: Seq2seq Attention vs Transformer

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-From%20Scratch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-IWSLT'15%20En--Vi-1f77b4)](docs/data-and-evaluation.md)
[![Metric](https://img.shields.io/badge/SacreBLEU-2.5.1%20(13a%2C%20mixed)-2ca02c)](src/evaluate.py)
[![Tests](https://img.shields.io/badge/Pytest-159%20passed-brightgreen)](tests/)

> **Bài tập lớn môn Học sâu — Đề tài 8:** Tự cài đặt từ đầu mô hình **Seq2seq BiLSTM + Bahdanau Attention** và **Transformer thu gọn** theo bài báo gốc (*Vaswani et al., 2017*) cho bài toán dịch máy Anh–Việt trên tập **IWSLT'15 En–Vi**, đối chiếu công bằng trên cùng quy trình dữ liệu, từ vựng và thước đo, đồng thời triển khai đầy đủ ba nhánh mở rộng: **So sánh Tokenizer (BPE / SentencePiece / Word-level)**, **Greedy vs Beam Search**, và **Fine-tune EnViT5-base + LoRA** làm mốc tham chiếu.

---

## Mục lục

1. [Tổng quan đề tài & Mức độ hoàn thành](#1-tổng-quan-đề-tài--mức-độ-hoàn-thành)
2. [Thành viên & Phân công kỹ thuật](#2-thành-viên--phân-công-kỹ-thuật)
3. [Kiến trúc hệ thống & Hợp đồng tái lập](#3-kiến-trúc-hệ-thống--hợp-đồng-tái-lập)
4. [Kết quả thực nghiệm toàn diện (Seed 42)](#4-kết-quả-thực-nghiệm-toàn-diện-seed-42)
5. [Cài đặt & Chuẩn bị dữ liệu](#5-cài-đặt--chuẩn-bị-dữ-liệu)
6. [Hướng dẫn Huấn luyện, Đánh giá & Demo](#6-hướng-dẫn-huấn-luyện-đánh-giá--demo)
7. [Bàn giao Checkpoint & Xác minh SHA-256](#7-bàn-giao-checkpoint--xác-minh-sha-256)
8. [Cấu trúc kho mã nguồn](#8-cấu-trúc-kho-mã-nguồn)

---

## 1. Tổng quan đề tài & Mức độ hoàn thành

- **Đầu vào:** Câu tiếng Anh (`en`).
- **Đầu ra:** Bản dịch tiếng Việt (`vi`) kèm ma trận chú ý (*Attention Map*) giữa chuỗi nguồn và chuỗi đích để phân tích căn chỉnh.
- **Dữ liệu:** IWSLT'15 En–Vi (**133.317** cặp gốc → **132.137** cặp `train` sau làm sạch; **1.553** `dev` `tst2012`; **1.268** `test` `tst2013`).
- **Kỹ thuật cốt lõi:** BiLSTM Encoder–Decoder, Bahdanau Attention, Multi-Head Self/Cross-Attention Transformer, Noam Warm-up, Label Smoothing, Shared BPE / SentencePiece Unigram / Word-level, Beam Search (GNMT length penalty), Corpus SacreBLEU, LoRA (`PEFT`).

| Hạng mục theo yêu cầu Đề tài 8 | Trạng thái | Thành phần triển khai & Minh chứng |
|---|:---:|---|
| **Yêu cầu tối thiểu 1:** Tự cài Seq2seq LSTM có attention | Hoàn thành | `src/models/seq2seq/` (BiLSTM 2 tầng + Bahdanau Attention, `10.805.672` tham số) |
| **Yêu cầu tối thiểu 2:** Tự cài Transformer nhỏ theo bài báo gốc | Hoàn thành | `src/models/transformer/` (3+3 tầng, `d_model=256`, `h=4`, `9.818.280` tham số) |
| **Yêu cầu tối thiểu 3:** Đánh giá bằng BLEU | Hoàn thành | `src/evaluate.py` — Corpus SacreBLEU `2.5.1` (`tok:13a`, phân biệt hoa/thường), khóa `dev → freeze → test` |
| **Yêu cầu tối thiểu 4:** Trực quan hóa Attention | Hoàn thành | `src/analysis/attention_maps.py`, `scripts/plot_week5_figures.py`, Web Demo `demo/app.py` (song song 2 heatmap) |
| **Mở rộng 1:** So sánh tokenizer BPE, SentencePiece và mức từ | Hoàn thành | `src/tokenizer.py`, `scripts/compare_tokenizers.py`, [reports/tokenizer_comparison.md](reports/tokenizer_comparison.md) |
| **Mở rộng 2:** So sánh Greedy và Beam Search | Hoàn thành | `src/inference/beam_search.py`, `Transformer.generate_beam_search`, sweep `k ∈ {1, 2, 4, 6}` (`α=0,6`) |
| **Mở rộng 3:** Fine-tune EnViT5 làm mốc tham chiếu | Hoàn thành | `VietAI/envit5-base` + LoRA (`r=16, α=32`), [reports/envit5_seed42/](reports/envit5_seed42/) |

---

## 2. Thành viên & Phân công kỹ thuật

| Họ tên | MSSV | Trách nhiệm kỹ thuật | Tài liệu & báo cáo bàn giao |
|---|---|---|---|
| **Văn Đức Hiếu** | `24022331` | Pipeline dữ liệu IWSLT'15, kiểm định chống rò rỉ, Shared BPE tokenizer, hệ thống chấm điểm khóa test (`src.evaluate`) và nhánh mở rộng so sánh 3 tokenizer (BPE / SentencePiece / Word-level) | [docs/data-and-evaluation.md](docs/data-and-evaluation.md), [reports/tokenizer_comparison.md](reports/tokenizer_comparison.md) |
| **Lương Quang Hoàng** | `24022337` | Seq2seq BiLSTM + Bahdanau Attention, length bucketing, Beam Search, Web Demo hợp nhất (`demo/app.py`) và nhánh mở rộng pretrained EnViT5-base + LoRA | [reports/seq2seq_b16_seed42/](reports/seq2seq_b16_seed42/), [reports/envit5_seed42/](reports/envit5_seed42/) |
| **Ngô Trọng Hiệp** | `24022325` | Transformer thu gọn từ đầu, Beam Search, Ablation Study (`h=2`, đối chứng warm-up), phân tích lỗi theo độ dài và trực quan hóa Cross-Attention | [docs/transformer-handover.md](docs/transformer-handover.md), [reports/error_analysis.md](reports/error_analysis.md) |

---

## 3. Kiến trúc hệ thống & Hợp đồng tái lập

### 3.1 Quy trình dữ liệu & kiểm soát rò rỉ
- **Xác minh nguồn gốc:** Kiểm tra SHA-256 từng tệp gốc trước khi tiền xử lý (`configs/data_sources.json`); khóa toàn bộ mã băm dữ liệu gốc, dữ liệu sạch và tham chiếu trong `data/manifest.json` (`d85170344cbf...`).
- **Chuẩn hóa tối thiểu, không làm mất thông tin:** Chuẩn hóa Unicode NFC và gộp khoảng trắng; bảo toàn chữ hoa/thường, dấu thanh tiếng Việt, dấu câu và thực thể HTML.
- **Chỉ lọc trên `train`, tuyệt đối giữ nguyên `dev`/`test`:** Loại `151` cặp rỗng, `406` cặp trùng nội bộ, `621` lần xuất hiện trùng khớp với `dev`/`test` và `2` cặp sai căn chỉnh đã xác minh thủ công (dòng `133.316–133.317`, xem [reports/alignment_audit.md](reports/alignment_audit.md)). Kết quả còn **132.137** cặp `train`, **1.553** cặp `dev`, **1.268** cặp `test`. Tham chiếu `data/references/{dev,test}.vi` giữ nguyên từng byte.
- **Giao thức đánh giá `dev → freeze → test`:** Mọi thí nghiệm chính thức đều chấm `dev` → khóa lựa chọn qua `src.evaluate freeze` (ghi một lần `write_once`) → chấm `test` kèm `--selection`. Mọi bản ghi JSON và checkpoint đều mang chữ ký SHA-256 của dữ liệu, tokenizer (`tokenizer_metadata_sha256`), cấu hình, checkpoint và bản dịch.

### 3.2 So sánh cấu hình kiến trúc giữa các hệ thống

| Khía cạnh | Seq2seq BiLSTM + Bahdanau | Transformer thu gọn (Chính & 3 Tokenizer) | EnViT5-base + LoRA (Tham chiếu) |
|---|---|---|---|
| **Kiến trúc** | 2 tầng BiLSTM (`128×2`) + 2 tầng LSTM (`256`) + Bahdanau | 3+3 tầng Encoder/Decoder (`d_model=256`, `h=4`, `d_ff=1024`) | T5 Encoder–Decoder pretrained (`VietAI/envit5-base`) + LoRA (`r=16, α=32`) |
| **Tokenizer & Vocab** | Shared BPE (`8.360`, `PAD=0..EOS=3`) | Shared BPE / SPM Unigram / Word-level (cùng `8.360`) | SentencePiece riêng của EnViT5 (`50.100`) |
| **Tham số (tổng / train)** | `10.805.672` / `10.805.672` | `9.818.280` / `9.818.280` *(chia sẻ embedding EN/VI, `generator` riêng)* | `276.872.448` / `1.769.472` (`0,64%`) |
| **Tối ưu & Loss** | Adam (`lr=1e-3`), CE (`label_smoothing=0,0`), AMP FP16 | Adam (`β=(0,9; 0,98)`), Noam warm-up `4.000` bước (`peak=5e-4`), CE (`ls=0,1`), AMP FP16 | AdamW (`lr=3e-4`), linear warmup `5%`, `ls=0,1`, FP32 |
| **Batch hiệu dụng & Lọc dài** | `BucketBatchSampler`, `bs=16`, giữ đủ `132.137` câu | `bs=32 × 2 = 64`, lọc `train ≤ 128` (`99,63–99,82%`) | `bs=16 × 2 = 32`, `max_train_len=128` (`3` epoch) |
| **Đánh giá suy luận** | FP32, `bs=32`, CUDA warm-up, chặn `PAD/BOS` | FP32 (`--no-amp`), `bs=32`, CUDA warm-up, chặn `PAD/BOS` | FP32, `bs=32`, CUDA warm-up (`max_new_tokens=150`) |

---

## 4. Kết quả thực nghiệm toàn diện (Seed 42)

### 4.1 Đối chiếu cốt lõi & Mở rộng Greedy vs Beam Search

Hai checkpoint chính (**Seq2seq epoch 14** và **Transformer BPE epoch 21**) được chấm trên **cùng GPU `RTX 4050 Laptop`, `FP32`, `batch_size=32`** với bước khởi động CUDA trước khi bấm giờ:

| Mô hình (Shared BPE `8.360`) | Giải mã | Dev BLEU (`tst2012`) | Test BLEU (`tst2013`) | Tốc độ Test (câu/giây) | Tham số |
|---|---|---:|---:|---:|---:|
| Seq2seq BiLSTM + Bahdanau | Greedy | 19,36 | 21,26 | **191,13** | 10.805.672 |
| Seq2seq BiLSTM + Bahdanau | Beam4 (`k=4, α=0,6`) | 20,92 | 23,05 | 72,90 | 10.805.672 |
| Transformer thu gọn (epoch 21) | Greedy | 25,10 | 27,89 | 28,72 | 9.818.280 |
| Transformer thu gọn (epoch 21) | Beam4 (`k=4, α=0,6`) | **25,85** | **28,49** | 30,44 | 9.818.280 |

- **Khảo sát độ rộng chùm tia trên `dev` (`k ∈ {1, 2, 4, 6}`, `α=0,6`):**
  - **Seq2seq:** `19,36` (Greedy) → `20,48` (Beam2) → `20,92` (Beam4) → `21,09` (Beam6).
  - **Transformer:** `25,10` (Greedy) → `25,58` (Beam2) → `25,85` (Beam4) → `25,90` (Beam6).
  - Bảng `test` khóa cố định **Greedy** và **Beam4** để so sánh trực tiếp cùng cấu hình giải mã.
- **Lý giải tốc độ suy luận:** Dù Transformer song song toàn chuỗi khi huấn luyện, cài đặt từ đầu hiện **chưa dùng KV-Cache** khi giải mã tự hồi quy nên phải tính lại Self-Attention trên toàn tiền tố `1..t` ở mỗi bước, khiến tốc độ suy luận chậm hơn LSTM (chỉ truyền trạng thái `(h_t, c_t)` kích thước cố định).
- **Ablation Study trên Transformer (mốc 12 epoch, Greedy):**
  - *Giảm số Attention Head (`Tesla T4`):* Chuẩn `h=4` đạt `27,30` Test BLEU so với `h=2` đạt `26,98` (`-0,32` BLEU).
  - *Đối chứng Noam Warm-up (`RTX 4050 Laptop`, cùng ngân sách 12 epoch):* Sau khi sửa `WarmupLRScheduler` giữ hằng `peak_lr = 5e-4` khi `warmup_steps <= 1` (khắc phục lỗi sụt LR `63,25×` ở lần chạy cũ `2,13` BLEU), lịch `warmup_steps = 4000` đạt **27,07 Test BLEU** (`24,30` dev) so với bỏ warm-up đạt **26,32 Test BLEU** (`23,70` dev, chênh lệch **+0,75 BLEU**).

<p align="center">
  <img src="reports/figures/seq2seq_vs_transformer_bleu.png" width="48%" alt="Tiến trình hội tụ Dev BLEU">
  <img src="reports/figures/beam_sweep.png" width="48%" alt="Khảo sát Beam Size">
</p>

Chi tiết xem tại [results/summary.md](results/summary.md), [reports/transformer_seed42/warmup_control.json](reports/transformer_seed42/warmup_control.json) và [reports/transformer_seed42/training_outcome.json](reports/transformer_seed42/training_outcome.json).

---

### 4.2 Mở rộng 1: So sánh Tokenizer — BPE, SentencePiece Unigram và mức từ

Thí nghiệm kiểm soát chặt chẽ: cả ba bộ tách từ chỉ học trên `train` sạch, khóa **cùng `vocab_size = 8.360`**, huấn luyện cùng kiến trúc Transformer (**đúng `9.818.280` tham số**), `Seed = 42`, ngân sách tối đa `25` epoch (`patience = 4`), đánh giá `FP32` theo giao thức `dev → freeze → test`.

| Tokenizer (`vocab = 8.360`) | OOV Test EN / VI (%) | Fertility EN / VI | Roundtrip EN / VI (%) | Dev BLEU (Greedy / Beam4) | Test BLEU (Greedy / Beam4) | `<unk>` trong bản dịch Test Beam4 |
|---|---:|---:|---:|---:|---:|---:|
| Shared BPE (`subword-nmt`) | 0,0032 / 0,0056 | 1,183 / 1,053 | **99,92** / 99,84 | 25,10 / 25,85 | 27,89 / 28,49 | **0 (0,00%, 0/1.268 câu)** |
| **SentencePiece (Unigram)** | **0,0028 / 0,0027** | 1,327 / 1,120 | **99,92 / 99,92** | **25,28 / 25,91** | **28,41 / 28,98** | **0 (0,00%, 0/1.268 câu)** |
| Word-level (Whitespace) | 7,3930 / 2,3989 | **1,000 / 1,000** | 33,83 / 64,75 | 23,23 / 24,07 | 25,26 / 26,34 | 1.021 (3,19%, 528/1.268 câu) |

- **SentencePiece Unigram vượt trội nhất** ở cả Greedy (**+0,52 BLEU** so với BPE) lẫn Beam4 (**+0,49 BLEU** so với BPE), dẫn đầu trên cả ba nhóm độ dài câu nguồn Test Beam4:
  - `<15` từ (`n=485`): **30,58** (SPM) vs `29,87` (BPE) vs `27,02` (Word)
  - `15–30` từ (`n=530`): **28,95** (SPM) vs `28,34` (BPE) vs `26,49` (Word)
  - `>30` từ (`n=253`): **28,41** (SPM) vs `28,16` (BPE) vs `25,92` (Word)
- **Tác động của phân mảnh hình vị & OOV:** Ở Câu Test #319 (`"getting poisoned"`), SentencePiece tách `▁poison ed` giữ đúng gốc từ và dịch chính xác `"bị nhiễm độc"`; BPE tách `po@@ is@@ oned` dẫn đến dịch sai `"bị bỏ rơi"`; còn Word-level rơi vào OOV và sinh `"<unk> <unk>"` (41,6% câu dịch Word-level bị chứa `<unk>`, tụt `-2,15` đến `-2,64` BLEU so với các phương pháp subword).
- **Đánh đổi kích thước từ vựng của Word-level:** Do tầng `generator` tách trọng số riêng (`+513` tham số mỗi mục từ vựng mới), ngay cả khi mở rộng Word-level lên toàn bộ `44.313` từ có tần suất `≥ 2` (đẩy mô hình lên **`28,26M`** tham số — gấp gần 3×), OOV trên `test.en` vẫn còn `1,79%`.
- **Ghi chú phần cứng:** Biến thể SentencePiece và Word-level chạy trên `RTX 3050 Laptop`, còn mốc BPE trên `RTX 4050 Laptop`; do khác phần cứng nên chỉ đối chiếu chất lượng dịch (SacreBLEU, `<unk>`), không so tốc độ câu/giây giữa hai GPU.

<p align="center">
  <img src="reports/figures/tokenizer_oov_and_fertility.png" width="54%" alt="So sánh OOV và Fertility 3 Tokenizer">
  <img src="reports/figures/tokenizer_bleu_comparison.png" width="42%" alt="So sánh Test BLEU 3 Tokenizer">
</p>

Chi tiết xem tại [reports/tokenizer_comparison.md](reports/tokenizer_comparison.md), [reports/tokenizer_comparison.json](reports/tokenizer_comparison.json), [reports/tokenizer_comparison/length_and_unk_analysis.json](reports/tokenizer_comparison/length_and_unk_analysis.json) và [reports/tokenizer_comparison/examples.txt](reports/tokenizer_comparison/examples.txt).

---

### 4.3 Mở rộng 2: Mô hình tham chiếu Pretrained — EnViT5-base + LoRA

Fine-tune `VietAI/envit5-base` (`276,87M` tham số; LoRA chỉ huấn luyện `1,77M` tham số = `0,64%`) trong `3` epoch (`110,75` phút trên Kaggle `Tesla T4`) trên đúng cùng bộ dữ liệu IWSLT'15 sạch và đo lại tốc độ `FP32`, `batch_size=32` trên cùng `RTX 4050 Laptop`:

| Mô hình | Giải mã (khóa Dev) | Dev BLEU | Test BLEU | Tốc độ Test RTX 4050 / T4 (câu/giây) | Tham số (tổng / train) |
|---|---|---:|---:|---:|---:|
| **EnViT5-base + LoRA (`epoch 3`)** | Beam6 | **28,14** | **31,86** | 1,48 (`RTX 4050`) / 6,77 (`Tesla T4`) | 276.872.448 / 1.769.472 |

- **Khảo sát Beam trên `dev` (Greedy / Beam2 / Beam4 / Beam6):** `26,81 / 27,46 / 27,95 / 28,14` (`freeze` khóa `beam6`).
  - Tốc độ `dev` trên `RTX 4050`: `3,15 / 3,37 / 2,31 / 1,57` câu/giây; trên `Tesla T4`: `18,94 / 15,03 / 11,49 / 8,16` câu/giây.
- **BLEU Test theo độ dài câu nguồn (`<15 / 15–30 / >30`):** `31,85` (`n=485`) / `32,03` (`n=530`) / `31,70` (`n=253`).
- **Đánh đổi chất lượng – chi phí:** EnViT5 vượt Transformer BPE **+3,37 BLEU** (vượt Transformer SPM **+2,88 BLEU** và Seq2seq **+8,81 BLEU**), nhưng tốc độ trên GPU 6 GB VRAM chậm hơn ~20× so với Transformer thu gọn và ~49× so với Seq2seq.

Chi tiết xem tại [reports/envit5_seed42/](reports/envit5_seed42/), [reports/envit5_seed42/rtx4050/](reports/envit5_seed42/rtx4050/) và [reports/envit5_seed42/envi-t5.ipynb](reports/envit5_seed42/envi-t5.ipynb) *(môi trường riêng: `transformers>=4.55,<5`, `peft>=0.14,<0.18`, `accelerate`, `sentencepiece`, `datasets`)*.

---

### 4.4 Phân tích theo độ dài câu & Trực quan hóa Attention

Transformer giữ vững ưu thế trước Seq2seq trên mọi dải độ dài câu nguồn (đặc biệt trên câu dài `>30` từ nơi cơ chế tự chú ý khắc phục nút cổ chai trạng thái ẩn của RNN), đồng thời bản đồ Cross-Attention thể hiện rõ căn chỉnh từ–từ và đảo trật tự cụm danh từ Anh–Việt.

<p align="center">
  <img src="reports/figures/length_bleu.png" width="49%" alt="BLEU theo độ dài câu nguồn">
  <img src="reports/figures/attention_heatmap_sample.png" width="47%" alt="Attention Heatmap mẫu">
</p>

Chi tiết 20 câu phân tích lỗi định tính xem tại [reports/error_analysis.md](reports/error_analysis.md).

---

## 5. Cài đặt & Chuẩn bị dữ liệu

Yêu cầu **Python 3.11+**. Chạy toàn bộ lệnh từ thư mục gốc của kho mã:

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows (Linux/macOS: source .venv/bin/activate)

# 1. Cài PyTorch phù hợp CPU hoặc CUDA tại https://pytorch.org/get-started/locally/
# 2. Cài dependency của dự án:
pip install -r requirements.txt

# 3. Tải, kiểm tra SHA-256, làm sạch IWSLT'15 và học tokenizer:
python scripts/download_data.py     # Thêm `--source mirror` nếu máy chủ Stanford timeout
python scripts/prepare_data.py
python scripts/train_bpe.py         # Hoặc `python scripts/train_tokenizers.py` để học đủ BPE + SPM + Word

# 4. Chạy bộ kiểm thử tự động:
python -m pytest -q
```

---

## 6. Hướng dẫn Huấn luyện, Đánh giá & Demo

### 6.1 Huấn luyện & suy luận Seq2seq BiLSTM + Bahdanau
```bash
# Huấn luyện đầy đủ trên GPU (batch 16, length bucketing, AMP, early stopping)
python scripts/train_seq2seq.py --device cuda --seed 42

# Sinh bản dịch Beam4 (hỗ trợ configs/seq2seq.json và seq2seq_beam{2,4,6}.json)
python scripts/predict_seq2seq.py \
  --checkpoint runs/seq2seq_b16_seed42/best.pt \
  --config configs/seq2seq_beam4.json \
  --split dev --batch-size 32 \
  --output runs/seq2seq_b16_seed42/dev_beam4_predictions.txt \
  --metrics-output runs/seq2seq_b16_seed42/dev_beam4_metrics.json
```

### 6.2 Huấn luyện, `--resume` và đánh giá Transformer
```bash
# Huấn luyện mới (tự lưu cả `transformer-42.pt` tốt nhất và `transformer-42.last.pt` để resume)
python src/train_transformer.py --seed 42 --epochs 25 --device cuda \
  --checkpoint-dir runs/transformer_seed42/checkpoints \
  --results-dir runs/transformer_seed42

# Tiếp tục khi bị ngắt (khôi phục trọng số, Adam, LR step, AMP scaler, RNG và patience)
python src/train_transformer.py --resume --seed 42 --epochs 25 --device cuda \
  --checkpoint-dir runs/transformer_seed42/checkpoints \
  --results-dir runs/transformer_seed42

# Đánh giá đồng nhất Chặng 3 cho cả Seq2seq & Transformer trên cùng GPU (FP32, batch 32)
python scripts/run_stage3_eval.py --device cuda --batch-size 32 --skip-ablation
```

> Lệnh chạy tiếp từ checkpoint epoch 12 cũ và tái lập toàn bộ ablation (`h=2`, `warmup_steps=1`) xem chi tiết tại [docs/transformer-handover.md](docs/transformer-handover.md#tái-lập-ablation-transformer-seed-42).

### 6.3 Tái lập mở rộng So sánh 3 Tokenizer (BPE / SentencePiece / Word-level)
```bash
python scripts/train_tokenizers.py

# SentencePiece Unigram (tự nhận diện tokenizer từ config; tương tự với configs/transformer_word*.json)
python src/train_transformer.py --config configs/transformer_spm.json --seed 42 --epochs 25 --device cuda \
  --checkpoint-dir runs/tokenizer_exp/checkpoints --results-dir runs/tokenizer_exp/train_runs/spm
python scripts/evaluate_model.py --checkpoint runs/tokenizer_exp/checkpoints/transformer_spm-42.pt \
  --config configs/transformer_spm_beam4.json --seed 42 --device cuda --batch-size 32 --no-amp \
  --results-dir runs/tokenizer_exp/eval_runs

# Tổng hợp bảng & vẽ toàn bộ biểu đồ so sánh 3 tokenizer
python scripts/compare_tokenizers.py --extrinsic-dir reports/tokenizer_comparison/scores
```
Hoặc chạy trọn gói trên GPU Kaggle/Colab bằng [reports/tokenizer_comparison/tokenizer_comparison_kaggle.ipynb](reports/tokenizer_comparison/tokenizer_comparison_kaggle.ipynb).

### 6.4 Demo Web trực quan hóa Attention, TensorBoard & Tái tạo biểu đồ
```bash
# Khởi chạy Web Demo Gradio so sánh song song Seq2seq và Transformer (http://127.0.0.1:7860)
python demo/app.py

# Xem biểu đồ huấn luyện trên TensorBoard
tensorboard --logdir results/tensorboard

# Tái tạo phân tích lỗi và toàn bộ biểu đồ báo cáo
python scripts/error_analysis.py
python scripts/plot_week4_figures.py
python scripts/plot_week5_figures.py --verify-predictions
```

---

## 7. Bàn giao Checkpoint & Xác minh SHA-256

Theo quy định dung lượng Git, các tệp dữ liệu và trọng số lớn (`data/`, `runs/`, `checkpoints/`, `*.pt`, `*.safetensors`) không được commit trực tiếp. Toàn bộ checkpoint chính, ablation, seed phụ và log TensorBoard được lưu trên **[Google Drive của nhóm](https://drive.google.com/drive/folders/19DIwwFCMO-q4Pyk5AUT3rVk5HqKXuMk9)**.

| Thành phần | Đường dẫn đặt cục bộ | Mô tả | SHA-256 xác minh |
|---|---|---|---|
| **Seq2seq (chính)** | `runs/seq2seq_b16_seed42/best.pt` | Epoch 14, Shared BPE | `c29ea0d61fc9b8683bf19e785fffa5e47d5c3ed75e44f8a4e8cf87a86269166d` |
| **Transformer BPE (chính)** | `checkpoints/transformer-42.pt` | Epoch 21, Shared BPE | `1ed75c5bed408bf63a35eeedf05a739b5f587d63d4e76896dcd7249d4a7f2629` |
| **Transformer BPE (epoch 12)** | `checkpoints/transformer-epoch12-42.pt` | Mốc kiểm thử `--resume` | `e1d851e0193dd11f72202b0b1620e2a853383c9e6a791be1568d924d9a49d776` |
| **Transformer SPM** | `runs/tokenizer_exp/checkpoints/transformer_spm-42.pt` | Epoch 20, SentencePiece Unigram | `27a31be5c43767f58f2051b627e3f8e1b0a81a5ec1d71db090133451f189a78b` |
| **Transformer Word** | `runs/tokenizer_exp/checkpoints/transformer_word-42.pt` | Epoch 24, Word-level | `621b5395f7ddfe81efd058619cf2c06084b680a1e51c084e15081caccd3b08db` |
| **EnViT5 + LoRA** | `envit5_best_adapter_for_drive.zip` → `adapter_model.safetensors` | Epoch 3, LoRA `r=16` | `509d0dd1f8d3c67cb565c92e79bff55088490715d1e8d912e0b12d5a3f0cbb02` |

> Các checkpoint ablation (`transformer_h2-42.pt`, `transformer_no_warmup-42.pt`, `warmup_control_seed42/`), seed phụ (`transformer-123.pt`, `transformer-999.pt`) và log TensorBoard (`tensorboard_logs.zip`, `tensorboard_ablation_and_warmup_logs.zip`) cùng nằm trên [Drive của nhóm](https://drive.google.com/drive/folders/19DIwwFCMO-q4Pyk5AUT3rVk5HqKXuMk9).

---

## 8. Cấu trúc kho mã nguồn

```text
MT-ANH-VIET/
├── configs/                         # Cấu hình dữ liệu/checksum, Seq2seq, Transformer (BPE/SPM/Word/Ablation)
├── demo/
│   ├── app.py                       # Web Demo Gradio so sánh song song Seq2seq vs Transformer + Attention Map
│   └── theme.css                    # Giao diện sáng tối ưu hiển thị biểu đồ
├── docs/
│   ├── data-and-evaluation.md       # Tài liệu bàn giao dữ liệu, BPE và giao thức khóa test
│   └── transformer-handover.md      # Tài liệu bàn giao kiến trúc Transformer, ablation và đối chiếu
├── reports/
│   ├── figures/                     # Toàn bộ biểu đồ chất lượng cao (300 DPI) cho báo cáo ACL
│   ├── seq2seq_b16_seed42/          # Bản ghi điểm, selection, lịch sử và predictions của Seq2seq
│   ├── transformer_seed42/          # Bản ghi điểm, selection, lịch sử, warmup_control của Transformer
│   ├── tokenizer_comparison/        # Điểm, selection, lịch sử, predictions, phân tích <unk> & notebook 3 tokenizer
│   ├── envit5_seed42/               # Điểm T4/RTX 4050, selection, lịch sử & notebook EnViT5 + LoRA
│   ├── error_analysis.md            # Phân tích lỗi theo độ dài và 20 mẫu đối chiếu
│   └── tokenizer_comparison.md      # Báo cáo tổng hợp so sánh BPE vs SentencePiece vs Word-level
├── results/                         # Bảng tổng kết chung (summary.md, runs.csv), predictions & TensorBoard
├── scripts/                         # CLI chuẩn bị dữ liệu, học tokenizer, train/eval, phân tích và vẽ hình
├── src/
│   ├── data.py                      # Tải, xác minh SHA-256, làm sạch và khóa manifest
│   ├── tokenizer.py                 # SharedTokenizer (BPE), SentencePieceTokenizer, WordTokenizer & loader chung
│   ├── dataset.py                   # TranslationDataset và collate_batch dùng chung cho mọi mô hình
│   ├── samplers.py                  # BucketBatchSampler cho Seq2seq
│   ├── evaluate.py                  # SacreBLEU + quy trình khóa dev -> freeze -> test
│   ├── training_state.py            # Lưu/khôi phục RNG theo device và ghi checkpoint nguyên tử
│   ├── train_transformer.py         # Trainer Transformer (AMP, Noam warm-up, gradient accumulation, resume)
│   ├── analysis/attention_maps.py   # Vẽ Attention Heatmap độc lập cho báo cáo & Gradio
│   ├── inference/                   # Greedy/Beam Search và Predictor thống nhất (Seq2Seq & Transformer)
│   └── models/                      # Cài đặt từ đầu: seq2seq/ (BiLSTM + Bahdanau) và transformer/
└── tests/                           # 159+ kiểm thử đơn vị và tích hợp (CI chạy tự động trên GitHub Actions)
```
