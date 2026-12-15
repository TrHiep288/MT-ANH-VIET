# Phần mở rộng: So sánh Tokenizer BPE, SentencePiece và Mức từ (Word-level)

Tất cả 3 tokenizer được học **chỉ trên tập `train` sạch** (`data/processed/train.{en,vi}`, 132.137 cặp câu, manifest SHA-256 `d85170344cbf...`), giữ nguyên quy tắc chuẩn hóa NFC + gộp khoảng trắng, bảo toàn dấu thanh tiếng Việt, chữ hoa/thường, dấu câu và HTML entities, cùng 4 token điều khiển cố định (`<pad>=0`, `<unk>=1`, `<bos>=2`, `<eos>=3`) và **cùng kích thước từ vựng 8.360 tokens** để bảo đảm mô hình Transformer có số tham số bằng nhau tuyệt đối (`9.818.280`).

## 1. So sánh nội tại trên tập Test (`tst2013`, 1.268 cặp) và Dev (`tst2012`, 1.553 cặp)

| Tokenizer | Vocab | OOV Dev EN/VI (%) | OOV Test EN/VI (%) | Fertility Test EN/VI | Độ dài TB Test EN/VI | Roundtrip khớp 100% Test EN/VI | Giữ lại Train (`≤128`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shared BPE (subword-nmt) | 8,360 | 0.0000% / 0.0028% | 0.0032% / 0.0056% | 1.183 / 1.053 | 24.93 / 27.96 | 99.92% / 99.84% | 99.74% (131,796) |
| SentencePiece (Unigram) | 8,360 | 0.0000% / 0.0026% | 0.0028% / 0.0027% | 1.327 / 1.120 | 27.97 / 29.75 | 99.92% / 99.92% | 99.63% (131,652) |
| Word-level (Whitespace) | 8,360 | 6.3574% / 1.9856% | 7.3930% / 2.3989% | 1.000 / 1.000 | 21.08 / 26.56 | 33.83% / 64.75% | 99.82% (131,902) |

## 2. Phân tích độ nhạy kích thước từ vựng của Word-level

Tổng số loại từ duy nhất trong `train.en + train.vi`: **66,674** từ.

| Mức giới hạn Vocab (Word-level) | Vocab thực tế | Tham số Transformer ước tính | OOV Dev EN/VI (%) | OOV Test EN/VI (%) |
|---|---:|---:|---:|---:|
| 4,000 | 4,000 | 7,581,600 | 11.81% / 3.62% | 13.07% / 4.51% |
| 8,360 | 8,360 | 9,818,280 | 6.36% / 1.99% | 7.39% / 2.40% |
| 16,000 | 16,000 | 13,737,600 | 3.62% / 1.17% | 4.26% / 1.35% |
| 32,000 | 32,000 | 21,945,600 | 1.98% / 0.69% | 2.41% / 0.79% |
| Full (min_freq=2) | 44,313 | 28,262,169 | 1.45% / 0.56% | 1.79% / 0.64% |

## 3. So sánh chất lượng dịch đầu-cuối (Transformer thu gọn, Seed 42, `dev → freeze → test`)

| Tokenizer | Vocab | Tham số | Dev BLEU (Greedy / Beam4) | Test BLEU (Greedy / Beam4) | Thiết bị |
|---|---:|---:|---:|---:|---|
| Shared BPE (subword-nmt) | 8,360 | 9,818,280 | 25.10 / 25.85 | 27.89 / 28.49 | NVIDIA GeForce RTX 4050 Laptop GPU |
| SentencePiece (Unigram) | 8,360 | 9,818,280 | 25.28 / 25.91 | 28.41 / 28.98 | NVIDIA GeForce RTX 3050 Laptop GPU |
| Word-level (Whitespace) | 8,360 | 9,818,280 | 23.23 / 24.07 | 25.26 / 26.34 | NVIDIA GeForce RTX 3050 Laptop GPU |

## 4. Minh họa định tính cách tách từ trên tập Test (`tst2013`)

### Câu test #1
- **EN gốc:** `When I was little , I thought my country was the best on the planet , and I grew up singing a song called &quot; Nothing To Envy . &quot;`
- **VI gốc:** `Khi tôi còn nhỏ , Tôi nghĩ rằng BắcTriều Tiên là đất nước tốt nhất trên thế giới và tôi thường hát bài &quot; Chúng ta chẳng có gì phải ghen tị . &quot;`
- **Shared BPE (subword-nmt)** (`EN len=32, unk=0` | `VI len=40, unk=0`): `When I was little , I thought my country was the best on the planet , and I grew up singing a song called &quot; No@@ thing To En@@ vy ...`
- **SentencePiece (Unigram)** (`EN len=40, unk=0` | `VI len=46, unk=0`): `▁When ▁I ▁was ▁little ▁, ▁I ▁thought ▁my ▁country ▁was ▁the ▁best ▁on ▁the ▁planet ▁, ▁and ▁I ▁g rew ▁up ▁sing ing ▁a ▁song ▁call ed ▁& quot ; ...`
- **Word-level (Whitespace)** (`EN len=30, unk=1` | `VI len=34, unk=3`): `When I was little , I thought my country was the best on the planet , and I grew up singing a song called &quot; Nothing To Envy→<unk> . &quot;`
  - *Roundtrip VI:* `Khi tôi còn nhỏ , Tôi nghĩ rằng <unk> <unk> là đất nước tốt nhất trên thế giới và tôi thường hát bài &quot; Chúng ta chẳng có gì phải <unk> tị . &quot;`

### Câu test #141
- **EN gốc:** `It also has disadvantages , of course , and the disadvantage of this road is that raveling can occur .`
- **VI gốc:** `Đương nhiên vẫn còn nhiều bất tiện , và điều bất tiện của loại đường này là tình trạng nứt nẻ , bong tróc có thể xảy ra .`
- **Shared BPE (subword-nmt)** (`EN len=30, unk=0` | `VI len=33, unk=0`): `It also has disa@@ d@@ v@@ ant@@ ages , of course , and the disa@@ d@@ v@@ antage of this road is that ra@@ v@@ eling can occu@@ r .`
- **SentencePiece (Unigram)** (`EN len=35, unk=0` | `VI len=40, unk=0`): `▁It ▁a lso ▁has ▁dis a d van t age s ▁, ▁of ▁course ▁, ▁and ▁the ▁dis a d van t age ▁of ▁thi s ▁road ▁is ▁that ▁ra ...`
- **Word-level (Whitespace)** (`EN len=20, unk=3` | `VI len=29, unk=2`): `It also has disadvantages→<unk> , of course , and the disadvantage→<unk> of this road is that raveling→<unk> can occur .`
  - *Roundtrip VI:* `Đương nhiên vẫn còn nhiều bất tiện , và điều bất tiện của loại đường này là tình trạng nứt <unk> , bong <unk> có thể xảy ra .`

### Câu test #319
- **EN gốc:** `The reason is that they &apos;re getting poisoned , and the reason that they &apos;re getting poisoned is because there &apos;s human-wildlife conflicts . The pastoral communities are using this poison to target predators , and in return , the vultures are falling victim to this .`
- **VI gốc:** `Lí do là chúng đang bị đầu độc , chúng bị đầu độc vì có những sự tranh giành giữa con người-và thế giới hoang dã . Những cộng đồng mục đồng đang sử dụng chất độc này để nhằm vào các con vật săn mồi nhưng thay vì vậy , những con kền kền lại là nạn nhân cho này .`
- **Shared BPE (subword-nmt)** (`EN len=63, unk=0` | `VI len=68, unk=0`): `The reason is that they &apos;re getting po@@ is@@ oned , and the reason that they &apos;re getting po@@ is@@ oned is because there &apos;s human@@ -@@ wil@@ d@@ life ...`
- **SentencePiece (Unigram)** (`EN len=79, unk=0` | `VI len=74, unk=0`): `▁The ▁reason ▁is ▁that ▁the y ▁& apos ; re ▁get ting ▁poison ed ▁, ▁and ▁the ▁reason ▁that ▁the y ▁& apos ; re ▁get ting ▁poison ed ▁is ...`
- **Word-level (Whitespace)** (`EN len=47, unk=7` | `VI len=62, unk=4`): `The reason is that they &apos;re getting poisoned→<unk> , and the reason that they &apos;re getting poisoned→<unk> is because there &apos;s human-wildlife→<unk> conflicts . The pastoral→<unk> communities are using this ...`
  - *Roundtrip VI:* `<unk> do là chúng đang bị đầu độc , chúng bị đầu độc vì có những sự tranh giành giữa con <unk> thế giới hoang dã . Những cộng đồng mục đồng đang sử dụng chất độc này để nhằm vào các con vật săn mồi nhưng thay vì vậy , những con <unk> <unk> lại là nạn nhân cho này .`

### Câu test #571
- **EN gốc:** `And I was scared .`
- **VI gốc:** `Tôi đã rất sợ .`
- **Shared BPE (subword-nmt)** (`EN len=5, unk=0` | `VI len=5, unk=0`): `And I was scared .`
- **SentencePiece (Unigram)** (`EN len=6, unk=0` | `VI len=6, unk=0`): `▁And ▁I ▁was ▁scar ed ▁.`
- **Word-level (Whitespace)** (`EN len=5, unk=0` | `VI len=5, unk=0`): `And I was scared .`
