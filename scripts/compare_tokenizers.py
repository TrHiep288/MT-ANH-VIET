"""Compare BPE, SentencePiece, and Word-level tokenizers on cleaned IWSLT'15 En-Vi.

Computes intrinsic metrics (OOV rate, fertility, length distribution, max_train_len
retention, roundtrip fidelity, speed, word-vocab sensitivity, qualitative examples),
optionally merges official Transformer extrinsic SacreBLEU results, and generates
tables (JSON/Markdown) plus publication-ready figures.
"""
import argparse
from collections import Counter
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import ROOT, read_json, read_lines, sha256, verify_manifest, write_json
from src.tokenizer import UNK, load_tokenizer


LABELS = {
    "bpe": "Shared BPE (subword-nmt)",
    "spm": "SentencePiece (Unigram)",
    "word": "Word-level (Whitespace)",
}
SHORT_LABELS = {
    "bpe": "BPE\n(8.360)",
    "spm": "SentencePiece\n(8.360)",
    "word": "Word-level\n(8.360)",
}
COLORS = {
    "bpe": "#1f77b4",
    "spm": "#2ca02c",
    "word": "#d62728",
}


def _configure_matplotlib():
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    style = "seaborn-v0_8-whitegrid"
    plt.style.use(style if style in plt.style.available else "default")


def _percentile(sorted_vals, q):
    if not sorted_vals:
        return 0
    idx = int((len(sorted_vals) - 1) * q)
    return sorted_vals[idx]


def evaluate_tokenizer_intrinsic(tokenizer, data_dir, max_train_len=128):
    """Measure intrinsic statistics of a loaded tokenizer across train/dev/test."""
    data_dir = Path(data_dir)
    splits_stats = {}
    length_samples = {}
    train_src_lens = []
    train_tgt_lens = []

    for split in ("train", "dev", "test"):
        splits_stats[split] = {}
        for lang in ("en", "vi"):
            lines = read_lines(data_dir / "processed" / f"{split}.{lang}")
            word_count = 0
            char_count = 0
            token_count = 0
            unk_count = 0
            sent_lens = []
            exact_roundtrip = 0
            check_roundtrip = split in ("dev", "test")

            t0 = time.perf_counter()
            encoded_all = []
            for line in lines:
                word_count += len(line.split())
                char_count += len(line.replace(" ", ""))
                ids = tokenizer.encode(line, add_bos=False, add_eos=False)
                encoded_all.append(ids)
                n_tok = len(ids)
                sent_lens.append(n_tok)
                token_count += n_tok
                unk_count += sum(1 for i in ids if i == UNK)
            encode_sec = max(time.perf_counter() - t0, 1e-9)

            decode_sec = None
            if check_roundtrip:
                t1 = time.perf_counter()
                for line, ids in zip(lines, encoded_all):
                    if tokenizer.decode(ids) == line:
                        exact_roundtrip += 1
                decode_sec = max(time.perf_counter() - t1, 1e-9)

            if split == "train":
                if lang == "en":
                    train_src_lens = [n + 1 for n in sent_lens]  # +EOS (matches TranslationDataset)
                else:
                    train_tgt_lens = [n + 2 for n in sent_lens]  # +BOS+EOS (matches TranslationDataset)
            elif split == "test":
                length_samples[lang] = sent_lens

            sorted_lens = sorted(sent_lens)
            splits_stats[split][lang] = {
                "sentences": len(lines),
                "words": word_count,
                "tokens": token_count,
                "unknown_tokens": unk_count,
                "oov_rate_pct": round(100.0 * unk_count / max(1, token_count), 4),
                "fertility": round(token_count / max(1, word_count), 4),
                "chars_per_token": round(char_count / max(1, token_count), 4),
                "mean_len": round(token_count / max(1, len(lines)), 2),
                "p50_len": _percentile(sorted_lens, 0.50),
                "p95_len": _percentile(sorted_lens, 0.95),
                "max_len": sorted_lens[-1] if sorted_lens else 0,
                "encode_sent_per_sec": round(len(lines) / encode_sec, 1),
                "decode_sent_per_sec": round(len(lines) / decode_sec, 1) if decode_sec is not None else None,
                "roundtrip_exact_pct": round(100.0 * exact_roundtrip / max(1, len(lines)), 2) if check_roundtrip else None,
            }

    kept = sum(
        1 for s_len, t_len in zip(train_src_lens, train_tgt_lens)
        if s_len <= max_train_len and t_len <= max_train_len
    )
    retention = {
        "max_train_len": max_train_len,
        "kept_pairs": kept,
        "total_pairs": len(train_src_lens),
        "kept_pct": round(100.0 * kept / max(1, len(train_src_lens)), 3),
    }
    return {
        "vocab_size": len(tokenizer),
        "algorithm": tokenizer.metadata.get("algorithm", "unknown"),
        "splits": splits_stats,
        "train_length_retention": retention,
    }, length_samples


def word_vocab_sensitivity(data_dir, vocab_sizes=(4000, 8360, 16000, 32000, None), min_freq=2):
    """Analyze how Word-level OOV rate and embedding size scale with vocabulary cap."""
    data_dir = Path(data_dir)
    train_lines = [line for lang in ("en", "vi") for line in read_lines(data_dir / "processed" / f"train.{lang}")]
    counts = Counter(tok for line in train_lines for tok in line.split())
    eligible = sorted((t for t, c in counts.items() if c >= min_freq), key=lambda t: (-counts[t], t))

    eval_tokens = {
        (split, lang): [tok for line in read_lines(data_dir / "processed" / f"{split}.{lang}") for tok in line.split()]
        for split in ("dev", "test")
        for lang in ("en", "vi")
    }
    rows = []
    for cap in vocab_sizes:
        selected = eligible if cap is None else eligible[: max(0, cap - 4)]
        vocab_set = set(selected)
        actual_size = len(selected) + 4
        # Transformer small (d_model=256, 3+3 layers, share_embeddings=True):
        # share_embeddings=True shares encoder.embedding and decoder.embedding (V * d_model),
        # while self.generator = nn.Linear(d_model, V) has its own weight (V * d_model) + bias (V).
        # Exact delta vs 8,360 vocab is (V - 8360) * (2 * d_model + 1) = (V - 8360) * 513.
        est_params = 9818280 + (actual_size - 8360) * (2 * 256 + 1)
        row = {
            "label": f"Full (min_freq={min_freq})" if cap is None else f"{cap:,}",
            "vocab_size": actual_size,
            "est_transformer_params": est_params,
        }
        for (split, lang), toks in eval_tokens.items():
            unk = sum(1 for t in toks if t not in vocab_set)
            row[f"{split}_{lang}_oov_pct"] = round(100.0 * unk / max(1, len(toks)), 4)
        rows.append(row)
    return {"total_unique_train_words": len(counts), "min_freq": min_freq, "sweep": rows}


def qualitative_examples(tokenizers, data_dir, indices=(0, 140, 318, 570)):
    """Extract side-by-side segmentation examples on representative test sentences."""
    data_dir = Path(data_dir)
    en_lines = read_lines(data_dir / "processed/test.en")
    vi_lines = read_lines(data_dir / "processed/test.vi")
    examples = []
    for idx in indices:
        if idx >= len(en_lines):
            continue
        en, vi = en_lines[idx], vi_lines[idx]
        entry = {"line_1based": idx + 1, "en": en, "vi": vi, "tokenizations": {}}
        for name, tok in tokenizers.items():
            en_ids = tok.encode(en, add_bos=False, add_eos=False)
            vi_ids = tok.encode(vi, add_bos=False, add_eos=False)
            en_raw_tokens = tok.tokenize(en)
            vi_raw_tokens = tok.tokenize(vi)
            if name == "word":
                en_disp = [f"{w}→<unk>" if i == UNK else w for w, i in zip(en_raw_tokens, en_ids)]
                vi_disp = [f"{w}→<unk>" if i == UNK else w for w, i in zip(vi_raw_tokens, vi_ids)]
            else:
                en_disp = en_raw_tokens
                vi_disp = vi_raw_tokens
            entry["tokenizations"][name] = {
                "en_tokens": en_disp,
                "en_len": len(en_ids),
                "en_unk": sum(1 for i in en_ids if i == UNK),
                "en_roundtrip": tok.decode(en_ids),
                "vi_tokens": vi_disp,
                "vi_len": len(vi_ids),
                "vi_unk": sum(1 for i in vi_ids if i == UNK),
                "vi_roundtrip": tok.decode(vi_ids),
            }
        examples.append(entry)
    return examples


def load_extrinsic_results(extrinsic_dir):
    """Optionally load official Transformer dev/test score JSONs for BPE, SPM, Word."""
    if extrinsic_dir is None:
        return None
    extrinsic_dir = Path(extrinsic_dir)
    if not extrinsic_dir.exists():
        return None
    found = {}
    for tok_name, prefixes in (
        ("bpe", ("transformer-42", "transformer_bpe-42")),
        ("spm", ("transformer_spm-42",)),
        ("word", ("transformer_word-42",)),
    ):
        tok_scores = {}
        for decoding, suffix in (("greedy", ""), ("beam4", "-beam4")):
            for split in ("dev", "test"):
                for prefix in prefixes:
                    for sub in (extrinsic_dir, extrinsic_dir / "runs", extrinsic_dir / "scores"):
                        candidate = sub / f"{prefix}{suffix}.{split}.json"
                        if candidate.is_file():
                            tok_scores[f"{decoding}_{split}"] = read_json(candidate)
                            break
                    if f"{decoding}_{split}" in tok_scores:
                        break
        if tok_scores:
            found[tok_name] = tok_scores
    return found or None


def plot_oov_and_fertility(report, out_path):
    """Plot OOV rates on Test (EN/VI) and subword fertility across the 3 tokenizers."""
    _configure_matplotlib()
    names = ["bpe", "spm", "word"]
    x = np.arange(len(names))
    width = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Panel A: Test OOV rate (%)
    en_oov = [report["tokenizers"][n]["splits"]["test"]["en"]["oov_rate_pct"] for n in names]
    vi_oov = [report["tokenizers"][n]["splits"]["test"]["vi"]["oov_rate_pct"] for n in names]
    b1 = ax1.bar(x - width / 2, en_oov, width, label="Test EN (tst2013)", color="#1f77b4", edgecolor="black", linewidth=0.6)
    b2 = ax1.bar(x + width / 2, vi_oov, width, label="Test VI (tst2013)", color="#ff7f0e", edgecolor="black", linewidth=0.6)
    ax1.set_title("Tỷ lệ từ ngoài từ vựng (OOV %) trên tập Test", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylabel("Tỷ lệ <unk> (%)", fontsize=10.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_LABELS[n] for n in names], fontsize=9.5)
    ax1.set_ylim(0, max(max(en_oov), max(vi_oov)) * 1.22 + 0.5)
    ax1.legend(frameon=True, fontsize=9.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        label = f"{h:.2f}%" if h >= 0.1 else f"{h:.4f}%"
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.12, label, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel B: Fertility (tokens / whitespace word) on Test
    en_fert = [report["tokenizers"][n]["splits"]["test"]["en"]["fertility"] for n in names]
    vi_fert = [report["tokenizers"][n]["splits"]["test"]["vi"]["fertility"] for n in names]
    b3 = ax2.bar(x - width / 2, en_fert, width, label="Test EN (tst2013)", color="#2ca02c", edgecolor="black", linewidth=0.6)
    b4 = ax2.bar(x + width / 2, vi_fert, width, label="Test VI (tst2013)", color="#9467bd", edgecolor="black", linewidth=0.6)
    ax2.axhline(1.0, color="#666666", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.set_title("Hệ số phân mảnh (Fertility = Token / Từ gốc)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_ylabel("Số token trung bình trên 1 từ", fontsize=10.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT_LABELS[n] for n in names], fontsize=9.5)
    ax2.set_ylim(0, max(max(en_fert), max(vi_fert)) * 1.22)
    ax2.legend(frameon=True, fontsize=9.5)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle("So sánh nội tại 3 Tokenizer (Cùng kích thước từ vựng 8.360 trên IWSLT'15 En–Vi)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"-> Đã tạo {out_path}")


def plot_length_and_word_sensitivity(report, length_samples, out_path):
    """Plot test sentence length distributions and Word-level vocab size vs OOV curve."""
    _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Panel A: Test EN token length distribution
    bins = np.linspace(0, 120, 31)
    for name in ("bpe", "spm", "word"):
        vals = length_samples[name]["en"]
        mean_val = report["tokenizers"][name]["splits"]["test"]["en"]["mean_len"]
        ax1.hist(
            vals,
            bins=bins,
            alpha=0.45,
            label=f"{LABELS[name]} (TB={mean_val:.1f})",
            color=COLORS[name],
            edgecolor=COLORS[name],
            linewidth=1.0,
        )
    ax1.set_title("Phân bố độ dài chuỗi token trên Test EN (tst2013)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Độ dài câu (số token)", fontsize=10.5)
    ax1.set_ylabel("Số lượng câu", fontsize=10.5)
    ax1.legend(frameon=True, fontsize=8.8)

    # Panel B: Word-level vocab size vs Test OOV rate
    sweep = report["word_vocab_sensitivity"]["sweep"]
    xs = [row["vocab_size"] / 1000.0 for row in sweep]
    en_y = [row["test_en_oov_pct"] for row in sweep]
    vi_y = [row["test_vi_oov_pct"] for row in sweep]
    ax2.plot(xs, en_y, marker="o", linewidth=2.2, color="#1f77b4", label="Word-level OOV — Test EN")
    ax2.plot(xs, vi_y, marker="s", linewidth=2.2, color="#ff7f0e", label="Word-level OOV — Test VI")

    bpe_en = report["tokenizers"]["bpe"]["splits"]["test"]["en"]["oov_rate_pct"]
    spm_en = report["tokenizers"]["spm"]["splits"]["test"]["en"]["oov_rate_pct"]
    ax2.axhline(bpe_en, color="#2ca02c", linestyle="--", linewidth=1.4, label=f"BPE 8.36k Test EN ({bpe_en:.4f}%)")
    ax2.axhline(spm_en, color="#9467bd", linestyle=":", linewidth=1.6, label=f"SPM 8.36k Test EN ({spm_en:.4f}%)")

    for x_v, y_v, row in zip(xs, en_y, sweep):
        ax2.annotate(f"{y_v:.2f}%", (x_v, y_v), textcoords="offset points", xytext=(10, 6), ha="left", fontsize=8.4)
    ax2.set_xlim(left=1.5, right=max(xs) + 5.5)
    ax2.set_ylim(bottom=-0.6, top=max(en_y) * 1.12)
    ax2.set_title("Đánh đổi Vocab Size vs OOV của Word-level", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlabel("Kích thước từ vựng (nghìn tokens)", fontsize=10.5)
    ax2.set_ylabel("Tỷ lệ OOV trên Test (%)", fontsize=10.5)
    ax2.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"-> Đã tạo {out_path}")


def plot_extrinsic_bleu(extrinsic, out_path):
    """Plot Transformer Greedy & Beam4 Test BLEU across BPE, SentencePiece, and Word-level."""
    _configure_matplotlib()
    names = [n for n in ("bpe", "spm", "word") if n in extrinsic]
    if not names:
        return
    x = np.arange(len(names))
    width = 0.34
    greedy = [extrinsic[n].get("greedy_test", {}).get("bleu", 0.0) for n in names]
    beam4 = [extrinsic[n].get("beam4_test", {}).get("bleu", 0.0) for n in names]

    plt.figure(figsize=(7.6, 4.6))
    b1 = plt.bar(x - width / 2, greedy, width, label="Greedy", color="#4c78a8", edgecolor="black", linewidth=0.6)
    b2 = plt.bar(x + width / 2, beam4, width, label="Beam Search (k=4, α=0,6)", color="#f58518", edgecolor="black", linewidth=0.6)
    plt.title("So sánh chất lượng dịch Transformer (Seed 42) theo Tokenizer — Test BLEU", fontsize=11.5, fontweight="bold", pad=12)
    plt.ylabel("Corpus SacreBLEU (tst2013)", fontsize=10.5)
    plt.xticks(x, [SHORT_LABELS[n] for n in names], fontsize=9.8)
    plt.ylim(0, max(max(greedy), max(beam4)) * 1.18 + 1.0)
    plt.legend(frameon=True, fontsize=9.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        if h > 0:
            plt.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"-> Đã tạo {out_path}")


def render_markdown_report(report):
    lines = [
        "# Phần mở rộng: So sánh Tokenizer BPE, SentencePiece và Mức từ (Word-level)",
        "",
        "Tất cả 3 tokenizer được học **chỉ trên tập `train` sạch** (`data/processed/train.{en,vi}`, 132.137 cặp câu, manifest SHA-256 "
        f"`{report['data_manifest_sha256'][:12]}...`), giữ nguyên quy tắc chuẩn hóa NFC + gộp khoảng trắng, bảo toàn dấu thanh tiếng Việt, "
        "chữ hoa/thường, dấu câu và HTML entities, cùng 4 token điều khiển cố định (`<pad>=0`, `<unk>=1`, `<bos>=2`, `<eos>=3`) và **cùng kích thước từ vựng 8.360 tokens** để bảo đảm mô hình Transformer có số tham số bằng nhau tuyệt đối (`9.818.280`).",
        "",
        "## 1. So sánh nội tại trên tập Test (`tst2013`, 1.268 cặp) và Dev (`tst2012`, 1.553 cặp)",
        "",
        "| Tokenizer | Vocab | OOV Dev EN/VI (%) | OOV Test EN/VI (%) | Fertility Test EN/VI | Độ dài TB Test EN/VI | Roundtrip khớp 100% Test EN/VI | Giữ lại Train (`≤128`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("bpe", "spm", "word"):
        t = report["tokenizers"][name]
        dev_en, dev_vi = t["splits"]["dev"]["en"], t["splits"]["dev"]["vi"]
        te_en, te_vi = t["splits"]["test"]["en"], t["splits"]["test"]["vi"]
        ret = t["train_length_retention"]
        lines.append(
            f"| {LABELS[name]} | {t['vocab_size']:,} | "
            f"{dev_en['oov_rate_pct']:.4f}% / {dev_vi['oov_rate_pct']:.4f}% | "
            f"{te_en['oov_rate_pct']:.4f}% / {te_vi['oov_rate_pct']:.4f}% | "
            f"{te_en['fertility']:.3f} / {te_vi['fertility']:.3f} | "
            f"{te_en['mean_len']:.2f} / {te_vi['mean_len']:.2f} | "
            f"{te_en['roundtrip_exact_pct']:.2f}% / {te_vi['roundtrip_exact_pct']:.2f}% | "
            f"{ret['kept_pct']:.2f}% ({ret['kept_pairs']:,}) |"
        )

    lines += [
        "",
        "## 2. Phân tích độ nhạy kích thước từ vựng của Word-level",
        "",
        f"Tổng số loại từ duy nhất trong `train.en + train.vi`: **{report['word_vocab_sensitivity']['total_unique_train_words']:,}** từ.",
        "",
        "| Mức giới hạn Vocab (Word-level) | Vocab thực tế | Tham số Transformer ước tính | OOV Dev EN/VI (%) | OOV Test EN/VI (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["word_vocab_sensitivity"]["sweep"]:
        lines.append(
            f"| {row['label']} | {row['vocab_size']:,} | {row['est_transformer_params']:,} | "
            f"{row['dev_en_oov_pct']:.2f}% / {row['dev_vi_oov_pct']:.2f}% | "
            f"{row['test_en_oov_pct']:.2f}% / {row['test_vi_oov_pct']:.2f}% |"
        )

    next_sec = 3
    if report.get("extrinsic_transformer"):
        lines += [
            "",
            f"## {next_sec}. So sánh chất lượng dịch đầu-cuối (Transformer thu gọn, Seed 42, `dev → freeze → test`)",
            "",
            "| Tokenizer | Vocab | Tham số | Dev BLEU (Greedy / Beam4) | Test BLEU (Greedy / Beam4) | Thiết bị |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for name in ("bpe", "spm", "word"):
            ext = report["extrinsic_transformer"].get(name)
            if not ext:
                continue
            gd = ext.get("greedy_dev", {}).get("bleu")
            bd = ext.get("beam4_dev", {}).get("bleu")
            gt = ext.get("greedy_test", {}).get("bleu")
            bt = ext.get("beam4_test", {}).get("bleu")
            ref_rec = ext.get("beam4_test") or ext.get("greedy_test") or {}
            params = ref_rec.get("parameters", 9818280)
            device = ref_rec.get("device", "N/A")
            fmt = lambda v: f"{v:.2f}" if isinstance(v, (int, float)) else "—"
            lines.append(
                f"| {LABELS[name]} | {report['tokenizers'][name]['vocab_size']:,} | {params:,} | "
                f"{fmt(gd)} / {fmt(bd)} | {fmt(gt)} / {fmt(bt)} | {device} |"
            )
        next_sec += 1

    lines += [
        "",
        f"## {next_sec}. Minh họa định tính cách tách từ trên tập Test (`tst2013`)",
        "",
    ]
    for ex in report["qualitative_examples"]:
        lines.append(f"### Câu test #{ex['line_1based']}")
        lines.append(f"- **EN gốc:** `{ex['en']}`")
        lines.append(f"- **VI gốc:** `{ex['vi']}`")
        for name in ("bpe", "spm", "word"):
            tok_info = ex["tokenizations"][name]
            en_preview = " ".join(tok_info["en_tokens"][:30]) + (" ..." if len(tok_info["en_tokens"]) > 30 else "")
            lines.append(
                f"- **{LABELS[name]}** (`EN len={tok_info['en_len']}, unk={tok_info['en_unk']}` | "
                f"`VI len={tok_info['vi_len']}, unk={tok_info['vi_unk']}`): `{en_preview}`"
            )
            if tok_info["en_unk"] > 0 or tok_info["vi_unk"] > 0:
                lines.append(f"  - *Roundtrip VI:* `{tok_info['vi_roundtrip']}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--bpe-dir", type=Path, default=None)
    parser.add_argument("--spm-dir", type=Path, default=None)
    parser.add_argument("--word-dir", type=Path, default=None)
    parser.add_argument("--max-train-len", type=int, default=128)
    parser.add_argument("--extrinsic-dir", type=Path, default=None, help="Optional dir with Transformer score JSONs")
    parser.add_argument("--report-json", type=Path, default=ROOT / "reports/tokenizer_comparison.json")
    parser.add_argument("--report-md", type=Path, default=ROOT / "reports/tokenizer_comparison.md")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "reports/figures")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    data_hash = verify_manifest(args.data_dir)
    dirs = {
        "bpe": args.bpe_dir or (args.data_dir / "bpe"),
        "spm": args.spm_dir or (args.data_dir / "spm"),
        "word": args.word_dir or (args.data_dir / "word"),
    }
    tokenizers = {name: load_tokenizer(path) for name, path in dirs.items()}

    report = {
        "schema_version": 1,
        "data_manifest_sha256": data_hash,
        "tokenizers": {},
        "tokenizer_metadata_sha256": {name: sha256(path / "metadata.json") for name, path in dirs.items()},
    }
    length_samples = {}
    for name, tok in tokenizers.items():
        stats, samples = evaluate_tokenizer_intrinsic(tok, args.data_dir, max_train_len=args.max_train_len)
        report["tokenizers"][name] = stats
        length_samples[name] = samples

    report["word_vocab_sensitivity"] = word_vocab_sensitivity(args.data_dir)
    report["qualitative_examples"] = qualitative_examples(tokenizers, args.data_dir)

    extrinsic = load_extrinsic_results(args.extrinsic_dir)
    if extrinsic:
        report["extrinsic_transformer"] = extrinsic

    write_json(args.report_json, report)
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text(render_markdown_report(report), encoding="utf-8", newline="\n")
    print(f"-> Đã lưu báo cáo JSON: {args.report_json}")
    print(f"-> Đã lưu báo cáo Markdown: {args.report_md}")

    if not args.no_plots:
        plot_oov_and_fertility(report, args.figures_dir / "tokenizer_oov_and_fertility.png")
        plot_length_and_word_sensitivity(report, length_samples, args.figures_dir / "tokenizer_length_distribution.png")
        if extrinsic:
            plot_extrinsic_bleu(extrinsic, args.figures_dir / "tokenizer_bleu_comparison.png")


if __name__ == "__main__":
    main()
