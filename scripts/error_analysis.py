"""Phân tích lỗi (Error Analysis) và đánh giá BLEU theo độ dài câu nguồn trên tập Test (tst2013).

Tuân thủ kế hoạch đề tài 8 (Tuần 5):
- Tính SacreBLEU theo từng nhóm độ dài câu nguồn (Ngắn / Trung bình / Dài và chi tiết 5 nhóm).
- Trích xuất 20 câu mẫu đại diện theo độ dài nguồn để đối chiếu bản dịch giữa Greedy vs Beam Search (k=4)
  và sẵn sàng gắn thêm kết quả Seq2seq LSTM của Hoàng khi có.
- Xuất số liệu JSON (`reports/error_analysis_stats.json`) và báo cáo Markdown (`reports/error_analysis.md`).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sacrebleu.metrics import BLEU
from src.data import ROOT, read_lines
from src.tokenizer import SharedTokenizer


def compute_corpus_bleu(hyps: List[str], refs: List[str]) -> Dict[str, float]:
    """Tính SacreBLEU đúng cấu hình chuẩn của src.evaluate."""
    metric = BLEU(tokenize="13a", lowercase=False, smooth_method="exp", effective_order=False)
    res = metric.corpus_score(hyps, [refs])
    return {
        "bleu": round(res.score, 2),
        "bp": round(res.bp, 4),
        "hyp_tokens": res.sys_len,
        "ref_tokens": res.ref_len,
        "count": len(hyps),
    }


def compute_sentence_bleu(hyp: str, ref: str) -> float:
    """Tính sentence-level SacreBLEU để xếp hạng mức cải thiện hoặc lỗi từng câu."""
    metric = BLEU(tokenize="13a", lowercase=False, smooth_method="exp", effective_order=True)
    return metric.sentence_score(hyp, [ref]).score


def analyze_length_buckets(
    src_lines: List[str],
    ref_lines: List[str],
    models: Dict[str, List[str]],
    buckets: List[Tuple[str, int, int]],
) -> List[Dict]:
    """Tính BLEU theo các khoảng độ dài (tính theo số token trên câu nguồn đã chuẩn hóa)."""
    src_lens = [len(s.split()) for s in src_lines]
    results = []
    for label, lo, hi in buckets:
        indices = [i for i, l in enumerate(src_lens) if lo <= l <= hi]
        if not indices:
            continue
        sub_refs = [ref_lines[i] for i in indices]
        row = {"bucket": label, "min_len": lo, "max_len": hi, "count": len(indices), "models": {}}
        for name, hyps in models.items():
            sub_hyps = [hyps[i] for i in indices]
            row["models"][name] = compute_corpus_bleu(sub_hyps, sub_refs)
        results.append(row)
    return results


def select_20_examples(
    src_lines: List[str],
    ref_lines: List[str],
    ids: List[str],
    greedy_hyps: List[str],
    beam_hyps: List[str],
    seq2seq_hyps: Optional[List[str]] = None,
) -> List[Dict]:
    """Chọn đúng 20 câu đại diện theo độ dài nguồn và các dạng lỗi / cải thiện điển hình."""
    scored = []
    for idx, (src, ref, line_id, g, b) in enumerate(zip(src_lines, ref_lines, ids, greedy_hyps, beam_hyps)):
        src_len = len(src.split())
        g_bleu = compute_sentence_bleu(g, ref)
        b_bleu = compute_sentence_bleu(b, ref)
        item = {
            "test_index": idx + 1,
            "raw_id": line_id,
            "src_len": src_len,
            "src": src,
            "ref": ref,
            "greedy": g,
            "beam4": b,
            "greedy_sbleu": round(g_bleu, 2),
            "beam4_sbleu": round(b_bleu, 2),
            "beam_gain": round(b_bleu - g_bleu, 2),
        }
        if seq2seq_hyps is not None:
            s_hyp = seq2seq_hyps[idx]
            item["seq2seq"] = s_hyp
            item["seq2seq_sbleu"] = round(compute_sentence_bleu(s_hyp, ref), 2)
        scored.append(item)

    chosen_indices = set()
    selected: List[Dict] = []

    def add_items(candidates: List[Dict], category: str, limit: int):
        added = 0
        for item in candidates:
            if item["test_index"] in chosen_indices:
                continue
            chosen_indices.add(item["test_index"])
            entry = dict(item)
            entry["category"] = category
            selected.append(entry)
            added += 1
            if added >= limit:
                break

    # 1. 4 câu ngắn (<15 từ): 2 câu dịch tốt, 2 câu còn hạn chế/lỗi
    short_items = [x for x in scored if 5 <= x["src_len"] < 15]
    add_items(sorted(short_items, key=lambda x: -x["beam4_sbleu"]), "Ngắn (<15 từ) — Dịch tốt", 2)
    add_items(sorted(short_items, key=lambda x: x["beam4_sbleu"]), "Ngắn (<15 từ) — Lỗi/khó", 2)

    # 2. 6 câu trung bình (15–30 từ): 2 tốt, 2 Beam4 cải thiện rõ rệt, 2 còn lỗi
    med_items = [x for x in scored if 15 <= x["src_len"] <= 30]
    add_items(sorted(med_items, key=lambda x: -x["beam_gain"]), "Trung bình (15–30 từ) — Beam4 sửa lỗi Greedy", 3)
    add_items(sorted(med_items, key=lambda x: -x["beam4_sbleu"]), "Trung bình (15–30 từ) — Dịch tốt", 1)
    add_items(sorted(med_items, key=lambda x: x["beam4_sbleu"]), "Trung bình (15–30 từ) — Còn lỗi", 2)

    # 3. 6 câu dài (>30 từ): 2 tốt, 2 Beam4 cải thiện, 2 còn lỗi
    long_items = [x for x in scored if x["src_len"] > 30]
    add_items(sorted(long_items, key=lambda x: -x["beam_gain"]), "Dài (>30 từ) — Beam4 cải thiện rõ", 2)
    add_items(sorted(long_items, key=lambda x: -x["beam4_sbleu"]), "Dài (>30 từ) — Giữ ngữ cảnh tốt", 2)
    add_items(sorted(long_items, key=lambda x: x["beam4_sbleu"]), "Dài (>30 từ) — Mất thông tin / sai nghĩa", 2)

    # 4. 4 câu có từ hiếm/tách nhiều subword BPE hoặc sai biệt rõ giữa Greedy và Beam4
    bpe_tok = SharedTokenizer(ROOT / "data/bpe")
    bpe_heavy = [
        x for x in scored
        if 10 <= x["src_len"] <= 35 and any(t.endswith("@@") for t in bpe_tok.bpe.process_line(x["src"]).split())
    ]
    add_items(sorted(bpe_heavy, key=lambda x: x["beam4_sbleu"]), "Từ hiếm / Subword BPE — Thử thách ngữ nghĩa", 2)
    add_items(sorted(bpe_heavy, key=lambda x: -x["beam_gain"]), "Từ hiếm / Subword BPE — Beam4 cải thiện", 2)

    # Đảm bảo đủ đúng 20 câu nếu thiếu
    if len(selected) < 20:
        add_items(scored, "Mẫu bổ sung", 20 - len(selected))

    return selected[:20]


def main():
    parser = argparse.ArgumentParser(description="Phân tích lỗi và BLEU theo độ dài câu cho Tuần 5")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--greedy-hyp", type=Path, default=ROOT / "results/transformer-42.test.txt")
    parser.add_argument("--beam-hyp", type=Path, default=ROOT / "results/transformer-42-beam4.test.txt")
    parser.add_argument("--seq2seq-hyp", type=Path, default=ROOT / "reports/seq2seq_b16_seed42/test_predictions.txt", help="Đường dẫn kết quả test của Hoàng")
    parser.add_argument("--out-json", type=Path, default=ROOT / "reports/error_analysis_stats.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "reports/error_analysis.md")
    args = parser.parse_args()

    src_lines = read_lines(args.data_dir / "processed/test.en")
    ref_lines = read_lines(args.data_dir / "references/test.vi")
    ids = read_lines(args.data_dir / "processed/test.ids")
    greedy_hyps = read_lines(args.greedy_hyp)
    beam_hyps = read_lines(args.beam_hyp)

    models: Dict[str, List[str]] = {
        "Transformer (Greedy)": greedy_hyps,
        "Transformer (Beam k=4)": beam_hyps,
    }
    seq2seq_hyps = None
    if args.seq2seq_hyp and args.seq2seq_hyp.exists():
        seq2seq_hyps = read_lines(args.seq2seq_hyp)
        models["Seq2seq LSTM + Attention"] = seq2seq_hyps

    overall = {name: compute_corpus_bleu(hyps, ref_lines) for name, hyps in models.items()}

    buckets_3 = [
        ("Ngắn (<15 từ)", 1, 14),
        ("Trung bình (15–30 từ)", 15, 30),
        ("Dài (>30 từ)", 31, 9999),
    ]
    buckets_5 = [
        ("1–10 từ", 1, 10),
        ("11–20 từ", 11, 20),
        ("21–30 từ", 21, 30),
        ("31–40 từ", 31, 40),
        (">40 từ", 41, 9999),
    ]

    tier3_stats = analyze_length_buckets(src_lines, ref_lines, models, buckets_3)
    tier5_stats = analyze_length_buckets(src_lines, ref_lines, models, buckets_5)
    examples_20 = select_20_examples(src_lines, ref_lines, ids, greedy_hyps, beam_hyps, seq2seq_hyps)

    stats_payload = {
        "split": "test (tst2013)",
        "total_sentences": len(src_lines),
        "overall": overall,
        "by_length_3tier": tier3_stats,
        "by_length_5tier": tier5_stats,
        "examples_20": examples_20,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(stats_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Sinh báo cáo Markdown chi tiết
    md: List[str] = [
        "# Phân tích lỗi & Đánh giá theo độ dài câu — Tập Test (tst2013)",
        "",
        f"Tổng số câu kiểm thử: **{len(src_lines)}** câu (`data/processed/test.en` vs `data/references/test.vi`).",
        "",
        "## 1. Tổng quan SacreBLEU trên toàn tập Test",
        "",
        "| Mô hình / Giải mã | SacreBLEU | Brevity Penalty (BP) | Số token dịch / tham chiếu |",
        "|---|---:|---:|---:|",
    ]
    for name, st in overall.items():
        md.append(f"| {name} | **{st['bleu']:.2f}** | {st['bp']:.4f} | {st['hyp_tokens']:,} / {st['ref_tokens']:,} |")

    has_seq2seq = seq2seq_hyps is not None
    md += [
        "",
        "## 2. Phân tích BLEU theo 3 nhóm độ dài câu nguồn",
        "",
        "| Nhóm độ dài | Số câu | " + ("Seq2seq LSTM | " if has_seq2seq else "") + "Transformer Greedy | Transformer Beam4 | Chênh lệch (Beam4 - " + ("Seq2seq)" if has_seq2seq else "Greedy)"),
        "|---|---:|" + ("---:|" if has_seq2seq else "") + "---:|---:|---:|",
    ]
    for row in tier3_stats:
        g_b = row["models"]["Transformer (Greedy)"]["bleu"]
        b_b = row["models"]["Transformer (Beam k=4)"]["bleu"]
        if has_seq2seq:
            s_b = row["models"]["Seq2seq LSTM + Attention"]["bleu"]
            md.append(f"| {row['bucket']} | {row['count']} | {s_b:.2f} | {g_b:.2f} | **{b_b:.2f}** | {b_b - s_b:+.2f} |")
        else:
            md.append(f"| {row['bucket']} | {row['count']} | {g_b:.2f} | **{b_b:.2f}** | {b_b - g_b:+.2f} |")

    md += [
        "",
        "## 3. Phân tích chi tiết theo 5 khoảng độ dài câu nguồn",
        "",
        "| Khoảng độ dài | Số câu | " + ("Seq2seq LSTM | " if has_seq2seq else "") + "Transformer Greedy | Transformer Beam4 | Chênh lệch (Beam4 - " + ("Seq2seq)" if has_seq2seq else "Greedy)"),
        "|---|---:|" + ("---:|" if has_seq2seq else "") + "---:|---:|---:|",
    ]
    for row in tier5_stats:
        g_b = row["models"]["Transformer (Greedy)"]["bleu"]
        b_b = row["models"]["Transformer (Beam k=4)"]["bleu"]
        if has_seq2seq:
            s_b = row["models"]["Seq2seq LSTM + Attention"]["bleu"]
            md.append(f"| {row['bucket']} | {row['count']} | {s_b:.2f} | {g_b:.2f} | **{b_b:.2f}** | {b_b - s_b:+.2f} |")
        else:
            md.append(f"| {row['bucket']} | {row['count']} | {g_b:.2f} | **{b_b:.2f}** | {b_b - g_b:+.2f} |")

    md += [
        "",
        "## 4. Phân tích định tính 20 câu mẫu đại diện theo độ dài nguồn",
        "",
        "> Các câu dưới đây được chọn từ tập Test (`tst2013`) theo 3 mức độ dài và các tình huống cải thiện/lỗi tiêu biểu để phục vụ mục **Error Analysis** trong báo cáo ACL.",
        "",
    ]

    for idx, ex in enumerate(examples_20, 1):
        md += [
            f"### Mẫu {idx:02d} — {ex['category']} (Dòng gốc #{ex['raw_id']}, {ex['src_len']} từ)",
            f"- **Nguồn (EN):** {ex['src']}",
            f"- **Tham chiếu (Ref):** {ex['ref']}",
            f"- **Transformer Greedy** *(sBLEU: {ex['greedy_sbleu']:.2f})*: {ex['greedy']}",
            f"- **Transformer Beam4** *(sBLEU: {ex['beam4_sbleu']:.2f}, {ex['beam_gain']:+.2f})*: {ex['beam4']}",
        ]
        if "seq2seq" in ex:
            md.append(f"- **Seq2seq LSTM** *(sBLEU: {ex['seq2seq_sbleu']:.2f})*: {ex['seq2seq']}")
        md.append("")

    args.out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"Đã xuất báo cáo phân tích lỗi: {args.out_md}")
    print(f"Đã xuất số liệu JSON: {args.out_json}")


if __name__ == "__main__":
    main()
