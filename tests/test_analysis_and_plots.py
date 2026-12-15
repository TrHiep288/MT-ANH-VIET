"""Kiểm thử cho script vẽ hình đọc từ JSON/history và phân tích lỗi 4 cấu hình."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.error_analysis import main as error_analysis_main
from src.data import read_json, write_json, write_lines

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def test_load_score_and_history_validate_real_files(tmp_path):
    pytest.importorskip("matplotlib")
    from scripts.plot_week4_figures import load_history, load_score
    with pytest.raises(FileNotFoundError):
        load_score(tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        load_history(tmp_path / "missing_hist.json")

    bad_score = tmp_path / "bad.json"
    write_json(bad_score, {"seed": 42})
    with pytest.raises(ValueError, match="bleu"):
        load_score(bad_score)

    good_score = tmp_path / "ok.json"
    write_json(good_score, {"bleu": 27.5})
    assert load_score(good_score) == pytest.approx(27.5)

    hist_path = tmp_path / "hist.json"
    write_json(hist_path, [{"epoch": 2, "dev_bleu": 15.0}, {"epoch": 1, "dev_bleu": 5.0}])
    loaded = load_history(hist_path)
    assert [row["epoch"] for row in loaded] == [1, 2]


def test_plot_scripts_read_dynamic_json_and_generate_pngs(tmp_path):
    pytest.importorskip("matplotlib")
    from scripts.plot_week4_figures import (
        plot_bleu_curve,
        plot_decoding_comparison,
        plot_loss_curves,
    )
    from scripts.plot_week5_figures import (
        plot_ablation_comparison,
        plot_beam_sweep,
        plot_seq2seq_vs_transformer_dev_bleu,
    )
    tr_hist = tmp_path / "tr_hist.json"
    seq_hist = tmp_path / "seq_hist.json"
    write_json(
        tr_hist,
        [
            {"epoch": 1, "train_loss": 5.0, "dev_loss": 4.2, "dev_bleu": 10.5},
            {"epoch": 2, "train_loss": 3.5, "dev_loss": 3.4, "dev_bleu": 21.25},
        ],
    )
    write_json(
        seq_hist,
        [
            {"epoch": 1, "train_loss": 4.0, "dev_loss": 3.3, "dev_bleu": 12.1},
            {"epoch": 2, "train_loss": 3.0, "dev_loss": 2.9, "dev_bleu": 18.4},
        ],
    )

    scores_dir = tmp_path / "scores"
    scores_dir.mkdir()
    score_values = {
        "transformer-42.test.json": 26.8,
        "transformer-42-beam4.test.json": 27.9,
        "transformer_h2-42.test.json": 26.5,
        "transformer_no_warmup-42.test.json": 2.1,
    }
    for name, bleu in score_values.items():
        write_json(scores_dir / name, {"bleu": bleu})

    seq_g = tmp_path / "seq_g.json"
    seq_b = tmp_path / "seq_b.json"
    write_json(seq_g, {"bleu": 21.28})
    write_json(seq_b, {"bleu": 23.00})

    plot_loss_curves(tr_hist, tmp_path / "loss.png")
    plot_bleu_curve(tr_hist, tmp_path / "bleu.png")
    plot_decoding_comparison(
        scores_dir / "transformer-42.test.json",
        scores_dir / "transformer-42-beam4.test.json",
        tmp_path / "dec.png",
        seq_greedy_path=seq_g,
        seq_beam_path=seq_b,
    )
    plot_ablation_comparison(scores_dir, tmp_path / "ablation.png")
    plot_seq2seq_vs_transformer_dev_bleu(seq_hist, tr_hist, tmp_path / "vs.png")

    sweep_seq = {}
    sweep_tr = {}
    for k, sb, tb in ((1, 19.36, 24.24), (2, 20.5, 25.1), (4, 20.92, 25.43), (6, 20.95, 25.40)):
        sp = tmp_path / f"seq_{k}.json"
        tp = tmp_path / f"tr_{k}.json"
        write_json(sp, {"bleu": sb})
        write_json(tp, {"bleu": tb})
        sweep_seq[k] = sp
        sweep_tr[k] = tp
    plot_beam_sweep({"Seq2seq BiLSTM + Bahdanau": sweep_seq, "Transformer thu gọn": sweep_tr}, tmp_path / "sweep.png")

    for name in ("loss.png", "bleu.png", "dec.png", "ablation.png", "vs.png", "sweep.png"):
        assert (tmp_path / name).stat().st_size > 0


def test_strip_eos_attention_drops_eos_without_renormalizing():
    pytest.importorskip("matplotlib")
    from scripts.plot_week5_figures import strip_eos_attention
    src = ["And", "I", "was", "scared", ".", "<eos>"]
    tgt = ["Và", "tôi", "sợ", ".", "<eos>"]
    mat = np.array(
        [
            [0.60, 0.20, 0.10, 0.05, 0.02, 0.03],
            [0.10, 0.50, 0.20, 0.05, 0.05, 0.10],
            [0.01, 0.01, 0.38, 0.58, 0.01, 0.01],
            [0.05, 0.05, 0.05, 0.05, 0.50, 0.30],
            [0.01, 0.02, 0.01, 0.01, 0.25, 0.70],
        ],
        dtype=np.float32,
    )
    s_out, t_out, m_out = strip_eos_attention(src, tgt, mat)
    assert s_out == ["And", "I", "was", "scared", "."]
    assert t_out == ["Và", "tôi", "sợ", "."]
    assert m_out.shape == (4, 5)
    assert float(m_out[3].sum()) == pytest.approx(0.70)


def test_error_analysis_supports_four_systems_and_length_plot(tmp_path, monkeypatch):
    from src.data import prepare, sha256
    from src.tokenizer import train_bpe

    data = tmp_path / "data"
    train_pairs = [
        ("short house is blue .", "ngôi nhà xanh ."),
        ("medium sentence with words in english for testing translation .", "câu trung bình nhiều từ tiếng Việt hơn ."),
    ]
    test_pairs = [
        ("one two three four five .", "một hai ba bốn năm ."),
        (" ".join(["word"] * 12) + " .", "câu mười hai từ ."),
        (" ".join(["word"] * 22) + " .", "câu hai mươi hai từ ."),
        (" ".join(["word"] * 32) + " .", "câu ba mươi hai từ ."),
        (" ".join(["word"] * 42) + " .", "câu bốn mươi hai từ ."),
    ]
    for stem, pairs in (("train", train_pairs), ("tst2012", train_pairs[:1]), ("tst2013", test_pairs)):
        for i, lang in enumerate(("en", "vi")):
            write_lines(data / "raw" / f"{stem}.{lang}", [p[i] for p in pairs])
    from src.data import sha256
    cfg = {
        "splits": {"train": "train", "dev": "tst2012", "test": "tst2013"},
        "expected_pairs": {"train": 2, "dev": 1, "test": 5},
        "sha256": {p.name: sha256(p) for p in (data / "raw").iterdir()},
    }
    prepare(data, tmp_path / "stats.json", cfg)
    train_bpe(data, merges=10)

    seq_g = tmp_path / "seq_g.txt"
    seq_b = tmp_path / "seq_b.txt"
    tr_g = tmp_path / "tr_g.txt"
    tr_b = tmp_path / "tr_b.txt"
    refs = [p[1] for p in test_pairs]
    for p in (seq_g, seq_b, tr_g, tr_b):
        write_lines(p, refs)

    out_json = tmp_path / "error_stats.json"
    out_md = tmp_path / "error_report.md"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "error_analysis.py",
            "--data-dir", str(data),
            "--seq2seq-hyp", str(seq_g),
            "--seq2seq-beam-hyp", str(seq_b),
            "--greedy-hyp", str(tr_g),
            "--beam-hyp", str(tr_b),
            "--sample-mode", "stratified",
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ],
    )
    error_analysis_main()

    import json
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert set(payload["overall"].keys()) == {
        "Seq2seq LSTM + Attention",
        "Seq2seq (Beam k=4)",
        "Transformer (Greedy)",
        "Transformer (Beam k=4)",
    }
    assert len(payload["examples_20"]) == 5
    md_text = out_md.read_text(encoding="utf-8")
    assert "Seq2seq Beam4" in md_text

    pytest.importorskip("matplotlib")
    from scripts.plot_week5_figures import plot_length_bleu

    plot_length_bleu(out_json, tmp_path / "length_4bar.png")
    assert (tmp_path / "length_4bar.png").stat().st_size > 0


def test_run_stage3_preflight_and_bundle_helpers(tmp_path):
    import zipfile
    from scripts.run_stage3_eval import (
        ROOT,
        create_bundle_zip,
        preflight_check,
        resolve_device,
        resolve_seq2seq_train_seconds,
    )

    assert resolve_device("cpu") == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            resolve_device("cuda")

    fake_data = tmp_path / "data"
    fake_data.mkdir()
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        preflight_check(fake_data, tmp_path / "best.pt", tmp_path / "tr.pt")

    seq_rep = tmp_path / "seq_rep"
    seq_rep.mkdir()
    write_json(seq_rep / "run.json", {"train_seconds_total": 12345.6})
    assert resolve_seq2seq_train_seconds(seq_rep, tmp_path / "missing") == pytest.approx(12345.6)

    # Kiểm tra đóng gói zip bỏ qua file .pt nếu có mặt cùng thư mục báo cáo
    fake_bundle = tmp_path / "bundle.zip"
    (seq_rep / "should_ignore.pt").write_bytes(b"weights")
    (seq_rep / "test_score.json").write_text('{"bleu": 21.28}', encoding="utf-8")
    tr_rep = ROOT / "reports/transformer_seed42"
    res_dir = ROOT / "results"
    if tr_rep.is_dir() and res_dir.is_dir():
        create_bundle_zip(fake_bundle, ROOT / "reports/seq2seq_b16_seed42", tr_rep, res_dir)
        with zipfile.ZipFile(fake_bundle) as zf:
            names = zf.namelist()
            assert any(name.endswith("test_score.json") for name in names)
            assert not any(name.endswith(".pt") for name in names)


def test_stage3_transformer_uses_distinct_staging_dirs(tmp_path, monkeypatch):
    from scripts import run_stage3_eval as stage3

    commands = []
    copies = []
    monkeypatch.setattr(stage3, "_run_cmd", commands.append)
    monkeypatch.setattr(stage3.shutil, "copy2", lambda source, target: copies.append((source, target)))

    work_dir = tmp_path / "work"
    for spec in stage3.TRANSFORMER_SPECS:
        stage3.run_transformer_eval(
            spec,
            python_exe=sys.executable,
            data_dir=tmp_path / "data",
            checkpoint=tmp_path / f"{spec.run_stem}-epoch21-42.pt",
            results_dir=tmp_path / "results",
            reports_dir=tmp_path / "reports",
            work_dir=work_dir,
            batch_size=32,
            device="cpu",
            seed=42,
        )

    staging_paths = [Path(cmd[cmd.index("--results-dir") + 1]) for cmd in commands]
    assert len(staging_paths) == len(set(staging_paths)) == len(stage3.TRANSFORMER_SPECS)
    assert {path.name for path in staging_paths} == {
        "transformer_greedy",
        "transformer_beam4",
        "transformer_beam2",
        "transformer_beam6",
        "transformer_h2_greedy",
        "transformer_no_warmup_greedy",
    }
    assert all(path.is_dir() and path.parent == work_dir for path in staging_paths)
    score_dir = tmp_path / "reports/scores"
    assert {target.name for _, target in copies if target.parent == score_dir} == {
        "transformer-42.dev.json",
        "transformer-42.test.json",
        "transformer-42-beam2.dev.json",
        "transformer-42-beam4.dev.json",
        "transformer-42-beam4.test.json",
        "transformer-42-beam6.dev.json",
        "transformer_h2-42.dev.json",
        "transformer_h2-42.test.json",
        "transformer_no_warmup-42.dev.json",
        "transformer_no_warmup-42.test.json",
    }


def test_plot_attention_sample_handles_missing_data_gracefully(tmp_path):
    pytest.importorskip("matplotlib")
    from scripts.plot_week5_figures import plot_attention_sample

    missing_ckpt = tmp_path / "missing.pt"
    missing_data = tmp_path / "no_data"
    cfg = tmp_path / "cfg.json"
    write_json(cfg, {"d_model": 32})

    # Không crash khi thiếu checkpoint hoặc thiếu thư mục data/bpe
    plot_attention_sample(missing_ckpt, cfg, missing_data, tmp_path / "out1.png", device="cpu")
    dummy_ckpt = tmp_path / "dummy.pt"
    dummy_ckpt.write_bytes(b"placeholder")
    plot_attention_sample(dummy_ckpt, cfg, missing_data, tmp_path / "out2.png", device="cpu")


def test_error_analysis_missing_cli_path_raises(tmp_path):
    from scripts.error_analysis import _resolve_optional_path

    fallback = tmp_path / "fallback.txt"
    fallback.write_text("ok\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        _resolve_optional_path(tmp_path / "missing.txt", fallback)
    assert _resolve_optional_path(None, fallback) == fallback
