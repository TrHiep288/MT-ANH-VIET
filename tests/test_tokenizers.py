"""Unit tests for BPE, SentencePiece, and Word-level tokenizer comparison extension."""
import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import prepare, read_json, sha256, write_json, write_lines
from src.evaluate import freeze, score
from src.tokenizer import (
    BOS,
    EOS,
    PAD,
    UNK,
    SentencePieceTokenizer,
    SharedTokenizer,
    WordTokenizer,
    load_tokenizer,
    train_bpe,
    train_sentencepiece,
    train_word_tokenizer,
)


@pytest.fixture
def prepared_corpus(tmp_path):
    data = tmp_path / "data"
    pairs = {
        "train": [
            ("a little house is blue .", "một ngôi nhà màu xanh ."),
            ("the house is very blue .", "ngôi nhà rất xanh ."),
            ("this small cat likes warm milk .", "con mèo nhỏ này thích sữa ấm ."),
            ("that big dog runs fast .", "con chó to kia chạy nhanh ."),
            ("climate change affects our planet .", "biến đổi khí hậu ảnh hưởng hành tinh ."),
            ("science helps us understand nature .", "khoa học giúp chúng ta hiểu tự nhiên ."),
        ],
        "tst2012": [
            ("the small house is warm .", "ngôi nhà nhỏ ấm áp ."),
            ("unseenword123 runs fast .", "từlạ123 chạy nhanh ."),
        ],
        "tst2013": [
            ("a blue cat likes science .", "một con mèo xanh thích khoa học ."),
            ("completelyunknownword .", "từhoàntoànmới ."),
        ],
    }
    for stem, rows in pairs.items():
        for i, lang in enumerate(("en", "vi")):
            write_lines(data / "raw" / f"{stem}.{lang}", [r[i] for r in rows])
    config = {
        "splits": {"train": "train", "dev": "tst2012", "test": "tst2013"},
        "expected_pairs": {"train": len(pairs["train"]), "dev": 2, "test": 2},
        "sha256": {p.name: sha256(p) for p in (data / "raw").iterdir()},
    }
    prepare(data, tmp_path / "stats.json", config)
    return data, config


def test_word_tokenizer_train_only_roundtrip_and_oov(prepared_corpus, tmp_path):
    data, config = prepared_corpus
    meta = train_word_tokenizer(data, vocab_size=24, min_frequency=1)
    assert meta["tokenizer_type"] == "word"
    assert meta["vocab_size"] <= 24

    before_hash = sha256(data / "word/vocab.json")
    for stem in ("tst2012", "tst2013"):
        for lang in ("en", "vi"):
            path = data / "raw" / f"{stem}.{lang}"
            write_lines(path, ["COMPLETELY NEW HELDOUT Ω Ж", "SECOND LINE Δ"])
            config["sha256"][path.name] = sha256(path)
    prepare(data, tmp_path / "stats2.json", config)
    train_word_tokenizer(data, vocab_size=24, min_frequency=1)
    assert sha256(data / "word/vocab.json") == before_hash

    tok = load_tokenizer(data / "word")
    assert isinstance(tok, WordTokenizer)
    ids = tok.encode("house <bos> completelyunseen", add_bos=True, add_eos=True)
    assert ids[0] == BOS and ids[-1] == EOS
    assert ids[2] == UNK  # literal <bos> mapped to UNK
    assert ids[3] == UNK  # OOV word mapped to UNK
    assert tok.decode(ids + [PAD, 999999]) == "house <unk> <unk>"
    with pytest.raises(ValueError, match="outside"):
        tok.decode([-1])


def test_sentencepiece_train_only_roundtrip_and_checksum(prepared_corpus, tmp_path):
    pytest.importorskip("sentencepiece")
    data, config = prepared_corpus
    meta = train_sentencepiece(data, vocab_size=80, model_type="unigram")
    assert meta["tokenizer_type"] == "sentencepiece"
    assert meta["special_ids"] == {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}

    before = {name: sha256(data / "spm" / name) for name in ("spm.model", "vocab.json")}
    for stem in ("tst2012", "tst2013"):
        for lang in ("en", "vi"):
            path = data / "raw" / f"{stem}.{lang}"
            write_lines(path, ["COMPLETELY NEW HELDOUT Ω Ж", "SECOND LINE Δ"])
            config["sha256"][path.name] = sha256(path)
    prepare(data, tmp_path / "stats2.json", config)
    train_sentencepiece(data, vocab_size=80, model_type="unigram")
    assert {name: sha256(data / "spm" / name) for name in before} == before

    tok = load_tokenizer(data / "spm")
    assert isinstance(tok, SentencePieceTokenizer)
    text = "một ngôi nhà màu xanh ."
    ids = tok.encode(text, add_bos=True, add_eos=True)
    assert ids[0] == BOS and ids[-1] == EOS
    assert tok.decode(ids + [PAD, 999999]) == text
    assert tok.decode([BOS, EOS]) == ""
    with pytest.raises(ValueError, match="outside"):
        tok.decode([-1])

    # Tampering with vocab.json must be rejected
    (data / "spm/vocab.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        SentencePieceTokenizer(data / "spm")


def test_dataset_and_evaluate_support_multiple_tokenizers(prepared_corpus, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("sentencepiece")
    from src.dataset import TranslationDataset, collate_batch

    data, _ = prepared_corpus
    train_bpe(data, merges=10)
    train_sentencepiece(data, vocab_size=80, model_type="unigram")
    train_word_tokenizer(data, vocab_size=32, min_frequency=1)

    for folder, expected_cls in (("bpe", SharedTokenizer), ("spm", SentencePieceTokenizer), ("word", WordTokenizer)):
        tok_dir = data / folder
        ds = TranslationDataset(data, "train", tokenizer_dir=tok_dir)
        assert isinstance(ds.tokenizer, expected_cls)
        batch = collate_batch([ds[0], ds[1]])
        assert batch["tgt_in"][:, 0].tolist() == [BOS, BOS]
        assert batch["src_padding_mask"].equal(batch["src"].eq(PAD))

    # Cross-tokenizer selection mismatch must be rejected by src.evaluate
    ckpt = tmp_path / "fake.pt"
    ckpt.write_bytes(b"synthetic")
    cfg = tmp_path / "cfg.json"
    write_json(cfg, {"model": "transformer"})
    dev_hyp = tmp_path / "dev.txt"
    test_hyp = tmp_path / "test.txt"
    dev_hyp.write_bytes((data / "references/dev.vi").read_bytes())
    test_hyp.write_bytes((data / "references/test.vi").read_bytes())

    dev_out = tmp_path / "spm.dev.json"
    score(argparse.Namespace(
        data_dir=data, tokenizer_dir=data / "spm", split="dev", hyp=dev_hyp, hyp_format="text",
        model="transformer", seed=42, checkpoint=ckpt, config=cfg, decoding="greedy",
        selection=None, parameters=100, train_seconds=1.0, decode_seconds=1.0,
        device="cpu", output=dev_out,
    ))
    sel_out = tmp_path / "spm.selection.json"
    freeze([dev_out], sel_out)

    # Valid test scoring with matching SPM tokenizer succeeds
    test_out = tmp_path / "spm.test.json"
    res = score(argparse.Namespace(
        data_dir=data, tokenizer_dir=data / "spm", split="test", hyp=test_hyp, hyp_format="text",
        model="transformer", seed=42, checkpoint=ckpt, config=cfg, decoding="greedy",
        selection=sel_out, parameters=100, train_seconds=1.0, decode_seconds=1.0,
        device="cpu", output=test_out,
    ))
    assert res["tokenizer_metadata_sha256"] == sha256(data / "spm/metadata.json")

    # Scoring test with Word tokenizer against SPM selection must fail
    with pytest.raises(ValueError, match="tokenizer_metadata_sha256"):
        score(argparse.Namespace(
            data_dir=data, tokenizer_dir=data / "word", split="test", hyp=test_hyp, hyp_format="text",
            model="transformer", seed=42, checkpoint=ckpt, config=cfg, decoding="greedy",
            selection=sel_out, parameters=100, train_seconds=1.0, decode_seconds=1.0,
            device="cpu", output=tmp_path / "mismatch.test.json",
        ))


@pytest.mark.parametrize("tok_folder", ["spm", "word"])
def test_transformer_train_and_eval_smoke_with_custom_tokenizer(prepared_corpus, tmp_path, tok_folder):
    pytest.importorskip("torch")
    if tok_folder == "spm":
        pytest.importorskip("sentencepiece")
    from scripts.evaluate_model import main as eval_main
    from src.train_transformer import main as train_main

    data, _ = prepared_corpus
    if tok_folder == "spm":
        train_sentencepiece(data, vocab_size=80, model_type="unigram")
    else:
        train_word_tokenizer(data, vocab_size=32, min_frequency=1)

    cfg = {
        "model": "transformer",
        "tokenizer": tok_folder,
        "d_model": 32,
        "nhead": 2,
        "num_encoder_layers": 1,
        "num_decoder_layers": 1,
        "dim_feedforward": 64,
        "dropout": 0.0,
        "share_embeddings": True,
        "lr": 0.0005,
        "warmup_steps": 10,
        "batch_size": 2,
        "gradient_accumulation_steps": 1,
        "max_train_len": 64,
        "label_smoothing": 0.0,
        "max_epochs": 1,
        "patience": 2,
        "max_len": 12,
        "decoding": "greedy",
    }
    cfg_path = tmp_path / f"transformer_{tok_folder}.json"
    write_json(cfg_path, cfg)

    ckpt_dir = tmp_path / "ckpts"
    train_res_dir = tmp_path / "train_res"
    eval_res_dir = tmp_path / "eval_res"

    train_main([
        "--config", str(cfg_path),
        "--seed", "42",
        "--data-dir", str(data),
        "--tokenizer-dir", str(data / tok_folder),
        "--epochs", "1",
        "--device", "cpu",
        "--max-steps-per-epoch", "2",
        "--checkpoint-dir", str(ckpt_dir),
        "--results-dir", str(train_res_dir),
    ])
    ckpt_path = ckpt_dir / f"transformer_{tok_folder}-42.pt"
    assert ckpt_path.is_file()

    eval_main([
        "--checkpoint", str(ckpt_path),
        "--config", str(cfg_path),
        "--seed", "42",
        "--data-dir", str(data),
        "--tokenizer-dir", str(data / tok_folder),
        "--results-dir", str(eval_res_dir),
        "--device", "cpu",
        "--no-amp",
    ])
    test_score = read_json(eval_res_dir / f"runs/transformer_{tok_folder}-42.test.json")
    assert test_score["tokenizer_metadata_sha256"] == sha256(data / tok_folder / "metadata.json")
    assert test_score["selection_sha256"] is not None

    # Evaluating a checkpoint with a different tokenizer directory must be rejected
    other_folder = "word" if tok_folder == "spm" else "spm"
    if other_folder == "spm":
        train_sentencepiece(data, vocab_size=80, model_type="unigram")
    else:
        train_word_tokenizer(data, vocab_size=32, min_frequency=1)
    with pytest.raises(ValueError, match="Tokenizer không khớp"):
        eval_main([
            "--checkpoint", str(ckpt_path),
            "--config", str(cfg_path),
            "--seed", "42",
            "--data-dir", str(data),
            "--tokenizer-dir", str(data / other_folder),
            "--results-dir", str(tmp_path / "wrong_tok_eval"),
            "--device", "cpu",
            "--no-amp",
        ])


def test_compare_tokenizers_script_on_fixture(prepared_corpus, tmp_path):
    pytest.importorskip("sentencepiece")
    from scripts.compare_tokenizers import main as compare_main

    data, _ = prepared_corpus
    train_bpe(data, merges=10)
    train_sentencepiece(data, vocab_size=80, model_type="unigram")
    train_word_tokenizer(data, vocab_size=20, min_frequency=1)

    report_json = tmp_path / "cmp.json"
    report_md = tmp_path / "cmp.md"
    figs_dir = tmp_path / "figs"
    compare_main([
        "--data-dir", str(data),
        "--report-json", str(report_json),
        "--report-md", str(report_md),
        "--figures-dir", str(figs_dir),
    ])
    report = read_json(report_json)
    assert set(report["tokenizers"]) == {"bpe", "spm", "word"}
    assert report_md.is_file()
    assert (figs_dir / "tokenizer_oov_and_fertility.png").is_file()
    assert (figs_dir / "tokenizer_length_distribution.png").is_file()


def test_resolve_tokenizer_dir_respects_config_and_override(tmp_path):
    from src.tokenizer import resolve_tokenizer_dir

    assert resolve_tokenizer_dir(tmp_path, {"tokenizer": "sentencepiece"}) == tmp_path / "spm"
    assert resolve_tokenizer_dir(tmp_path, {"tokenizer": "word"}) == tmp_path / "word"
    assert resolve_tokenizer_dir(tmp_path, {}) == tmp_path / "bpe"
    custom = tmp_path / "custom"
    assert resolve_tokenizer_dir(tmp_path, {"tokenizer": "word"}, custom) == custom
