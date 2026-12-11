"""Kiểm thử cho TransformerPredictor và giao diện Demo chung demo/app.py."""

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import prepare, sha256, write_json, write_lines
from src.inference.transformer_predictor import TransformerPredictor
from src.models import Transformer
from src.tokenizer import SharedTokenizer, train_bpe


@pytest.fixture
def transformer_bundle(tmp_path):
    data = tmp_path / "data"
    pairs = {
        "train": [
            ("green forest is calm .", "khu rừng xanh yên tĩnh ."),
            ("warm sun shines bright .", "mặt trời ấm áp chiếu sáng ."),
        ],
        "tst2012": [("a little house .", "ngôi nhà nhỏ .")],
        "tst2013": [("blue sky .", "bầu trời xanh .")],
    }
    for stem, rows in pairs.items():
        for i, lang in enumerate(("en", "vi")):
            write_lines(data / "raw" / f"{stem}.{lang}", [r[i] for r in rows])
    cfg = {
        "splits": {"train": "train", "dev": "tst2012", "test": "tst2013"},
        "expected_pairs": {"train": 2, "dev": 1, "test": 1},
        "sha256": {p.name: sha256(p) for p in (data / "raw").iterdir()},
    }
    prepare(data, tmp_path / "stats.json", cfg)
    train_bpe(data, merges=10)
    tokenizer = SharedTokenizer(data / "bpe")

    model_cfg = {
        "model": "transformer",
        "d_model": 32,
        "nhead": 2,
        "num_encoder_layers": 1,
        "num_decoder_layers": 1,
        "dim_feedforward": 64,
        "dropout": 0.0,
        "share_embeddings": True,
        "max_len": 150,
        "decoding": "beam4",
        "beam_size": 4,
        "length_penalty": 0.6,
    }
    cfg_path = tmp_path / "tr_cfg.json"
    write_json(cfg_path, model_cfg)

    torch.manual_seed(0)
    model = Transformer(
        vocab_size=len(tokenizer),
        d_model=32,
        nhead=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        d_ff=64,
        dropout=0.0,
        share_embeddings=True,
    )
    ckpt_path = tmp_path / "transformer-42.pt"
    torch.save(
        {
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "config": model_cfg,
            "seed": 42,
        },
        ckpt_path,
    )
    return data, cfg_path, ckpt_path, tokenizer


def test_transformer_predictor_supports_greedy_beam_and_hides_eos(transformer_bundle):
    data, cfg_path, ckpt_path, _ = transformer_bundle
    predictor = TransformerPredictor.from_checkpoint(
        ckpt_path,
        config_path=cfg_path,
        data_dir=data,
        device="cpu",
    )

    for strat, k in (("greedy", None), ("beam2", 2), ("beam4", 4), ("beam6", 6)):
        out = predictor.translate("blue sky .", strategy=strat, beam_size=k, max_new_tokens=6)
        assert isinstance(out["translation"], str)
        assert "<eos>" not in out["source_tokens"]
        assert "<eos>" not in out["target_tokens"]
        assert out["attention"].shape == (len(out["target_tokens"]), len(out["source_tokens"]))
        assert out["decoding"] == strat
        assert out["beam_size"] == (None if strat == "greedy" else k)

    greedy_pred = TransformerPredictor(
        predictor.model,
        predictor.tokenizer,
        max_new_tokens=150,
        strategy="greedy",
    )
    recorded_max_len = []
    orig_beam = predictor.model.generate_beam_search

    def _spy_beam(*args, **kwargs):
        recorded_max_len.append(kwargs.get("max_len"))
        kwargs["max_len"] = 5
        return orig_beam(*args, **kwargs)

    predictor.model.generate_beam_search = _spy_beam
    try:
        greedy_pred.translate("blue sky .", strategy="beam4", return_attention=False)
    finally:
        predictor.model.generate_beam_search = orig_beam
    assert recorded_max_len == [150]

    with pytest.raises(ValueError, match="không rỗng"):
        predictor.translate("   ")


def test_unified_demo_builds_handles_missing_and_compares(transformer_bundle):
    gr = pytest.importorskip("gradio")
    import demo.app as demo_app
    from demo.app import _build_light_theme, build_demo, compare_models, parse_args

    data, cfg_path, ckpt_path, _ = transformer_bundle
    tr_pred = TransformerPredictor.from_checkpoint(
        ckpt_path, config_path=cfg_path, data_dir=data, device="cpu"
    )

    # 1. Dựng UI trống sạch lúc mới mở (không ví dụ mẫu, không nạp sẵn câu, không auto-load)
    assert not hasattr(demo_app, "EXAMPLE_PILLS")
    blocks = build_demo(seq2seq_predictor=None, transformer_predictor=tr_pred)
    assert isinstance(blocks, gr.Blocks)
    source_boxes = [c for c in blocks.blocks.values() if getattr(c, "elem_id", None) == "mt-source"]
    assert len(source_boxes) == 1 and source_boxes[0].value == ""
    assert not any(
        trigger[1] == "load"
        for fn in blocks.fns.values()
        for trigger in getattr(fn, "targets", [])
    )

    theme = _build_light_theme()
    for base_key in (
        "body_background_fill",
        "background_fill_primary",
        "background_fill_secondary",
        "block_background_fill",
        "input_background_fill",
        "input_background_fill_focus",
        "input_background_fill_hover",
        "body_text_color",
    ):
        assert getattr(theme, f"{base_key}_dark") == getattr(theme, base_key)
    assert all(
        getattr(theme, key) not in {"*neutral_700", "*neutral_800", "*neutral_900", "*neutral_950"}
        for key in ("input_background_fill_dark", "block_background_fill_dark", "body_background_fill_dark")
    )

    # 2. So sánh song song khi thiếu Seq2seq trả thông báo rõ ràng + kết quả thật từ Transformer
    seq_tr, seq_fig, seq_stat, tr_tr, tr_fig, tr_stat = compare_models(
        "blue sky .",
        "Beam Search (α=0.6)",
        6,
        None,
        tr_pred,
    )
    assert "Thiếu checkpoint Seq2seq" in seq_tr and seq_fig is None
    assert isinstance(tr_tr, str) and tr_fig is not None
    assert tr_fig.get_size_inches()[1] <= 4.5
    assert "Beam6 (k=6, FP32)" in tr_stat and "CPU" in tr_stat
    assert "<eos>" not in tr_stat and ("Đã sinh EOS" in tr_stat or "Chạm giới hạn 150 token" in tr_stat)
    assert "Chưa nạp checkpoint" in seq_stat

    # 3. Từ chối đầu vào rỗng bằng gr.Error
    with pytest.raises(gr.Error):
        compare_models("  ", "Greedy", 4, None, tr_pred)

    # 4. Chuẩn hóa câu tiếng Anh tự nhiên & giải mã entity khi hiển thị
    from demo.app import _format_translation_for_display, _normalize_source_for_model

    assert _normalize_source_for_model("Hello, I'm a student at UET.") == "Hello , I &apos;m a student at UET ."
    assert (
        _normalize_source_for_model("Hello , I &apos;m a student at UET .")
        == "Hello , I &apos;m a student at UET ."
    )
    assert (
        _normalize_source_for_model("Don't worry, it's a very special group of animals!")
        == "Don &apos;t worry , it &apos;s a very special group of animals !"
    )
    assert (
        _normalize_source_for_model('She said, "Don’t go!" (2,000 miles & more) [now]?')
        == "She said , &quot; Don &apos;t go ! &quot; ( 2,000 miles &amp; more ) &#91; now &#93; ?"
    )
    assert (
        _normalize_source_for_model("It costs $13 billion.")
        == "It costs $ 13 billion ."
    )
    html_badges = [
        getattr(c, "value", "")
        for c in blocks.blocks.values()
        if isinstance(getattr(c, "value", None), str)
    ]
    assert any("21,26 / 23,05 BLEU" in v for v in html_badges)
    assert any("27,89 / 28,49 BLEU" in v for v in html_badges)
    assert (
        _format_translation_for_display("Anh ấy nói : &quot; Đừng lo lắng ! &quot;")
        == 'Anh ấy nói: "Đừng lo lắng!"'
    )
    assert (
        _format_translation_for_display("Mục &#91; 1 &#93; &amp; tôi là sinh viên ở UET , Việt Nam .")
        == "Mục [1] & tôi là sinh viên ở UET, Việt Nam."
    )

    _, _, _, natural_tr, natural_fig, _ = compare_models(
        "Don't worry, it's a very special group of animals!",
        "Beam Search (α=0.6)",
        4,
        None,
        tr_pred,
    )
    assert isinstance(natural_tr, str) and natural_fig is not None
    assert "&apos;" not in natural_tr and "&quot;" not in natural_tr

    # 5. parse_args nhận bộ cờ demo với tối thiểu 1 checkpoint
    parsed = parse_args([
        "--transformer-checkpoint", str(ckpt_path),
        "--seq2seq-checkpoint", str(data / "missing_seq2seq.pt"),
        "--data-dir", str(data),
        "--device", "cpu",
        "--port", "7865",
    ])
    assert parsed.port == 7865 and parsed.device == "cpu"
