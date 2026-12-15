"""Kiểm thử tính đúng đắn cho mô hình Transformer và thuật toán Beam Search."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
from src.models import Transformer
from src.tokenizer import PAD, BOS, EOS


def test_transformer_forward_and_shapes():
    vocab_size = 100
    model = Transformer(
        vocab_size=vocab_size,
        d_model=64,
        nhead=2,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=128,
        dropout=0.0,
    )
    src = torch.randint(4, vocab_size, (2, 8))
    tgt_in = torch.randint(4, vocab_size, (2, 10))
    tgt_in[:, 0] = BOS
    causal_mask = torch.ones(10, 10, dtype=torch.bool).triu(1)

    logits = model(src, tgt_in, tgt_causal_mask=causal_mask)
    assert logits.shape == (2, 10, vocab_size)
    assert torch.count_nonzero(model.encoder.embedding.weight[PAD]).item() == 0
    assert torch.count_nonzero(model.decoder.embedding.weight[PAD]).item() == 0

    shared = Transformer(vocab_size=vocab_size, d_model=32, nhead=2, num_encoder_layers=1, num_decoder_layers=1, d_ff=64, share_embeddings=True)
    assert torch.count_nonzero(shared.encoder.embedding.weight[PAD]).item() == 0


def test_transformer_greedy_and_beam_search():
    vocab_size = 50
    model = Transformer(
        vocab_size=vocab_size,
        d_model=64,
        nhead=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        d_ff=128,
        dropout=0.0,
    )
    model.eval()

    src = torch.tensor([[5, 6, 7, EOS], [8, 9, EOS, PAD]])
    src_mask = torch.tensor([[False, False, False, False], [False, False, False, True]])

    # 1. Greedy Search
    greedy_out = model.generate_greedy(src, src_padding_mask=src_mask, max_len=15)
    assert greedy_out.dim() == 2
    assert greedy_out.size(0) == 2
    assert greedy_out[:, 0].tolist() == [BOS, BOS]

    # 2. Beam Search (beam_size=3)
    beam_out = model.generate_beam_search(src, src_padding_mask=src_mask, beam_size=3, max_len=15)
    assert beam_out.dim() == 2
    assert beam_out.size(0) == 2
    assert beam_out[:, 0].tolist() == [BOS, BOS]


# ---------------------------------------------------------------------------
# Kiểm thử bổ sung Phase 2: mask, chặn token đặc biệt, cross-attention, scheduler
# ---------------------------------------------------------------------------

def _tiny_model(vocab_size: int = 40, nhead: int = 2, seed: int = 0) -> Transformer:
    torch.manual_seed(seed)
    model = Transformer(
        vocab_size=vocab_size,
        d_model=32,
        nhead=nhead,
        num_encoder_layers=1,
        num_decoder_layers=1,
        d_ff=64,
        dropout=0.0,
    )
    model.eval()
    return model


def _strip(seq):
    """Bỏ BOS đầu, cắt tại EOS, bỏ PAD để so sánh bản dịch."""
    out = []
    for tok in seq[1:]:
        if tok == EOS:
            break
        if tok != PAD:
            out.append(tok)
    return out


def test_causal_mask_blocks_future_tokens():
    model = _tiny_model()
    src = torch.randint(4, 40, (2, 6))
    tgt = torch.randint(4, 40, (2, 7))
    tgt[:, 0] = BOS
    causal = torch.ones(7, 7, dtype=torch.bool).triu(1)

    base = model(src, tgt, tgt_causal_mask=causal)
    changed = tgt.clone()
    changed[:, 4:] = (changed[:, 4:] + 7) % 36 + 4  # chỉ đổi các token từ vị trí 4 trở đi
    after = model(src, changed, tgt_causal_mask=causal)

    assert torch.allclose(base[:, :4], after[:, :4], atol=1e-5)
    assert not torch.allclose(base[:, 4:], after[:, 4:], atol=1e-5)


def test_source_padding_mask_ignores_pad_positions():
    model = _tiny_model()
    src = torch.tensor([[5, 6, 7, EOS]])
    src_padded = torch.tensor([[5, 6, 7, EOS, PAD, PAD, PAD]])
    mask = torch.zeros(1, 4, dtype=torch.bool)
    mask_padded = torch.tensor([[False, False, False, False, True, True, True]])
    tgt = torch.tensor([[BOS, 9, 10, 11]])
    causal = torch.ones(4, 4, dtype=torch.bool).triu(1)

    plain = model(src, tgt, src_padding_mask=mask, tgt_causal_mask=causal)
    padded = model(src_padded, tgt, src_padding_mask=mask_padded, tgt_causal_mask=causal)
    assert torch.allclose(plain, padded, atol=1e-5)


def test_target_padding_mask_ignores_pad_positions():
    model = _tiny_model()
    src = torch.tensor([[5, 6, 7, EOS]])
    tgt = torch.tensor([[BOS, 9, 10]])
    tgt_padded = torch.tensor([[BOS, 9, 10, PAD, PAD]])
    pad_mask = torch.tensor([[False, False, False, True, True]])

    plain = model(src, tgt, tgt_causal_mask=torch.ones(3, 3, dtype=torch.bool).triu(1))
    padded = model(
        src,
        tgt_padded,
        tgt_padding_mask=pad_mask,
        tgt_causal_mask=torch.ones(5, 5, dtype=torch.bool).triu(1),
    )
    assert torch.allclose(plain, padded[:, :3], atol=1e-5)


@pytest.mark.parametrize("decoding", ["greedy", "beam"])
def test_batch_decoding_matches_single_sentence_decoding(decoding):
    """Bắt lỗi causal mask 2D bị nhận nhầm là padding mask khi batch_size == tgt_len."""
    model = _tiny_model()
    with torch.no_grad():
        model.generator.bias[EOS] = -100.0  # ép giải mã chạy đủ dài để đi qua bước tgt_len == batch_size

    src = torch.tensor([
        [5, 6, 7, 8, EOS],
        [9, 10, 11, EOS, PAD],
        [12, 13, EOS, PAD, PAD],
    ])
    mask = src.eq(PAD)

    def run(s, m):
        if decoding == "greedy":
            return model.generate_greedy(s, src_padding_mask=m, max_len=6)
        return model.generate_beam_search(s, src_padding_mask=m, beam_size=2, max_len=8)

    batch_out = run(src, mask).tolist()
    for i in range(src.size(0)):
        length = int((~mask[i]).sum())
        single = run(src[i:i + 1, :length], mask[i:i + 1, :length]).tolist()[0]
        assert _strip(batch_out[i]) == _strip(single), f"câu {i} lệch khi giải mã theo batch"


@pytest.mark.parametrize("decoding", ["greedy", "beam"])
def test_decoding_never_emits_pad_or_bos(decoding):
    model = _tiny_model()
    with torch.no_grad():
        model.generator.bias[PAD] = 100.0
        model.generator.bias[BOS] = 100.0

    src = torch.tensor([[5, 6, 7, EOS], [8, 9, EOS, PAD]])
    mask = src.eq(PAD)
    if decoding == "greedy":
        out = model.generate_greedy(src, src_padding_mask=mask, max_len=10)
    else:
        out = model.generate_beam_search(src, src_padding_mask=mask, beam_size=3, max_len=10)

    for seq in out.tolist():
        assert seq[0] == BOS
        body = seq[1:]
        end = body.index(EOS) if EOS in body else len(body)
        assert PAD not in body[:end], "PAD xuất hiện trước EOS"
        assert BOS not in body, "BOS xuất hiện sau vị trí đầu"
        assert all(tok == PAD for tok in body[end + 1:]), "sau EOS chỉ được là PAD"


def test_greedy_stops_with_pad_after_eos():
    model = _tiny_model()
    with torch.no_grad():
        model.generator.bias[EOS] = 100.0  # ép sinh EOS ngay bước đầu

    src = torch.tensor([[5, 6, EOS], [7, EOS, PAD]])
    out = model.generate_greedy(src, src_padding_mask=src.eq(PAD), max_len=5)
    assert out.tolist() == [[BOS, EOS], [BOS, EOS]]


def test_beam_size_one_equals_greedy():
    model = _tiny_model()
    src = torch.tensor([[5, 6, 7, EOS], [8, 9, EOS, PAD]])
    mask = src.eq(PAD)
    greedy = model.generate_greedy(src, src_padding_mask=mask, max_len=8)
    beam1 = model.generate_beam_search(src, src_padding_mask=mask, beam_size=1, max_len=8)
    assert torch.equal(greedy, beam1)


def test_cross_attention_weights_shape_normalized_and_ignore_pad():
    model = _tiny_model(nhead=2)
    src = torch.tensor([[5, 6, 7, EOS], [8, 9, EOS, PAD]])
    mask = src.eq(PAD)
    tgt_in = torch.tensor([[BOS, 10, 11], [BOS, 12, 13]])

    weights = model.get_cross_attention_weights(src, tgt_in, src_padding_mask=mask)
    assert len(weights) == 1  # một tầng decoder
    layer = weights[-1]
    assert layer.shape == (2, 2, 3, 4)  # [batch, nhead, tgt_len, src_len]
    assert torch.allclose(layer.sum(dim=-1), torch.ones(2, 2, 3), atol=1e-5)
    assert float(layer[1, :, :, 3].abs().max()) < 1e-6  # vị trí PAD của câu 2 không nhận chú ý


def test_warmup_scheduler_peaks_at_warmup_steps():
    from src.train_transformer import WarmupLRScheduler

    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=1.0)
    scheduler = WarmupLRScheduler(optimizer, d_model=256, warmup_steps=100, peak_lr=5e-4)

    # Tránh spike ở bước đầu: optimizer nhận ngay rate(1) trước khi step đầu chạy
    assert optimizer.param_groups[0]["lr"] == pytest.approx(scheduler.rate(1), rel=1e-9)
    assert scheduler.rate(100) == pytest.approx(5e-4, rel=1e-9)
    assert scheduler.rate(1) < scheduler.rate(50) < scheduler.rate(100)
    assert scheduler.rate(100) > scheduler.rate(400) > scheduler.rate(1600)
    assert scheduler.rate(400) == pytest.approx(5e-4 * 0.5, rel=1e-9)  # suy giảm 1/sqrt(step)

    rate = scheduler.step()
    assert scheduler.step_num == 1
    assert rate == pytest.approx(scheduler.rate(2), rel=1e-9)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(scheduler.rate(2), rel=1e-9)
    assert optimizer.param_groups[0]["lr"] > scheduler.rate(1)


def test_train_epoch_flushes_max_steps_and_skips_lr_on_amp_overflow():
    from src.train_transformer import WarmupLRScheduler, train_epoch

    model = _tiny_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    scheduler = WarmupLRScheduler(optimizer, d_model=32, warmup_steps=10, peak_lr=5e-4)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=PAD)

    batch = {
        "src": torch.tensor([[5, 6, EOS], [7, 8, EOS]]),
        "tgt_in": torch.tensor([[BOS, 10, 11], [BOS, 12, 13]]),
        "tgt_out": torch.tensor([[10, 11, EOS], [12, 13, EOS]]),
        "src_padding_mask": torch.zeros(2, 3, dtype=torch.bool),
        "tgt_padding_mask": torch.zeros(2, 3, dtype=torch.bool),
        "tgt_causal_mask": torch.ones(3, 3, dtype=torch.bool).triu(1),
    }
    batches = [batch] * 5

    # max_steps=3 với accum_steps=2 vẫn phải xả bước tích lũy lẻ cuối cùng (step 2 + step 3)
    _, steps = train_epoch(
        model=model,
        dataloader=batches,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=torch.device("cpu"),
        vocab_size=model.vocab_size,
        accum_steps=2,
        max_steps=3,
    )
    assert steps == 3
    assert scheduler.step_num == 2

    # Giả lập AMP scaler bỏ qua optimizer.step() khi scale giảm -> không tăng scheduler.step_num
    class DummyOverflowScaler:
        def __init__(self):
            self._scale = 65536.0
            self.step_calls = 0

        def scale(self, loss):
            return loss

        def unscale_(self, opt):
            pass

        def get_scale(self):
            return self._scale

        def step(self, opt):
            self.step_calls += 1

        def update(self):
            self._scale *= 0.5

    prev_steps = scheduler.step_num
    train_epoch(
        model=model,
        dataloader=[batch],
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=torch.device("cpu"),
        vocab_size=model.vocab_size,
        scaler=DummyOverflowScaler(),
        accum_steps=1,
    )
    assert scheduler.step_num == prev_steps


def test_beam_size_one_matches_greedy_at_max_len_limit():
    model = _tiny_model()
    with torch.no_grad():
        model.generator.bias[EOS] = -100.0  # ép chạy hết giới hạn max_len=4

    src = torch.tensor([[5, 6, 7, EOS], [8, 9, EOS, PAD]])
    mask = src.eq(PAD)
    greedy = model.generate_greedy(src, src_padding_mask=mask, max_len=4)
    beam1 = model.generate_beam_search(src, src_padding_mask=mask, beam_size=1, max_len=4)
    beam2 = model.generate_beam_search(src, src_padding_mask=mask, beam_size=2, max_len=4)

    assert greedy.shape == (2, 5)
    assert torch.equal(greedy, beam1)
    assert beam2.shape == (2, 5)


@pytest.mark.parametrize("beam_size", [2, 4, 6])
def test_beam_search_supports_ablation_beam_sizes(beam_size):
    model = _tiny_model()
    src = torch.tensor([[5, 6, 7, EOS], [8, 9, EOS, PAD]])
    out = model.generate_beam_search(src, src_padding_mask=src.eq(PAD), beam_size=beam_size, max_len=8)
    assert out.dim() == 2 and out.size(0) == 2
    assert out[:, 0].tolist() == [BOS, BOS]
    for seq in out.tolist():
        body = seq[1:]
        end = body.index(EOS) if EOS in body else len(body)
        assert PAD not in body[:end] and BOS not in body


def test_generate_translations_handles_empty_and_single_pass_iterable():
    from src.train_transformer import generate_translations

    class DummyTokenizer:
        def decode(self, ids):
            return " ".join(str(i) for i in ids if i not in (PAD, BOS, EOS))

    model = _tiny_model()
    empty_hyps, empty_sec = generate_translations(model, [], DummyTokenizer(), torch.device("cpu"))
    assert empty_hyps == [] and empty_sec == 0.0

    batches = (
        {
            "ids": torch.tensor([1, 0]),
            "src": torch.tensor([[5, 6, EOS], [7, EOS, PAD]]),
            "src_padding_mask": torch.tensor([[False, False, False], [False, False, True]]),
        }
        for _ in range(1)
    )
    hyps, sec = generate_translations(
        model,
        batches,
        DummyTokenizer(),
        torch.device("cpu"),
        max_len=6,
        decoding="beam6",
        beam_size=6,
        use_amp=False,
        warmup=True,
    )
    assert len(hyps) == 2 and sec >= 0.0


def test_evaluate_model_resolve_settings_and_train_seconds(tmp_path):
    import argparse
    from scripts.evaluate_model import _resolve_decoding_settings, _resolve_train_seconds

    cfg = {"decoding": "beam4", "beam_size": 4, "length_penalty": 0.6}
    args = argparse.Namespace(decoding=None, beam_size=6, length_penalty=None)
    assert _resolve_decoding_settings(args, cfg) == ("beam6", 6, 0.6)

    conflict = argparse.Namespace(decoding="beam2", beam_size=4, length_penalty=None)
    with pytest.raises(ValueError, match="beam-size 2"):
        _resolve_decoding_settings(conflict, cfg)

    assert _resolve_train_seconds({"total_train_seconds": 1234.5}, tmp_path, "transformer-42", 42) == 1234.5
    assert _resolve_train_seconds({}, tmp_path, "transformer-999", 999) is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [({"nhead": 4}, "nhead"), ({"warmup_steps": 1}, "warmup_steps")],
)
def test_transformer_evaluation_rejects_mismatched_checkpoint_before_loading_data(tmp_path, overrides, message):
    from scripts.evaluate_model import main
    from src.data import write_json

    training_config = {"nhead": 2, "warmup_steps": 4000, "decoding": "greedy"}
    checkpoint = tmp_path / "transformer-42.pt"
    torch.save({"config": training_config, "model_state_dict": {}}, checkpoint)
    config = tmp_path / "eval.json"
    write_json(config, {**training_config, **overrides})
    output_dir = tmp_path / "results"

    with pytest.raises(ValueError, match=message):
        main([
            "--checkpoint", str(checkpoint),
            "--config", str(config),
            "--device", "cpu",
            "--data-dir", str(tmp_path / "missing-data"),
            "--results-dir", str(output_dir),
        ])
    assert not output_dir.exists()


def test_transformer_checkpoint_allows_decoding_overrides():
    from scripts.evaluate_model import _validate_checkpoint_config

    training_config = {"nhead": 2, "decoding": "greedy", "max_len": 128}
    evaluation_config = {**training_config, "decoding": "beam4", "beam_size": 4, "max_len": 150}
    _validate_checkpoint_config(evaluation_config, {"config": training_config})


def test_evaluate_model_does_not_overwrite_summary_without_flag(tmp_path):
    from scripts.evaluate_model import main as evaluate_main, parse_args
    from src.data import clean_splits, sha256, write_json, write_lines
    from src.tokenizer import SharedTokenizer, train_bpe

    raw_pairs = [
        ("green field", "cánh đồng xanh"),
        ("blue sky", "bầu trời xanh"),
        ("white cloud", "mây trắng"),
        ("warm sun", "nắng ấm"),
    ]
    raw = {"train": raw_pairs, "dev": [("blue sky", "bầu trời xanh")], "test": [("green field", "cánh đồng xanh")]}
    cleaned, ids, _ = clean_splits(raw)
    data = tmp_path / "data"
    for split, pairs in cleaned.items():
        write_lines(data / "processed" / f"{split}.en", [en for en, _ in pairs])
        write_lines(data / "processed" / f"{split}.vi", [vi for _, vi in pairs])
        row_ids = ids if split == "train" else range(1, len(pairs) + 1)
        write_lines(data / "processed" / f"{split}.ids", map(str, row_ids))
    for split in ("dev", "test"):
        write_lines(data / "references" / f"{split}.vi", [vi for _, vi in cleaned[split]])
    files = {
        str(p.relative_to(data)).replace("\\", "/"): sha256(p)
        for folder in ("processed", "references")
        for p in sorted((data / folder).iterdir())
        if p.is_file()
    }
    write_json(data / "manifest.json", {"schema_version": 1, "splits": {"train": "train", "dev": "tst2012", "test": "tst2013"}, "files": files})
    train_bpe(data, merges=8)
    tok = SharedTokenizer(data / "bpe")

    cfg = {"model": "transformer", "d_model": 32, "nhead": 2, "num_encoder_layers": 1, "num_decoder_layers": 1,
           "dim_feedforward": 64, "dropout": 0.0, "share_embeddings": True, "max_len": 12, "decoding": "greedy"}
    cfg_path = tmp_path / "tr.json"
    write_json(cfg_path, cfg)
    model = Transformer(vocab_size=len(tok), d_model=32, nhead=2, num_encoder_layers=1, num_decoder_layers=1, d_ff=64, dropout=0.0, share_embeddings=True)
    ckpt_path = tmp_path / "transformer-42.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "total_train_seconds": 10.0}, ckpt_path)

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    summary_sentinel = "KEEP EXISTING SUMMARY\n"
    runs_sentinel = "keep,existing,csv\n"
    (results_dir / "summary.md").write_text(summary_sentinel, encoding="utf-8")
    (results_dir / "runs.csv").write_text(runs_sentinel, encoding="utf-8")

    assert parse_args([]).update_summary is False
    assert parse_args(["--update-summary"]).update_summary is True

    common_flags = [
        "--checkpoint", str(ckpt_path),
        "--config", str(cfg_path),
        "--seed", "42",
        "--data-dir", str(data),
        "--results-dir", str(results_dir),
        "--device", "cpu",
        "--no-amp",
    ]
    evaluate_main(common_flags)
    assert (results_dir / "summary.md").read_text(encoding="utf-8") == summary_sentinel
    assert (results_dir / "runs.csv").read_text(encoding="utf-8") == runs_sentinel

    # Tuân thủ write_once: chạy lại vào cùng results_dir phải bị chặn thay vì unlink ghi đè
    with pytest.raises(FileExistsError):
        evaluate_main(common_flags)

    results_dir2 = tmp_path / "results_update"
    results_dir2.mkdir()
    (results_dir2 / "summary.md").write_text(summary_sentinel, encoding="utf-8")
    (results_dir2 / "runs.csv").write_text(runs_sentinel, encoding="utf-8")
    update_flags = [
        "--checkpoint", str(ckpt_path),
        "--config", str(cfg_path),
        "--seed", "42",
        "--data-dir", str(data),
        "--results-dir", str(results_dir2),
        "--device", "cpu",
        "--no-amp",
        "--update-summary",
    ]
    evaluate_main(update_flags)
    assert (results_dir2 / "summary.md").read_text(encoding="utf-8") != summary_sentinel
    assert "transformer" in (results_dir2 / "runs.csv").read_text(encoding="utf-8")


def test_transformer_param_delta_is_513_per_token():
    base = Transformer(vocab_size=8360, d_model=256, nhead=4, num_encoder_layers=3,
                       num_decoder_layers=3, d_ff=1024, share_embeddings=True).count_parameters()
    small = Transformer(vocab_size=4000, d_model=256, nhead=4, num_encoder_layers=3,
                        num_decoder_layers=3, d_ff=1024, share_embeddings=True).count_parameters()
    assert base == 9818280
    assert small == 7581600
    assert base - small == (8360 - 4000) * (2 * 256 + 1)


def test_warmup_scheduler_no_warmup_does_not_collapse_lr():
    from src.train_transformer import WarmupLRScheduler

    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = WarmupLRScheduler(opt, d_model=256, warmup_steps=1, peak_lr=5e-4)
    assert sched.rate(1) == pytest.approx(5e-4)
    assert sched.rate(100) == pytest.approx(5e-4)
    assert sched.rate(4000) == pytest.approx(5e-4)
    assert sched.step() == pytest.approx(5e-4)


def test_evaluate_model_resolve_decoding_settings():
    import argparse
    import math
    from scripts.evaluate_model import _resolve_decoding_settings

    cfg = {"decoding": "beam4", "beam_size": 4, "length_penalty": 0.6}
    args = argparse.Namespace(decoding="beam2", beam_size=None, length_penalty=None)
    assert _resolve_decoding_settings(args, cfg) == ("beam2", 2, 0.6)

    args_b3 = argparse.Namespace(decoding=None, beam_size=3, length_penalty=None)
    assert _resolve_decoding_settings(args_b3, cfg) == ("beam", 3, 0.6)

    with pytest.raises(ValueError):
        _resolve_decoding_settings(argparse.Namespace(decoding=None, beam_size=None, length_penalty=-0.1), cfg)
    with pytest.raises(ValueError):
        _resolve_decoding_settings(argparse.Namespace(decoding=None, beam_size=None, length_penalty=math.nan), cfg)


def test_attention_2d_causal_mask_when_bsz_equals_q_len():
    from src.models.transformer.attention import MultiHeadAttention

    attn = MultiHeadAttention(d_model=16, nhead=2, dropout=0.0)
    attn.eval()
    x = torch.randn(4, 4, 16)
    causal = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    with torch.no_grad():
        _, weights = attn(x, x, x, mask=causal)
    upper = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    assert float(weights[:, :, upper].abs().max()) < 1e-6


def test_positional_encoding_long_seq_keeps_state_dict_shape():
    from src.models.transformer.embeddings import PositionalEncoding

    pe = PositionalEncoding(d_model=16, max_len=10, dropout=0.0)
    x = torch.zeros(1, 25, 16)
    out = pe(x)
    assert out.shape == (1, 25, 16)
    assert pe.state_dict()["pe"].shape == (1, 10, 16)


def test_transformer_predictor_checks_tokenizer_hash(tmp_path):
    from src.data import sha256, write_json
    from src.inference.transformer_predictor import TransformerPredictor
    from src.tokenizer import SPECIAL_TOKENS

    for folder in ("raw", "processed", "references"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    write_json(tmp_path / "manifest.json", {"schema_version": 1, "splits": {}, "files": {}})

    word_dir = tmp_path / "word"
    word_dir.mkdir()
    vocab = SPECIAL_TOKENS + ["hello", "world"]
    write_json(word_dir / "vocab.json", vocab)
    write_json(word_dir / "metadata.json", {
        "schema_version": 1,
        "tokenizer_type": "word",
        "algorithm": "whitespace word-level",
        "files": {"vocab.json": sha256(word_dir / "vocab.json")},
    })

    model = Transformer(vocab_size=len(vocab), d_model=16, nhead=2,
                        num_encoder_layers=1, num_decoder_layers=1, d_ff=32, share_embeddings=True)
    ckpt_path = tmp_path / "model.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {"tokenizer": "word", "d_model": 16, "nhead": 2,
                   "num_encoder_layers": 1, "num_decoder_layers": 1, "dim_feedforward": 32,
                   "dropout": 0.1, "share_embeddings": True},
        "tokenizer_metadata_sha256": sha256(word_dir / "metadata.json"),
    }, ckpt_path)

    pred = TransformerPredictor.from_checkpoint(ckpt_path, config_path=tmp_path / "none.json",
                                              data_dir=tmp_path, device="cpu")
    assert len(pred.tokenizer) == len(vocab)

    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {"tokenizer": "word", "d_model": 16, "nhead": 2,
                   "num_encoder_layers": 1, "num_decoder_layers": 1, "dim_feedforward": 32},
        "tokenizer_metadata_sha256": "0" * 64,
    }, ckpt_path)
    with pytest.raises(ValueError, match="Tokenizer"):
        TransformerPredictor.from_checkpoint(ckpt_path, config_path=tmp_path / "none.json",
                                             data_dir=tmp_path, device="cpu")
