"""Kiểm thử greedy, beam search, predictor và script predict bằng dữ liệu giả."""

import copy
import math

import pytest
import torch
from torch import nn

from scripts import predict_seq2seq
from src.data import ROOT, read_json, read_lines, sha256, write_json, write_lines
from src.inference.beam_search import beam_search_decode
from src.inference.predictor import (
    Seq2SeqPredictor,
    decode_batch,
    greedy_decode,
    translate_batch,
)
from src.models.seq2seq.model import Seq2Seq
from src.tokenizer import BOS, EOS, PAD, SPECIAL_TOKENS, SharedTokenizer


class ScriptedDecoder(nn.Module):
    """Đưa ra lịch token biết trước để kiểm tra quy tắc giải mã."""

    def __init__(self, schedule, fail_at=None):
        super().__init__()
        self.register_buffer("schedule", torch.tensor(schedule, dtype=torch.long))
        self.fail_at = fail_at
        self.calls = 0
        self.inputs = []
        self.key_ids = []
        self.modes = []

    def forward(self, input_tokens, hidden, cell, encoder_outputs,
                src_padding_mask, projected_keys):
        step = self.calls
        self.calls += 1
        if step == self.fail_at:
            raise RuntimeError("decoder failure")
        self.inputs.append(input_tokens.clone())
        self.key_ids.append(id(projected_keys))
        self.modes.append((self.training, torch.is_grad_enabled(),
                           torch.is_autocast_enabled(input_tokens.device.type)))
        intended = self.schedule[:, min(step, self.schedule.size(1) - 1)]
        logits = torch.full((input_tokens.size(0), 9), -20.0, device=input_tokens.device)
        # PAD/BOS cố ý có điểm cao hơn để kiểm tra việc chặn hai token này.
        logits[:, PAD] = 100.0
        logits[:, BOS] = 90.0
        logits.scatter_(1, intended.unsqueeze(1), 80.0)
        weights = (~src_padding_mask).float()
        weights = weights / weights.sum(dim=1, keepdim=True)
        return logits, hidden + 1, cell + 1, weights


class ScriptedModel(nn.Module):
    def __init__(self, schedule, fail_at=None):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.decoder = ScriptedDecoder(schedule, fail_at)
        self.dropout = nn.Dropout(0.5)
        self.encode_calls = 0

    def encode(self, src, src_lengths):
        self.encode_calls += 1
        outputs = src.float().unsqueeze(-1).expand(-1, -1, 8)
        state = torch.zeros(2, src.size(0), 8, device=src.device)
        return outputs, state, state.clone(), outputs.clone()


@pytest.fixture
def source_batch():
    src = torch.tensor([[4, EOS, PAD, PAD], [5, 4, EOS, PAD], [6, 5, 4, EOS]])
    return src, torch.tensor([2, 3, 4]), src.eq(PAD)


def test_greedy_handles_each_eos_and_reuses_encoded_source(source_batch):
    model = ScriptedModel([[EOS, 6, 6], [4, EOS, 6], [5, 6, EOS]])
    result = greedy_decode(model, *source_batch, max_new_tokens=8, return_attention=True)
    assert result.token_ids.tolist() == [[EOS, PAD, PAD], [4, EOS, PAD], [5, 6, EOS]]
    assert result.lengths.tolist() == [1, 2, 3]
    assert result.finished.tolist() == [True, True, True]
    assert model.encode_calls == 1 and model.decoder.calls == 3
    assert len(set(model.decoder.key_ids)) == 1
    assert model.decoder.inputs[0].tolist() == [BOS, BOS, BOS]
    assert model.decoder.inputs[1].tolist() == [PAD, 4, 5]
    assert model.decoder.inputs[2].tolist() == [PAD, PAD, 6]
    assert result.attention.shape == (3, 3, 4)
    for row, length in enumerate(result.lengths.tolist()):
        torch.testing.assert_close(result.attention[row, :length].sum(-1), torch.ones(length))
        assert torch.count_nonzero(result.attention[row, length:]) == 0
    assert torch.count_nonzero(result.attention.masked_select(source_batch[2].unsqueeze(1))) == 0
    assert result.token_ids.device.type == "cpu" and not result.attention.requires_grad


def test_greedy_reports_length_limit_for_unfinished_sentences(source_batch):
    model = ScriptedModel([[EOS, 6], [4, 5], [5, 6]])
    result = greedy_decode(model, *source_batch, max_new_tokens=2)
    assert result.token_ids.tolist() == [[EOS, PAD], [4, 5], [5, 6]]
    assert result.lengths.tolist() == [1, 2, 2]
    assert result.finished.tolist() == [True, False, False]
    assert result.attention is None


def test_single_sentence_can_end_immediately():
    result = greedy_decode(ScriptedModel([[EOS]]), torch.tensor([[4, EOS]]),
                           torch.tensor([2]), max_new_tokens=4, return_attention=True)
    assert result.token_ids.shape == (1, 1)
    assert result.attention.shape == (1, 1, 2)
    assert result.finished.tolist() == [True]


@pytest.mark.parametrize("fail_at", [None, 1])
def test_greedy_restores_all_modes_gradients_and_outer_autocast(source_batch, fail_at):
    model = ScriptedModel([[4, EOS], [5, EOS], [6, EOS]], fail_at)
    model.train()
    model.decoder.eval()
    model.anchor.grad = torch.ones_like(model.anchor)
    original_modes = [module.training for module in model.modules()]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        if fail_at is None:
            greedy_decode(model, *source_batch, max_new_tokens=3)
        else:
            with pytest.raises(RuntimeError, match="decoder failure"):
                greedy_decode(model, *source_batch, max_new_tokens=3)
        assert torch.is_autocast_enabled("cpu")
    assert [module.training for module in model.modules()] == original_modes
    assert all(mode == (False, False, False) for mode in model.decoder.modes)
    torch.testing.assert_close(model.anchor.grad, torch.ones_like(model.anchor))
    assert torch.is_grad_enabled()


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_decode_limit_is_rejected(source_batch, limit):
    with pytest.raises(ValueError, match="max_new_tokens"):
        greedy_decode(ScriptedModel([[EOS], [EOS], [EOS]]), *source_batch,
                      max_new_tokens=limit)


def test_inconsistent_padding_and_missing_source_eos_are_rejected(source_batch):
    src, lengths, mask = source_batch
    model = ScriptedModel([[EOS], [EOS], [EOS]])
    with pytest.raises(ValueError, match="src_padding_mask"):
        greedy_decode(model, src, lengths, ~mask)
    with pytest.raises(ValueError, match="PAD"):
        greedy_decode(model, src, torch.tensor([1, 3, 4]))
    no_eos = src.clone()
    no_eos[0, 1] = 4
    with pytest.raises(ValueError, match="EOS"):
        greedy_decode(model, no_eos, lengths)
    with pytest.raises(ValueError, match="float32"):
        greedy_decode(model.double(), src, lengths)


@pytest.fixture
def tokenizer_data(tmp_path):
    """Tạo tokenizer cực nhỏ để kiểm tra fingerprint và ghép lại BPE."""
    data = tmp_path / "data"
    bpe = data / "bpe"
    bpe.mkdir(parents=True)
    write_json(data / "manifest.json", {"fixture": "untrained checkpoint test"})
    (bpe / "codes.bpe").write_text("#version: 0.2\nc a\n", encoding="utf-8")
    write_json(bpe / "vocab.json", SPECIAL_TOKENS + ["a", "b", "x", "c@@", "at"])
    write_json(bpe / "metadata.json", {
        "data_manifest_sha256": sha256(data / "manifest.json"),
        "files": {name: sha256(bpe / name) for name in ("codes.bpe", "vocab.json")},
    })
    return data, SharedTokenizer(bpe)


def test_translate_batch_keeps_order_empty_translation_and_bpe(source_batch, tokenizer_data):
    _, tokenizer = tokenizer_data
    model = ScriptedModel([[7, 8, EOS], [5, EOS, 6], [EOS, 6, 6]])
    texts, result = translate_batch(model, tokenizer, *source_batch, max_new_tokens=4)
    assert texts == ["cat", "b", ""]
    assert result.lengths.tolist() == [3, 2, 1]


@pytest.fixture
def untrained_checkpoint(tokenizer_data, tmp_path):
    data, tokenizer = tokenizer_data
    config = copy.deepcopy(read_json(ROOT / "configs/seq2seq.json"))
    config["architecture"].update(embedding_dim=8, encoder_hidden_size=4,
                                  decoder_hidden_size=8, attention_dim=8)
    config["decoding"]["max_new_tokens"] = 3
    model = Seq2Seq(vocab_size=len(tokenizer), **config["architecture"])
    # Buộc kết thúc ngay, phục vụ kiểm thử kỹ thuật, không phải chất lượng dịch.
    with torch.no_grad():
        model.decoder.output_projection.weight.zero_()
        model.decoder.output_projection.bias.fill_(-10)
        model.decoder.output_projection.bias[EOS] = 10
    checkpoint = {
        "schema_version": 1,
        "model": "seq2seq",
        "stage": "fixture_untrained",
        "config": config,
        "vocab_size": len(tokenizer),
        "model_state_dict": model.state_dict(),
        "data_manifest_sha256": sha256(data / "manifest.json"),
        "tokenizer_metadata_sha256": sha256(data / "bpe/metadata.json"),
    }
    path = tmp_path / "untrained.pt"
    torch.save(checkpoint, path)
    return data, tokenizer, model, checkpoint, path


def test_checkpoint_round_trip_and_immediate_eos_heatmap(untrained_checkpoint):
    data, tokenizer, original, _, path = untrained_checkpoint
    predictor = Seq2SeqPredictor.from_checkpoint(path, data, device="cpu")
    assert not predictor.model.training
    for key, value in original.state_dict().items():
        torch.testing.assert_close(predictor.model.state_dict()[key], value)
    src = torch.tensor([tokenizer.encode("a b")])
    lengths = torch.tensor([src.size(1)])
    _, before = translate_batch(original, tokenizer, src, lengths, return_attention=True)
    _, after = translate_batch(predictor.model, tokenizer, src, lengths, return_attention=True)
    torch.testing.assert_close(before.token_ids, after.token_ids)
    torch.testing.assert_close(before.attention, after.attention)
    result = predictor.translate("a b")
    assert result["translation"] == "" and result["finished"]
    assert result["source_tokens"] == ["a", "b"]
    assert result["target_tokens"] == [] and result["attention"].shape == (0, 2)


def test_single_translation_attention_labels_align_without_eos(untrained_checkpoint):
    _, tokenizer, model, _, _ = untrained_checkpoint
    with torch.no_grad():
        model.decoder.output_projection.bias.fill_(-10)
        model.decoder.output_projection.bias[6] = 10
    predictor = Seq2SeqPredictor(model, tokenizer, max_new_tokens=2)
    result = predictor.translate("a b")
    assert result["translation"] == "x x" and not result["finished"]
    assert result["source_tokens"] == ["a", "b"]
    assert result["target_tokens"] == ["x", "x"]
    assert result["attention"].shape == (2, 2)
    src = torch.tensor([tokenizer.encode("a b")])
    raw = greedy_decode(model, src, torch.tensor([3]), max_new_tokens=2, return_attention=True)
    torch.testing.assert_close(result["attention"], raw.attention[0, :2, :2])
    assert predictor.translate("a", return_attention=False)["attention"] is None
    with pytest.raises(ValueError, match="không rỗng"):
        predictor.translate("   ")


@pytest.mark.parametrize("field", ["data_manifest_sha256", "tokenizer_metadata_sha256", "vocab_size"])
def test_checkpoint_identity_mismatches_are_rejected(untrained_checkpoint, field):
    data, _, _, checkpoint, path = untrained_checkpoint
    checkpoint[field] = -1 if field == "vocab_size" else "wrong fingerprint"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError):
        Seq2SeqPredictor.from_checkpoint(path, data, device="cpu")


@pytest.mark.parametrize("change", ["schema", "model", "state", "strategy", "precision", "suppress"])
def test_unsupported_or_incomplete_checkpoints_are_rejected(untrained_checkpoint, change):
    data, _, _, checkpoint, path = untrained_checkpoint
    if change == "schema":
        checkpoint["schema_version"] = 2
    elif change == "model":
        checkpoint["model"] = "transformer"
    elif change == "state":
        checkpoint.pop("model_state_dict")
    elif change == "strategy":
        checkpoint["config"]["decoding"]["strategy"] = "sampling"
    elif change == "precision":
        checkpoint["config"]["decoding"]["precision"] = "float16"
    else:
        checkpoint["config"]["decoding"]["suppress_tokens"] = []
    torch.save(checkpoint, path)
    with pytest.raises(ValueError):
        Seq2SeqPredictor.from_checkpoint(path, data, device="cpu")


def test_changed_tokenizer_metadata_is_rejected(untrained_checkpoint):
    data, _, _, _, path = untrained_checkpoint
    metadata = read_json(data / "bpe/metadata.json")
    metadata["changed"] = True
    write_json(data / "bpe/metadata.json", metadata)
    with pytest.raises(ValueError, match="tokenizer khác"):
        Seq2SeqPredictor.from_checkpoint(path, data, device="cpu")


class BranchingDecoder(nn.Module):
    """Decoder định tuyến log-prob và attention theo lịch sử token của từng beam."""

    def __init__(self, rules_by_batch, vocab_size=9, fail_at=None):
        super().__init__()
        self.rules_by_batch = rules_by_batch
        self.vocab_size = vocab_size
        self.fail_at = fail_at
        self.calls = 0
        self.modes = []

    def forward(self, input_tokens, hidden, cell, encoder_outputs,
                src_padding_mask, projected_keys):
        step = self.calls
        self.calls += 1
        if step == self.fail_at:
            raise RuntimeError("beam decoder failure")
        self.modes.append((self.training, torch.is_grad_enabled(),
                           torch.is_autocast_enabled(input_tokens.device.type)))

        batch_beams = input_tokens.size(0)
        source_width = encoder_outputs.size(1)
        logits = torch.full((batch_beams, self.vocab_size), -30.0, device=input_tokens.device)
        # Đặt điểm cao cho PAD/BOS để kiểm tra bộ giải mã luôn chặn hai token này.
        logits[:, PAD] = 100.0
        logits[:, BOS] = 90.0

        next_hidden = hidden.clone()
        next_cell = cell.clone()
        weights = torch.zeros((batch_beams, source_width), device=input_tokens.device)

        for row in range(batch_beams):
            batch_index = int(round(hidden[0, row, 0].item()))
            row_step = int(round(hidden[0, row, 1].item()))
            prefix = [int(round(hidden[1, row, pos].item())) for pos in range(max(0, row_step - 1))]
            if row_step > 0:
                prefix.append(int(input_tokens[row].item()))
                next_hidden[1, row, row_step - 1] = float(input_tokens[row].item())
            next_hidden[0, row, 1] = float(row_step + 1)

            rule = self.rules_by_batch[batch_index].get(tuple(prefix), {EOS: -30.0})
            for token_id, score in rule.items():
                logits[row, token_id] = score

            valid_cols = (~src_padding_mask[row]).nonzero(as_tuple=False).squeeze(-1)
            focus = int(valid_cols[min(row_step, len(valid_cols) - 1)].item())
            if prefix:
                if prefix[0] == 5 and len(valid_cols) > 2:
                    focus = int(valid_cols[2].item())
                elif prefix[0] == 4:
                    focus = int(valid_cols[0].item())
            weights[row, focus] = 1.0

        return logits, next_hidden, next_cell, weights


class BranchingModel(nn.Module):
    def __init__(self, rules_by_batch, vocab_size=9, fail_at=None):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.decoder = BranchingDecoder(rules_by_batch, vocab_size=vocab_size, fail_at=fail_at)
        self.encode_calls = 0

    def encode(self, src, src_lengths):
        self.encode_calls += 1
        batch_size, source_width = src.shape
        outputs = src.float().unsqueeze(-1).expand(-1, -1, 8)
        hidden = torch.zeros(2, batch_size, 8, device=src.device)
        for index in range(batch_size):
            hidden[0, index, 0] = float(index)
        return outputs, hidden, hidden.clone(), outputs.clone()


def test_beam_search_finds_higher_scoring_sequence_and_tracks_parent_attention():
    src = torch.tensor([[4, 6, EOS]])
    lengths = torch.tensor([3])
    rules = [{
        (): {4: math.log(0.6), 5: math.log(0.4)},
        (4,): {4: math.log(0.5), 6: math.log(0.45)},
        (4, 4): {EOS: math.log(0.1), 6: math.log(0.8)},
        (4, 4, 6): {EOS: math.log(0.1)},
        (5,): {6: math.log(0.9)},
        (5, 6): {EOS: math.log(0.95)},
    }]

    greedy = greedy_decode(BranchingModel(rules), src, lengths, max_new_tokens=6, return_attention=True)
    assert greedy.token_ids[0, :greedy.lengths[0]].tolist() == [4, 4, 6, EOS]

    beam_model = BranchingModel(rules)
    beam = beam_search_decode(
        beam_model, src, lengths, beam_size=4, max_new_tokens=6, alpha=0.6, return_attention=True
    )
    assert beam_model.encode_calls == 1
    assert beam.finished.tolist() == [True]
    assert beam.lengths.tolist() == [3]
    assert beam.token_ids[0, :3].tolist() == [5, 6, EOS]
    assert beam.attention.shape[0] == 1 and beam.attention.shape[2] == 3
    assert 3 <= beam.attention.shape[1] <= 6
    torch.testing.assert_close(beam.attention[0, 0], torch.tensor([1.0, 0.0, 0.0]))
    torch.testing.assert_close(beam.attention[0, 1], torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(beam.attention[0, 2], torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(beam.attention[0, :3].sum(-1), torch.ones(3))
    assert torch.count_nonzero(beam.attention[0, 3:]) == 0


def test_beam_search_size_one_matches_greedy(source_batch):
    greedy = greedy_decode(ScriptedModel([[EOS, 6, 6], [4, EOS, 6], [5, 6, EOS]]), *source_batch,
                           max_new_tokens=5, return_attention=True)
    beam = beam_search_decode(ScriptedModel([[EOS, 6, 6], [4, EOS, 6], [5, 6, EOS]]), *source_batch,
                              beam_size=1, max_new_tokens=5, alpha=0.0, return_attention=True)
    assert beam.token_ids.tolist() == greedy.token_ids.tolist()
    assert beam.lengths.tolist() == greedy.lengths.tolist()
    assert beam.finished.tolist() == greedy.finished.tolist()
    torch.testing.assert_close(beam.attention, greedy.attention)


def test_beam_search_handles_mixed_eos_unfinished_and_gnmt_length_penalty():
    from src.tokenizer import UNK

    src = torch.tensor([[4, 5, EOS, PAD], [6, 5, 4, EOS]])
    lengths = torch.tensor([3, 4])
    rules = [
        # Câu 0: chuỗi ngắn [4, EOS] có tổng log-prob cao hơn (-1.10 > -1.26) khi alpha=0,
        # nhưng chuỗi dài [5, 6, 7, 8, EOS] thắng khi có GNMT penalty alpha=0.6 (-0.92 > -1.01).
        {
            (): {4: math.log(0.40), 5: math.log(0.60)},
            (4,): {EOS: math.log(0.83), UNK: math.log(0.17)},
            (5,): {6: math.log(0.83), UNK: math.log(0.17)},
            (5, 6): {7: math.log(0.83), UNK: math.log(0.17)},
            (5, 6, 7): {8: math.log(0.83), UNK: math.log(0.17)},
            (5, 6, 7, 8): {EOS: math.log(0.83), UNK: math.log(0.17)},
        },
        # Câu 1: sinh 3 token rồi mới gặp EOS ở bước 4.
        {
            (): {4: 0.0},
            (4,): {5: 0.0},
            (4, 5): {6: 0.0},
            (4, 5, 6): {EOS: 0.0},
        },
    ]

    no_penalty = beam_search_decode(
        BranchingModel(rules), src, lengths, beam_size=4, max_new_tokens=5, alpha=0.0, return_attention=True
    )
    assert no_penalty.token_ids[0, :no_penalty.lengths[0]].tolist() == [4, EOS]
    assert no_penalty.finished.tolist() == [True, True]
    assert torch.count_nonzero(no_penalty.attention[0, 2:]) == 0

    with_penalty_full = beam_search_decode(
        BranchingModel(rules), src, lengths, beam_size=4, max_new_tokens=5, alpha=0.6, return_attention=True
    )
    assert with_penalty_full.token_ids[0, :with_penalty_full.lengths[0]].tolist() == [5, 6, 7, 8, EOS]
    assert torch.count_nonzero(with_penalty_full.attention[:, :, 3]) == 0

    mixed_rules = [
        {(): {4: 0.0}, (4,): {EOS: 0.0}},
        rules[1],
    ]
    mixed = beam_search_decode(
        BranchingModel(mixed_rules), src, lengths, beam_size=4, max_new_tokens=3, alpha=0.6, return_attention=True
    )
    assert mixed.finished.tolist() == [True, False]
    assert mixed.lengths.tolist() == [2, 3]
    assert torch.count_nonzero(mixed.attention[0, 2:]) == 0


@pytest.mark.parametrize("fail_at", [None, 1])
def test_beam_search_restores_modes_gradients_and_autocast(source_batch, fail_at):
    rules = [{(): {4: -0.1}, (4,): {EOS: -0.1}} for _ in range(3)]
    model = BranchingModel(rules, fail_at=fail_at)
    model.train()
    model.decoder.eval()
    model.anchor.grad = torch.ones_like(model.anchor)
    original_modes = [module.training for module in model.modules()]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        if fail_at is None:
            beam_search_decode(model, *source_batch, beam_size=2, max_new_tokens=3)
        else:
            with pytest.raises(RuntimeError, match="beam decoder failure"):
                beam_search_decode(model, *source_batch, beam_size=2, max_new_tokens=3)
        assert torch.is_autocast_enabled("cpu")
    assert [module.training for module in model.modules()] == original_modes
    assert all(mode == (False, False, False) for mode in model.decoder.modes)
    torch.testing.assert_close(model.anchor.grad, torch.ones_like(model.anchor))
    assert torch.is_grad_enabled()


@pytest.mark.parametrize("kwargs", [{"beam_size": 0}, {"beam_size": True}, {"alpha": -0.1}, {"alpha": float("nan")}, {"alpha": True}])
def test_beam_search_rejects_invalid_hyperparameters(source_batch, kwargs):
    with pytest.raises(ValueError):
        beam_search_decode(ScriptedModel([[EOS], [EOS], [EOS]]), *source_batch, max_new_tokens=3, **kwargs)


def test_decode_batch_and_predictor_support_beam4_checkpoint_and_bpe(untrained_checkpoint, source_batch):
    data, tokenizer, model, checkpoint, path = untrained_checkpoint
    batch_rules = [
        {(): {7: 0.0}, (7,): {8: 0.0}, (7, 8): {EOS: 0.0}},
        {(): {5: 0.0}, (5,): {EOS: 0.0}},
        {(): {EOS: 0.0}},
    ]
    texts, result = decode_batch(
        BranchingModel(batch_rules),
        tokenizer,
        *source_batch,
        strategy="beam4",
        beam_size=4,
        alpha=0.6,
        max_new_tokens=4,
    )
    assert texts == ["cat", "b", ""]
    assert result.lengths.tolist() == [3, 2, 1]

    with pytest.raises(ValueError, match="beam_size=4"):
        decode_batch(model, tokenizer, *source_batch, strategy="beam4", beam_size=2)
    with pytest.raises(ValueError, match="strategy"):
        decode_batch(model, tokenizer, *source_batch, strategy="sampling")

    beam_ckpt = copy.deepcopy(checkpoint)
    beam_ckpt["config"]["decoding"] = read_json(ROOT / "configs/seq2seq_beam4.json")["decoding"]
    beam_ckpt["config"]["decoding"]["max_new_tokens"] = 4
    beam_path = path.with_name("untrained_beam4.pt")
    torch.save(beam_ckpt, beam_path)

    predictor = Seq2SeqPredictor.from_checkpoint(beam_path, data, device="cpu")
    assert predictor.strategy == "beam4" and predictor.max_new_tokens == 4
    translated = predictor.translate("a b")
    assert translated["decoding"] == "beam4"
    assert translated["beam_size"] == 4 and translated["alpha"] == pytest.approx(0.6)
    assert translated["finished"] is True and translated["attention"].shape == (0, 2)

    bad_ckpt = copy.deepcopy(beam_ckpt)
    bad_ckpt["config"]["decoding"]["beam_size"] = 2
    bad_path = path.with_name("bad_beam.pt")
    torch.save(bad_ckpt, bad_path)
    with pytest.raises(ValueError, match="beam_size=4"):
        Seq2SeqPredictor.from_checkpoint(bad_path, data, device="cpu")


def test_predict_seq2seq_cli_supports_config_metrics_and_rejects_conflicts(untrained_checkpoint, tmp_path, monkeypatch):
    data, _, _, _, ckpt_path = untrained_checkpoint
    write_lines(data / "processed/dev.en", ["a b", "a"])
    write_lines(data / "processed/dev.vi", ["b a", "b"])
    write_lines(data / "processed/dev.ids", ["1", "2"])
    manifest = {
        "files": {
            "processed/dev.en": sha256(data / "processed/dev.en"),
            "processed/dev.vi": sha256(data / "processed/dev.vi"),
            "processed/dev.ids": sha256(data / "processed/dev.ids"),
        }
    }
    write_json(data / "manifest.json", manifest)
    metadata = read_json(data / "bpe/metadata.json")
    metadata["data_manifest_sha256"] = sha256(data / "manifest.json")
    write_json(data / "bpe/metadata.json", metadata)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    ckpt["data_manifest_sha256"] = metadata["data_manifest_sha256"]
    ckpt["tokenizer_metadata_sha256"] = sha256(data / "bpe/metadata.json")
    torch.save(ckpt, ckpt_path)

    config_path = tmp_path / "beam4_config.json"
    beam_cfg = read_json(ROOT / "configs/seq2seq_beam4.json")
    beam_cfg["decoding"]["max_new_tokens"] = 5
    write_json(config_path, beam_cfg)

    sync_calls = []
    monkeypatch.setattr(predict_seq2seq, "_synchronize", lambda dev: sync_calls.append(dev.type))

    out_path = tmp_path / "preds.txt"
    metrics_path = tmp_path / "metrics.json"
    predict_seq2seq.main([
        "--checkpoint", str(ckpt_path),
        "--config", str(config_path),
        "--data-dir", str(data),
        "--split", "dev",
        "--output", str(out_path),
        "--metrics-output", str(metrics_path),
        "--device", "cpu",
        "--quiet",
    ])
    assert read_lines(out_path) == ["", ""]
    assert len(sync_calls) == 2
    metrics = read_json(metrics_path)
    assert metrics["decoding"] == "beam4"
    assert metrics["beam_size"] == 4 and metrics["max_new_tokens"] == 5
    assert metrics["sentences"] == 2 and metrics["device"] == "CPU"
    assert metrics["config_sha256"] == sha256(config_path)
    assert metrics["output_sha256"] == sha256(out_path)
    assert metrics["decode_seconds"] >= 0

    with pytest.raises(SystemExit):
        predict_seq2seq.main([
            "--checkpoint", str(ckpt_path),
            "--config", str(config_path),
            "--data-dir", str(data),
            "--split", "dev",
            "--output", str(tmp_path / "conflict.txt"),
            "--decoding", "greedy",
            "--device", "cpu",
        ])


def test_decode_batch_predictor_and_configs_support_beam2_and_beam6(untrained_checkpoint, source_batch, tmp_path, monkeypatch):
    data, tokenizer, model, checkpoint, path = untrained_checkpoint
    for k in (2, 6):
        seq_cfg = read_json(ROOT / f"configs/seq2seq_beam{k}.json")
        tr_cfg = read_json(ROOT / f"configs/transformer_beam{k}.json")
        assert seq_cfg["decoding"]["strategy"] == f"beam{k}"
        assert seq_cfg["decoding"]["beam_size"] == k
        assert seq_cfg["decoding"]["max_new_tokens"] == 150
        assert tr_cfg["decoding"] == f"beam{k}"
        assert tr_cfg["beam_size"] == k

    rules = [
        {(): {7: 0.0}, (7,): {EOS: 0.0}},
        {(): {5: 0.0}, (5,): {EOS: 0.0}},
        {(): {EOS: 0.0}},
    ]
    for strat, k in (("beam2", 2), ("beam6", 6), ("beam", 6)):
        texts, res = decode_batch(BranchingModel(rules), tokenizer, *source_batch, strategy=strat, beam_size=k, max_new_tokens=4)
        assert len(texts) == 3 and res.token_ids.size(0) == 3

    with pytest.raises(ValueError, match="beam_size=6"):
        decode_batch(model, tokenizer, *source_batch, strategy="beam6", beam_size=4)

    ckpt6 = copy.deepcopy(checkpoint)
    ckpt6["config"]["decoding"] = read_json(ROOT / "configs/seq2seq_beam6.json")["decoding"]
    ckpt6["config"]["decoding"]["max_new_tokens"] = 4
    ckpt6_path = path.with_name("untrained_beam6.pt")
    torch.save(ckpt6, ckpt6_path)

    predictor = Seq2SeqPredictor.from_checkpoint(ckpt6_path, data, device="cpu")
    assert predictor.strategy == "beam6" and predictor.beam_size == 6
    assert predictor.translate("a b", strategy="beam2")["beam_size"] == 2

    write_lines(data / "processed/dev.en", ["a b"])
    write_lines(data / "processed/dev.vi", ["b a"])
    write_lines(data / "processed/dev.ids", ["1"])
    manifest = {
        "files": {
            "processed/dev.en": sha256(data / "processed/dev.en"),
            "processed/dev.vi": sha256(data / "processed/dev.vi"),
            "processed/dev.ids": sha256(data / "processed/dev.ids"),
        }
    }
    write_json(data / "manifest.json", manifest)
    metadata = read_json(data / "bpe/metadata.json")
    metadata["data_manifest_sha256"] = sha256(data / "manifest.json")
    write_json(data / "bpe/metadata.json", metadata)
    raw = torch.load(ckpt6_path, map_location="cpu", weights_only=True)
    raw["data_manifest_sha256"] = metadata["data_manifest_sha256"]
    raw["tokenizer_metadata_sha256"] = sha256(data / "bpe/metadata.json")
    torch.save(raw, ckpt6_path)

    monkeypatch.setattr(predict_seq2seq, "_synchronize", lambda dev: None)
    out_path = tmp_path / "beam6.txt"
    metrics_path = tmp_path / "beam6_metrics.json"
    predict_seq2seq.main([
        "--checkpoint", str(ckpt6_path),
        "--data-dir", str(data),
        "--split", "dev",
        "--decoding", "beam6",
        "--output", str(out_path),
        "--metrics-output", str(metrics_path),
        "--device", "cpu",
        "--quiet",
    ])
    metrics = read_json(metrics_path)
    assert metrics["decoding"] == "beam6" and metrics["beam_size"] == 6 and metrics["precision"] == "float32"
