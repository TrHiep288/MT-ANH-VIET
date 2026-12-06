"""Kiểm thử greedy và checkpoint bằng dữ liệu giả, không huấn luyện corpus."""

import copy

import pytest
import torch
from torch import nn

from src.data import ROOT, read_json, sha256, write_json
from src.inference.predictor import Seq2SeqPredictor, greedy_decode, translate_batch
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
        checkpoint["config"]["decoding"]["strategy"] = "beam"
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
