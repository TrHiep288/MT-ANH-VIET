"""Kiểm thử trainer bằng dữ liệu tổng hợp; không tạo kết quả thực nghiệm thật."""

import copy
import math
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from scripts import train_seq2seq as training
from src import train_transformer
from src.data import ROOT, read_json, sha256, write_json, write_lines
from src.dataset import collate_batch
from src.inference.predictor import Seq2SeqPredictor
from src.models.seq2seq.model import Seq2Seq
from src.tokenizer import BOS, EOS, PAD, SPECIAL_TOKENS, SharedTokenizer


@pytest.fixture
def prepared_training(tmp_path):
    data = tmp_path / "data"
    processed, bpe = data / "processed", data / "bpe"
    processed.mkdir(parents=True)
    bpe.mkdir()
    pairs = {
        "train": [("a", "b"), ("b", "a"), ("a b", "b a"), ("b a", "a b")],
        "dev": [("a", "b"), ("a b", "b a")],
    }
    files = {}
    for split, rows in pairs.items():
        for position, lang in enumerate(("en", "vi")):
            path = processed / f"{split}.{lang}"
            write_lines(path, [row[position] for row in rows])
            files[str(path.relative_to(data)).replace("\\", "/")] = sha256(path)
        path = processed / f"{split}.ids"
        write_lines(path, [str(i + 1) for i in range(len(rows))])
        files[f"processed/{split}.ids"] = sha256(path)
    write_lines(data / "references/dev.vi", [row[1] for row in pairs["dev"]])
    files["references/dev.vi"] = sha256(data / "references/dev.vi")
    write_json(data / "manifest.json", {"files": files})
    (bpe / "codes.bpe").write_text("#version: 0.2\nc a\n", encoding="utf-8")
    write_json(bpe / "vocab.json", SPECIAL_TOKENS + ["a", "b", "x", "c@@", "at"])
    write_json(bpe / "metadata.json", {
        "data_manifest_sha256": sha256(data / "manifest.json"),
        "files": {name: sha256(bpe / name) for name in ("codes.bpe", "vocab.json")},
    })
    config = copy.deepcopy(read_json(ROOT / "configs/seq2seq.json"))
    config["architecture"].update(embedding_dim=8, encoder_hidden_size=4,
                                  decoder_hidden_size=8, attention_dim=8, dropout=0.2)
    config["training"].update(amp=False, max_epochs=2, early_stopping_patience=10)
    config["batching"]["batch_size"] = 2
    config["decoding"]["max_new_tokens"] = 3
    path = tmp_path / "config.json"
    write_json(path, config)
    return data, path, config


def run_args(prepared, output, logs):
    data, config_path, _ = prepared
    return ["--config", str(config_path), "--data-dir", str(data),
            "--output-dir", str(output), "--log-root", str(logs), "--device", "cpu",
            "--smoke-test", "--smoke-train-samples", "4", "--smoke-dev-samples", "2", "--quiet"]


def load_last(output):
    return torch.load(output / "last.pt", map_location="cpu", weights_only=True)


@pytest.fixture
def transformer_args(prepared_training, tmp_path):
    data, _, _ = prepared_training
    config_path = tmp_path / "transformer.json"
    config = read_json(ROOT / "configs/transformer.json")
    # Với chuỗi tối đa 2 token, BLEU-4 luôn bằng 0, nên các epoch sau hòa điểm.
    config.update(d_model=8, nhead=2, dim_feedforward=16, num_encoder_layers=1,
                  num_decoder_layers=1, dropout=0.2, batch_size=2, warmup_steps=2,
                  max_len=2, patience=2)
    write_json(config_path, config)

    def args(folder, epochs):
        return ["--config", str(config_path), "--data-dir", str(data), "--device", "cpu",
                "--checkpoint-dir", str(folder), "--results-dir", str(folder),
                "--epochs", str(epochs)]
    return args


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
)])
def test_transformer_resume_matches_continuous_and_restores_best(transformer_args, tmp_path, device):
    full, partial = tmp_path / "full", tmp_path / "partial"
    def args(folder, epochs):
        return transformer_args(folder, epochs) + ["--device", device]

    train_transformer.main(args(full, 5))
    train_transformer.main(args(partial, 2))
    # Mô phỏng gián đoạn giữa lần ghi last và các tệp phụ.
    (partial / "transformer-42.pt").unlink()
    (partial / "history.json").write_text("incomplete", encoding="utf-8")
    train_transformer.main(args(partial, 5) + ["--resume"])

    def load(folder):
        return torch.load(folder / "transformer-42.last.pt", map_location="cpu", weights_only=True)

    expected, actual = load(full), load(partial)
    assert actual["epoch"] == expected["epoch"] == 3
    assert actual["patience_counter"] == 2
    assert actual["scheduler_step_num"] == expected["scheduler_step_num"] == 3
    assert actual["scaler_state_dict"] == expected["scaler_state_dict"]
    assert actual["optimizer_state_dict"]["param_groups"] == expected["optimizer_state_dict"]["param_groups"]
    for name, tensor in expected["model_state_dict"].items():
        assert torch.equal(tensor, actual["model_state_dict"][name])
    best = torch.load(partial / "transformer-42.pt", map_location="cpu", weights_only=True)
    assert best["epoch"] == 1
    assert [r["epoch"] for r in read_json(partial / "history.json")] == [1, 2, 3]
    log = EventAccumulator(str(partial / "tensorboard/transformer-42")).Reload()
    assert [event.step for event in log.Scalars("Metric/Dev_BLEU")] == [1, 2, 3]
    with pytest.raises(ValueError, match="dừng sớm"):
        train_transformer.main(args(partial, 6) + ["--resume"])


def test_transformer_resume_rejects_missing_or_mismatched_state(transformer_args, tmp_path):
    folder = tmp_path / "checkpoint"
    resume = transformer_args(folder, 3) + ["--resume"]
    with pytest.raises(FileNotFoundError, match="--resume"):
        train_transformer.main(resume)
    train_transformer.main(transformer_args(folder, 1))
    path = folder / "transformer-42.last.pt"
    before = sha256(path)
    with pytest.raises(ValueError, match="khớp"):
        train_transformer.main(resume + ["--batch-size", "1"])
    assert sha256(path) == before
    path.unlink()
    with pytest.raises(FileNotFoundError, match="last.pt"):
        train_transformer.main(resume)


def test_transformer_legacy_best_resume(transformer_args, tmp_path):
    folder = tmp_path / "legacy"
    train_transformer.main(transformer_args(folder, 1))
    path = folder / "transformer-42.last.pt"
    legacy = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("resume_version", "settings", "scaler_state_dict", "rng_state",
                "patience_counter", "best", "history"):
        del legacy[key]
    torch.save(legacy, folder / "transformer-42.pt")
    path.unlink()
    with pytest.warns(RuntimeWarning, match="Checkpoint cũ"):
        train_transformer.main(transformer_args(folder, 2) + ["--resume"])
    assert torch.load(path, map_location="cpu", weights_only=True)["epoch"] == 2


def test_failed_checkpoint_write_preserves_previous_epoch(tmp_path, monkeypatch):
    path = tmp_path / "transformer-42.last.pt"
    train_transformer.save_checkpoint(path, {"epoch": 1})

    def interrupt_write(state, stream):
        stream.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", interrupt_write)
    with pytest.raises(OSError, match="disk full"):
        train_transformer.save_checkpoint(path, {"epoch": 2})
    assert torch.load(path, weights_only=True)["epoch"] == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_cli_defaults_to_full_training_and_rejects_silent_subset():
    args = training.parse_args([])
    assert not args.smoke_test and args.smoke_train_samples is None
    assert args.smoke_dev_samples is None
    with pytest.raises(SystemExit):
        training.parse_args(["--smoke-train-samples", "16"])


def test_official_dev_must_have_1553_sentences(prepared_training):
    data, _, config = prepared_training
    with pytest.raises(ValueError, match="1.553"):
        training.build_loaders(data, config, 42, torch.device("cpu"))


def test_full_mode_has_no_implicit_sample_limit(prepared_training, monkeypatch):
    data, _, config = prepared_training
    write_lines(data / "references/dev.vi", ["b"] * 1553)
    manifest = read_json(data / "manifest.json")
    manifest["files"]["references/dev.vi"] = sha256(data / "references/dev.vi")
    write_json(data / "manifest.json", manifest)
    tokenizer = SharedTokenizer(data / "bpe")

    class DatasetForCount:
        def __init__(self, directory, split):
            count = 40 if split == "train" else 1553
            self.examples = [([4, EOS], [BOS, 5, EOS]) for _ in range(count)]
            self.ids = list(range(1, count + 1))
            self.tokenizer = tokenizer

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, index):
            src, tgt = self.examples[index]
            return {"id": self.ids[index], "src": src, "tgt": tgt}

    monkeypatch.setattr(training, "TranslationDataset", DatasetForCount)
    train_loader, dev_loader, _, _, references, ids, selection = training.build_loaders(
        data, config, 42, torch.device("cpu")
    )
    assert len(train_loader.dataset) == selection["train_used"] == 40
    assert len(dev_loader.dataset) == len(references) == len(ids) == 1553


class FixedLossModel(nn.Module):
    """Loss thay đổi theo câu, giúp phát hiện cách lấy trung bình sai theo batch."""

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(self, src, src_lengths, tgt_in, src_padding_mask):
        logits = torch.zeros(src.size(0), tgt_in.size(1), 9)
        logits[:, :, 4] = src[:, :1].eq(5).float() * 2
        return logits + self.anchor * 0


@pytest.fixture
def unequal_token_loader():
    examples = [
        {"id": 10, "src": [4, EOS], "tgt": [BOS, 4, EOS]},
        {"id": 20, "src": [5, EOS], "tgt": [BOS, 4, 4, 4, EOS]},
    ]
    return DataLoader(examples, batch_size=1, collate_fn=collate_batch)


def expected_weighted_loss():
    return (2 * math.log(9) + 4 * math.log(math.exp(2) + 8) - 6) / 6


def test_training_loss_is_weighted_by_non_pad_tokens(unequal_token_loader):
    model = FixedLossModel()
    metrics = training.train_one_epoch(
        model, unequal_token_loader, torch.optim.Adam(model.parameters(), lr=0),
        torch.amp.GradScaler("cuda", enabled=False),
        nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum"), torch.device("cpu"), 1.0, True,
    )
    assert metrics["tokens"] == 6 and metrics["optimizer_steps"] == 2
    assert metrics["loss"] == pytest.approx(expected_weighted_loss(), rel=1e-6)


def test_dev_loss_and_corpus_bleu_are_separate_and_ordered(unequal_token_loader, monkeypatch):
    references = ["a b c d", "e f g h"]
    calls = []

    def source_only_translation(model, tokenizer, src, lengths, mask, **kwargs):
        calls.append((model.training, torch.is_grad_enabled()))
        text = references[0] if src[0, 0] == 4 else references[1]
        return [text], SimpleNamespace(finished=torch.tensor([True]))

    monkeypatch.setattr(training, "translate_batch", source_only_translation)
    model = FixedLossModel().train()
    args = (model, unequal_token_loader, None, references, [10, 20],
            nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum"), torch.device("cpu"), 3, True)
    metrics, predictions = training.evaluate_dev(*args)
    assert predictions == references
    assert metrics["loss"] == pytest.approx(expected_weighted_loss(), rel=1e-6)
    assert metrics["bleu"] == pytest.approx(100)
    assert all(value == (False, False) for value in calls) and model.training
    assert all(value in metrics["bleu_details"]["signature"]
               for value in ("tok:13a", "case:mixed", "smooth:exp", "eff:no"))
    wrong = list(args)
    wrong[4] = [20, 10]
    with pytest.raises(ValueError, match="thứ tự"):
        training.evaluate_dev(*wrong)


def test_train_checkpoint_predictor_and_tensorboard_integration(prepared_training, tmp_path):
    output = tmp_path / "run"
    training.main(run_args(prepared_training, output, tmp_path / "logs"))
    last = load_last(output)
    assert last["epoch"] == 2 and last["resumable"]
    assert last["run_metadata"]["stage"] == "smoke"
    assert last["run_metadata"]["selection"]["train_used"] == 4
    assert last["run_metadata"]["selection"]["dev_used"] == 2
    assert len(last["history"]) == 2 and last["global_step"] == 4
    assert last["config_sha256"] == sha256(output / "config.json")
    for filename in ("best.pt", "last.pt"):
        predictor = Seq2SeqPredictor.from_checkpoint(output / filename, prepared_training[0], "cpu")
        assert isinstance(predictor.translate("a")["translation"], str)
    events = EventAccumulator(last["run_metadata"]["tensorboard_log_dir"]).Reload()
    assert set(events.Tags()["scalars"]) == set(training.LOG_TAGS.values())
    assert all([event.step for event in events.Scalars(tag)] == [1, 2]
               for tag in training.LOG_TAGS.values())
    with pytest.raises(ValueError, match="last.pt"):
        training.main(["--resume", str(output / "best.pt"), "--device", "cpu"])


def test_resume_matches_continuous_training_and_repairs_partial_artifacts(prepared_training, tmp_path):
    continuous, partial = tmp_path / "continuous", tmp_path / "partial"
    logs = tmp_path / "logs"
    training.main(run_args(prepared_training, continuous, logs))
    training.main(run_args(prepared_training, partial, logs) + ["--stop-after-epoch", "1"])
    # Mô phỏng ngắt sau khi lưu last.pt nhưng trước khi cập nhật các file phụ.
    write_json(partial / "history.json", [])
    (partial / "best.pt").write_bytes(b"interrupted best checkpoint")
    training.main(["--resume", str(partial / "last.pt"), "--data-dir", str(prepared_training[0]),
                   "--device", "cpu", "--log-root", str(logs), "--quiet"])
    expected, actual = load_last(continuous), load_last(partial)
    torch.testing.assert_close(actual["model_state_dict"], expected["model_state_dict"], rtol=0, atol=0)
    torch.testing.assert_close(actual["optimizer_state_dict"], expected["optimizer_state_dict"], rtol=0, atol=0)
    torch.testing.assert_close(actual["rng_state"]["torch"], expected["rng_state"]["torch"])
    for a, b in zip(actual["history"], expected["history"]):
        assert (a["train_loss"], a["dev_loss"], a["dev_bleu"]) == (b["train_loss"], b["dev_loss"], b["dev_bleu"])
    Seq2SeqPredictor.from_checkpoint(partial / "best.pt", prepared_training[0], "cpu")
    events = EventAccumulator(actual["run_metadata"]["tensorboard_log_dir"]).Reload()
    assert [event.step for event in events.Scalars("Loss/Train")] == [1, 2]


def test_resume_can_use_last_alone_in_a_new_output_directory(prepared_training, tmp_path):
    source, destination = tmp_path / "source", tmp_path / "destination"
    training.main(run_args(prepared_training, source, tmp_path / "logs") + ["--stop-after-epoch", "1"])
    portable = tmp_path / "portable_last.pt"
    shutil.copyfile(source / "last.pt", portable)
    training.main(["--resume", str(portable), "--output-dir", str(destination),
                   "--data-dir", str(prepared_training[0]), "--device", "cpu",
                   "--log-root", str(tmp_path / "logs"), "--quiet"])
    last = load_last(destination)
    assert last["epoch"] == 2 and last["run_metadata"]["parent_run_id"]
    Seq2SeqPredictor.from_checkpoint(destination / "best.pt", prepared_training[0], "cpu")
    assert (destination / "best_dev_predictions.txt").is_file()


def test_early_stopping_retains_first_best_when_bleu_ties(prepared_training, tmp_path):
    data, path, config = prepared_training
    config["training"].update(max_epochs=4, early_stopping_patience=1)
    write_json(path, config)
    output = tmp_path / "stopped"
    training.main(run_args(prepared_training, output, tmp_path / "logs"))
    last = load_last(output)
    assert last["epoch"] == 2 and last["bad_epochs"] == 1
    assert last["best_metrics"]["epoch"] == 1
    assert last["run_metadata"]["status"] == "early_stopped"
    with pytest.raises(ValueError, match="early stopping"):
        training.main(["--resume", str(output / "last.pt"), "--data-dir", str(data), "--device", "cpu"])


def test_resume_rejects_changed_seed_and_tokenizer(prepared_training, tmp_path):
    output = tmp_path / "run"
    training.main(run_args(prepared_training, output, tmp_path / "logs") + ["--stop-after-epoch", "1"])
    args = ["--resume", str(output / "last.pt"), "--data-dir", str(prepared_training[0]),
            "--device", "cpu", "--quiet"]
    with pytest.raises(ValueError, match="seed"):
        training.main(args + ["--seed", "123"])
    path = prepared_training[0] / "bpe/metadata.json"
    metadata = read_json(path)
    metadata["changed"] = True
    write_json(path, metadata)
    with pytest.raises(ValueError, match="tokenizer"):
        training.main(args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Cần GPU CUDA để kiểm tra AMP thực tế")
def test_cuda_amp_training_produces_loadable_checkpoint(prepared_training, tmp_path):
    _, path, config = prepared_training
    config["training"].update(amp=True, max_epochs=1)
    write_json(path, config)
    args = run_args(prepared_training, tmp_path / "cuda", tmp_path / "logs")
    args[args.index("cpu")] = "cuda"
    training.main(args)
    last = load_last(tmp_path / "cuda")
    assert last["scaler_state_dict"] and last["config"]["training"]["amp"]
    Seq2SeqPredictor.from_checkpoint(tmp_path / "cuda/best.pt", prepared_training[0], "cpu")


def test_training_state_cpu_capture_and_cross_device_restore():
    from src.training_state import capture_rng, restore_rng

    state = capture_rng("cpu")
    assert state["cuda"] == []
    fake_cuda_state = {**state, "cuda": [torch.ByteTensor([1, 2, 3])]}
    restore_rng(fake_cuda_state, "cpu")
