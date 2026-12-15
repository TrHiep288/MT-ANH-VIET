"""Quy trình huấn luyện và đánh giá mô hình Transformer cho bài toán Dịch máy Anh - Việt.

Thiết kế và triển khai cho MT-ANH-VIET (Học sâu - Đề tài 8).
Tương thích hoàn toàn với:
- TranslationDataset và collate_batch từ src.dataset
- SharedTokenizer từ src.tokenizer
- Giao thức chấm điểm SacreBLEU và khóa tập test từ src.evaluate
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import itertools
import random
import time
import warnings
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.data import ROOT, read_json, read_lines, write_json, write_lines, sha256
from src.dataset import TranslationDataset, collate_batch
from src.models import Transformer
from src.tokenizer import PAD, BOS, EOS, resolve_tokenizer_dir
from src.training_state import capture_rng, restore_rng, save_checkpoint

FIXED_BEAMS = {"beam2": 2, "beam4": 4, "beam6": 6}


def set_seed(seed: int):
    """Cố định seed ngẫu nhiên để đảm bảo tính tái lập kết quả thực nghiệm."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class WarmupLRScheduler:
    """Lịch trình điều chỉnh tốc độ học Noam (Linear warmup + Inverse-sqrt decay).

    Khi ``warmup_steps <= 1`` (bỏ warm-up), giữ nguyên ``peak_lr`` thay vì co
    giãn ``factor`` theo ``sqrt(warmup_steps)`` gây sụt LR ``sqrt(w/step)``.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, d_model: int, warmup_steps: int = 4000, peak_lr: float = 0.0005):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = max(1, warmup_steps)
        self.peak_lr = float(peak_lr)
        # Hệ số co giãn để tại step == warmup_steps thì lr đạt đúng peak_lr
        base_peak = self.d_model ** (-0.5) * (self.warmup_steps ** (-0.5))
        self.factor = self.peak_lr / base_peak
        self.step_num = 0
        # Khởi tạo ngay LR ở bước 1 để tránh optimizer.step() đầu tiên dùng nhầm peak_lr
        init_lr = self.rate(1)
        for p in self.optimizer.param_groups:
            p["lr"] = init_lr

    def step(self):
        self.step_num += 1
        # Cập nhật LR cho bước kế tiếp (step_num + 1), tránh dùng lặp rate(1) ở bước 2
        rate = self.rate(self.step_num + 1)
        for p in self.optimizer.param_groups:
            p["lr"] = rate
        return rate

    def rate(self, step: int = None) -> float:
        if self.warmup_steps <= 1:
            return self.peak_lr
        if step is None:
            step = self.step_num
        step = max(1, step)
        return self.factor * (self.d_model ** (-0.5) * min(step ** (-0.5), step * (self.warmup_steps ** (-1.5))))


def _decode_transformer_batch(
    model: Transformer,
    src: torch.Tensor,
    src_mask: torch.Tensor,
    decoding: str,
    beam_size: int,
    max_len: int,
    alpha: float,
) -> torch.Tensor:
    """Chạy giải mã Greedy hoặc Beam Search trên một batch."""
    if decoding == "beam_search" or decoding.startswith("beam"):
        return model.generate_beam_search(
            src=src,
            src_padding_mask=src_mask,
            beam_size=beam_size,
            max_len=max_len,
            alpha=alpha,
            bos_id=BOS,
            eos_id=EOS,
        )
    return model.generate_greedy(
        src=src,
        src_padding_mask=src_mask,
        max_len=max_len,
        bos_id=BOS,
        eos_id=EOS,
    )


def generate_translations(
    model: Transformer,
    dataloader: DataLoader,
    tokenizer,
    device: torch.device,
    max_len: int = 150,
    decoding: str = "greedy",
    beam_size: int = 4,
    alpha: float = 0.6,
    use_amp: Optional[bool] = None,
    warmup: bool = True,
) -> Tuple[List[str], float]:
    """Sinh bản dịch bằng Greedy hoặc Beam Search và đo tổng thời gian giải mã.

    use_amp=None giữ hành vi cũ (bật autocast FP16 khi chạy CUDA); truyền False để giải mã
    FP32, giúp đo tốc độ cùng chế độ precision với Seq2seq.
    warmup=True chạy 1 câu khởi động trên CUDA trước khi bấm giờ (đồng nhất với Seq2seq).
    """
    model.eval()
    translations: List[Tuple[int, str]] = []

    it = iter(dataloader)
    first_batch = next(it, None)
    if first_batch is None:
        return [], 0.0

    amp_enabled = (device.type == "cuda") if use_amp is None else (use_amp and device.type == "cuda")
    ctx_factory = (lambda: torch.amp.autocast("cuda")) if amp_enabled else torch.no_grad

    with torch.no_grad():
        if warmup and device.type == "cuda":
            with ctx_factory():
                _decode_transformer_batch(
                    model,
                    first_batch["src"][:1].to(device),
                    first_batch["src_padding_mask"][:1].to(device),
                    decoding,
                    beam_size,
                    min(8, max_len),
                    alpha,
                )

        if device.type == "cuda":
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        for batch in itertools.chain([first_batch], it):
            src = batch["src"].to(device)
            src_mask = batch["src_padding_mask"].to(device)
            batch_ids = batch["ids"].tolist()

            with ctx_factory():
                generated_ids = _decode_transformer_batch(
                    model, src, src_mask, decoding, beam_size, max_len, alpha
                )

            for item_id, token_ids in zip(batch_ids, generated_ids.cpu().tolist()):
                text = tokenizer.decode(token_ids)
                translations.append((item_id, text))

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_time = time.perf_counter() - start_time

    # Sắp xếp đúng theo thứ tự dòng ID gốc để khớp với tệp tham chiếu reference
    translations.sort(key=lambda x: x[0])
    hypotheses = [text for _, text in translations]
    return hypotheses, elapsed_time


def compute_loss(
    model: Transformer,
    batch: Dict[str, torch.Tensor],
    criterion: nn.Module,
    device: torch.device,
    vocab_size: int,
) -> torch.Tensor:
    src = batch["src"].to(device)
    tgt_in = batch["tgt_in"].to(device)
    tgt_out = batch["tgt_out"].to(device)
    src_mask = batch["src_padding_mask"].to(device)
    tgt_pad_mask = batch["tgt_padding_mask"].to(device)
    tgt_causal_mask = batch["tgt_causal_mask"].to(device)

    logits = model(
        src=src,
        tgt_in=tgt_in,
        src_padding_mask=src_mask,
        tgt_padding_mask=tgt_pad_mask,
        tgt_causal_mask=tgt_causal_mask,
    )

    loss = criterion(logits.reshape(-1, vocab_size), tgt_out.reshape(-1))
    return loss


def train_epoch(
    model: Transformer,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupLRScheduler,
    criterion: nn.Module,
    device: torch.device,
    vocab_size: int,
    clip_grad_norm: float = 1.0,
    scaler: torch.amp.GradScaler = None,
    accum_steps: int = 1,
    max_steps: int = None,
) -> Tuple[float, int]:
    model.train()
    total_loss = 0.0
    total_tokens = 0
    step_count = 0
    total_batches = len(dataloader)
    target_steps = min(total_batches, max_steps) if max_steps is not None else total_batches
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(dataloader, 1):
        is_update_step = (step % accum_steps == 0) or (step >= target_steps)
        if scaler is not None:
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                loss = compute_loss(model, batch, criterion, device, vocab_size)
                loss_scaled = loss / accum_steps
            scaler.scale(loss_scaled).backward()
            if is_update_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                # Chỉ tăng lịch trình LR khi optimizer thật sự cập nhật (không bị AMP skip vì overflow)
                if scaler.get_scale() >= old_scale:
                    scheduler.step()
        else:
            loss = compute_loss(model, batch, criterion, device, vocab_size)
            loss_scaled = loss / accum_steps
            loss_scaled.backward()
            if is_update_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        # Count tokens for loss tracking
        non_pad_tokens = (batch["tgt_out"] != PAD).sum().item()
        total_loss += loss.item() * non_pad_tokens
        total_tokens += non_pad_tokens
        step_count += 1

        if step % 200 == 0 or (max_steps and step >= max_steps):
            running_loss = total_loss / max(1, total_tokens)
            print(f"  [{step}/{total_batches}] ({step/max(1, total_batches)*100:.1f}%) | Running Loss: {running_loss:.4f} | LR: {scheduler.rate():.6f}", flush=True)

        if max_steps and step_count >= max_steps:
            break

    avg_loss = total_loss / max(1, total_tokens)
    return avg_loss, step_count


@torch.no_grad()
def evaluate_dev_loss(
    model: Transformer,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    vocab_size: int,
    use_amp: bool = False,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch in dataloader:
        if use_amp and device.type == "cuda":
            with torch.amp.autocast("cuda"):
                loss = compute_loss(model, batch, criterion, device, vocab_size)
        else:
            loss = compute_loss(model, batch, criterion, device, vocab_size)
        non_pad_tokens = (batch["tgt_out"] != PAD).sum().item()
        total_loss += loss.item() * non_pad_tokens
        total_tokens += non_pad_tokens

    return total_loss / max(1, total_tokens)


def _restore_training(checkpoint, model, optimizer, scheduler, scaler, settings):
    """Khôi phục từ epoch đã ghi xong. Chấp nhận checkpoint best kiểu cũ."""
    required = {"epoch", "model_state_dict", "optimizer_state_dict", "scheduler_step_num",
                "config", "seed", "dev_bleu", "total_train_seconds"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError("Checkpoint thiếu trạng thái cần thiết để chạy tiếp.")
    if checkpoint["seed"] != settings["seed"]:
        raise ValueError("Seed không khớp checkpoint.")
    saved_config = {k: v for k, v in checkpoint["config"].items() if k != "max_epochs"}
    if saved_config != settings["config"]:
        raise ValueError("Cấu hình huấn luyện không khớp checkpoint.")

    if "resume_version" in checkpoint:
        if checkpoint["resume_version"] != 1 or checkpoint.get("settings") != settings:
            raise ValueError("Dữ liệu, tokenizer hoặc thiết lập chạy tiếp không khớp checkpoint.")
        epoch = checkpoint["epoch"]
        best = checkpoint["best"]
        history = checkpoint["history"]
        if (not history or history[-1]["epoch"] != epoch or not 1 <= best["epoch"] <= epoch
                or checkpoint["patience_counter"] != epoch - best["epoch"]):
            raise ValueError("Lịch sử, checkpoint tốt nhất và bộ đếm dừng sớm không khớp.")
        if scaler is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
    else:
        warnings.warn(
            "Checkpoint cũ chỉ lưu epoch tốt nhất, thiếu trạng thái RNG và AMP. "
            "Lượt chạy tiếp có thể khác huấn luyện liên tục.",
            RuntimeWarning,
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    for parameter, state in optimizer.state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            if key not in state or state[key].shape != parameter.shape:
                raise ValueError("Trạng thái Adam không khớp trọng số Transformer.")
    scheduler.step_num = checkpoint["scheduler_step_num"]
    for group in optimizer.param_groups:
        group["lr"] = scheduler.rate(scheduler.step_num + 1)


def _log_epoch(writer, row):
    writer.add_scalar("Loss/Train", row["train_loss"], row["epoch"])
    writer.add_scalar("Loss/Dev", row["dev_loss"], row["epoch"])
    writer.add_scalar("Metric/Dev_BLEU", row["dev_bleu"], row["epoch"])
    writer.add_scalar("Hyperparameters/Learning_Rate", row["learning_rate"], row["epoch"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train Transformer for English-Vietnamese NMT")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/transformer.json", help="Path to config JSON")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Data directory")
    parser.add_argument("--tokenizer-dir", type=Path, default=None, help="Tokenizer directory (default: <data-dir>/bpe)")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-steps-per-epoch", type=int, default=None, help="Limit steps for testing")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--tensorboard-dir", type=Path, default=None, help="Directory for TensorBoard logs")
    parser.add_argument("--decoding", type=str, default=None, choices=["greedy", "beam", "beam2", "beam4", "beam6"], help="Decoding strategy")
    parser.add_argument("--beam-size", type=int, default=None, help="Beam size for beam search (mặc định đọc từ config)")
    parser.add_argument("--length-penalty", type=float, default=None, help="Length penalty factor for beam search (mặc định đọc từ config)")
    parser.add_argument("--run-name", type=str, default=None, help="Tên tiền tố lưu checkpoint/kết quả (mặc định lấy theo tên file config)")
    parser.add_argument("--resume", action="store_true", help="Tiếp tục từ .last.pt hoặc checkpoint cũ đã lưu")
    args = parser.parse_args(argv)

    # Load configuration
    config = read_json(args.config)
    seed = args.seed
    exp_prefix = args.run_name or args.config.stem
    best_checkpoint_path = args.checkpoint_dir / f"{exp_prefix}-{seed}.pt"
    last_checkpoint_path = args.checkpoint_dir / f"{exp_prefix}-{seed}.last.pt"
    checkpoint = None
    if args.resume:
        resume_path = last_checkpoint_path if last_checkpoint_path.exists() else best_checkpoint_path
        if not resume_path.is_file():
            raise FileNotFoundError(f"--resume cần {last_checkpoint_path} hoặc {best_checkpoint_path}")
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint Transformer không hợp lệ.")
        if resume_path == last_checkpoint_path and checkpoint.get("resume_version") != 1:
            raise ValueError("Checkpoint .last.pt không hợp lệ.")
        if checkpoint.get("resumable") is False:
            raise FileNotFoundError(f"Thiếu {last_checkpoint_path}. File best dùng cho suy luận.")
    elif last_checkpoint_path.exists() or best_checkpoint_path.exists():
        raise FileExistsError("Checkpoint đã tồn tại. Dùng --resume hoặc chọn --checkpoint-dir mới.")
    set_seed(seed)

    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== MT-ANH-VIET: Huấn luyện Transformer ===", flush=True)
    print(f"Config: {args.config} (SHA256: {sha256(args.config)[:10]}...)", flush=True)
    print(f"Seed: {seed}", flush=True)
    print(f"Thiết bị: {device_name} ({device})", flush=True)

    # Load Datasets (chỉ tải Train và Dev trong lúc huấn luyện; khóa kiểm thử Test chạy riêng ở evaluate_model.py)
    tokenizer_dir = resolve_tokenizer_dir(args.data_dir, config, args.tokenizer_dir)
    print("\n--- Đang nạp dữ liệu và Tokenizer ---", flush=True)
    train_dataset = TranslationDataset(args.data_dir, "train", tokenizer_dir=tokenizer_dir)
    dev_dataset = TranslationDataset(args.data_dir, "dev", tokenizer_dir=tokenizer_dir)

    tokenizer = train_dataset.tokenizer
    vocab_size = len(tokenizer)
    if args.tokenizer_dir is None and "tokenizer_vocab_size" in config and vocab_size != config["tokenizer_vocab_size"]:
        raise ValueError(
            f"Kích thước từ vựng tokenizer ({vocab_size}) không khớp config['tokenizer_vocab_size'] "
            f"({config['tokenizer_vocab_size']}) tại {tokenizer_dir}."
        )
    print(f"Tokenizer: {tokenizer.metadata.get('algorithm', 'bpe')} ({tokenizer_dir})", flush=True)
    print(f"Kích thước từ vựng (Vocabulary): {vocab_size}", flush=True)
    print(f"Số cặp câu ban đầu - Train: {len(train_dataset):,}, Dev: {len(dev_dataset):,}", flush=True)

    # Filter outlier sentence lengths on train only (preserving >=99.7% of data, avoiding CUDA OOM)
    max_train_len = config.get("max_train_len", 128)
    if max_train_len is not None:
        initial_count = len(train_dataset.examples)
        filtered = [(e, item_id) for e, item_id in zip(train_dataset.examples, train_dataset.ids)
                    if len(e[0]) <= max_train_len and len(e[1]) <= max_train_len]
        train_dataset.examples = [f[0] for f in filtered]
        train_dataset.ids = [f[1] for f in filtered]
        print(f"Lọc câu dài (max_train_len={max_train_len}): Giữ lại {len(train_dataset):,}/{initial_count:,} cặp câu ({len(train_dataset)/initial_count*100:.2f}%)", flush=True)

    batch_size = args.batch_size or config.get("batch_size", 32)
    accum_steps = config.get("gradient_accumulation_steps", 2)
    print(f"Batch size: {batch_size} (Tích lũy gradient: {accum_steps} -> Batch hiệu dụng: {batch_size * accum_steps})", flush=True)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_batch)
    eval_batch_size = batch_size
    dev_loader = DataLoader(dev_dataset, batch_size=eval_batch_size, shuffle=False, collate_fn=collate_batch)

    # Initialize Transformer model
    model = Transformer(
        vocab_size=vocab_size,
        d_model=config.get("d_model", 256),
        nhead=config.get("nhead", 4),
        num_encoder_layers=config.get("num_encoder_layers", 3),
        num_decoder_layers=config.get("num_decoder_layers", 3),
        d_ff=config.get("dim_feedforward", 1024),
        dropout=config.get("dropout", 0.1),
        max_len=5000,
        share_embeddings=config.get("share_embeddings", True),
    ).to(device)

    total_params = model.count_parameters()
    print(f"Tổng số tham số mô hình: {total_params:,}", flush=True)

    # Optimizer, Criterion, Scheduler
    lr = config.get("lr", 0.0005)
    warmup_steps = config.get("warmup_steps", 4000)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)
    scheduler = WarmupLRScheduler(optimizer, d_model=config.get("d_model", 256), warmup_steps=warmup_steps, peak_lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=config.get("label_smoothing", 0.1))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # Reference paths for dev scoring
    from sacrebleu.metrics import BLEU
    bleu_scorer = BLEU(tokenize="13a", lowercase=False, smooth_method="exp", effective_order=False)
    dev_references = read_lines(args.data_dir / "references/dev.vi")

    max_epochs = args.epochs if args.epochs is not None else config.get("max_epochs", 30)
    if max_epochs < 1:
        raise ValueError("--epochs phải là số nguyên dương.")
    patience = config.get("patience", 4)
    clip_grad_norm = config.get("clip_grad_norm", 1.0)
    max_decode_len = config.get("max_len", 150)

    best_dev_bleu = -1.0
    best_epoch = 0
    patience_counter = 0

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    beam_size = args.beam_size if args.beam_size is not None else config.get("beam_size")
    length_penalty = float(args.length_penalty if args.length_penalty is not None else config.get("length_penalty", 0.6))
    if args.decoding is not None:
        decoding_strategy = args.decoding
    elif args.beam_size is not None:
        decoding_strategy = "greedy" if args.beam_size == 1 else f"beam{args.beam_size}"
    else:
        decoding_strategy = config.get("decoding", "greedy")
    if beam_size is None:
        beam_size = FIXED_BEAMS.get(decoding_strategy, 4)
    if isinstance(beam_size, bool) or not isinstance(beam_size, int) or beam_size < 1:
        raise ValueError("beam_size phải là số nguyên dương")
    if decoding_strategy in FIXED_BEAMS and beam_size != FIXED_BEAMS[decoding_strategy]:
        raise ValueError(f"--decoding {decoding_strategy} yêu cầu --beam-size {FIXED_BEAMS[decoding_strategy]} (nhận {beam_size})")

    suffix = f"-{decoding_strategy}" if decoding_strategy != "greedy" else ""
    dev_hyp_path = args.results_dir / f"{exp_prefix}-{seed}{suffix}.dev.txt"
    run_history_path = args.results_dir / f"{exp_prefix}-{seed}.history.json"
    latest_history_path = args.results_dir / "history.json"
    history: List[Dict[str, object]] = []

    settings = {
        "config": {k: v for k, v in config.items() if k != "max_epochs"},
        "seed": seed,
        "batch_size": batch_size,
        "max_steps_per_epoch": args.max_steps_per_epoch,
        "device": str(device),
        "decoding": decoding_strategy,
        "beam_size": beam_size,
        "length_penalty": length_penalty,
        "manifest_sha256": sha256(args.data_dir / "manifest.json"),
        "tokenizer_sha256": sha256(tokenizer_dir / "metadata.json"),
        "dev_reference_sha256": sha256(args.data_dir / "references/dev.vi"),
    }
    best = None
    total_train_seconds = 0.0
    start_epoch = 1
    if checkpoint is not None:
        _restore_training(checkpoint, model, optimizer, scheduler, scaler, settings)
        start_epoch = checkpoint["epoch"] + 1
        total_train_seconds = checkpoint["total_train_seconds"]
        patience_counter = checkpoint.get("patience_counter", 0)
        best = checkpoint.get("best")
        if best is None:
            best = {key: checkpoint[key] for key in (
                "model_state_dict", "epoch", "seed", "config", "dev_bleu",
                "scheduler_step_num", "total_train_seconds",
            )}
            best["resumable"] = False
        best_epoch = best["epoch"]
        best_dev_bleu = best["dev_bleu"]
        history = list(checkpoint.get("history") or [])
        if "resume_version" not in checkpoint and not history and run_history_path.is_file():
            history = [row for row in read_json(run_history_path) if row["epoch"] < start_epoch]
        if patience_counter >= patience:
            raise ValueError("Lượt chạy đã dừng sớm. Dùng checkpoint tốt nhất để đánh giá.")
        if max_epochs < start_epoch:
            raise ValueError(f"--epochs phải lớn hơn epoch đã lưu ({start_epoch - 1}).")
        if "resume_version" in checkpoint:
            # last là nguồn khôi phục nếu tiến trình bị ngắt giữa hai lần ghi.
            if not best_checkpoint_path.is_file() or best_epoch == checkpoint["epoch"]:
                save_checkpoint(best_checkpoint_path, best)
            write_json(run_history_path, history)
            write_json(latest_history_path, history)
        print(f"-> [RESUME] Đã nạp epoch {start_epoch - 1}, tốt nhất ở epoch {best_epoch}. "
              f"Tiếp tục từ epoch {start_epoch}, patience {patience_counter}/{patience}.", flush=True)

    tb_dir = args.tensorboard_dir or (args.results_dir / "tensorboard" / f"{exp_prefix}-{seed}")
    print(f"TensorBoard log directory: {tb_dir}", flush=True)
    with SummaryWriter(log_dir=str(tb_dir), purge_step=history[0]["epoch"] if history else None) as writer:
        for row in history:
            _log_epoch(writer, row)
        if checkpoint is not None and "resume_version" in checkpoint:
            restore_rng(checkpoint["rng_state"], device)
        # Tránh giữ thêm bản sao CPU của trọng số và optimizer sau khi nạp.
        del checkpoint

        last_epoch = start_epoch - 1
        stop_reason = "đạt giới hạn epoch"
        for epoch in range(start_epoch, max_epochs + 1):
            last_epoch = epoch
            epoch_start = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_start = time.perf_counter()

            train_loss, steps = train_epoch(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                criterion=criterion,
                device=device,
                vocab_size=vocab_size,
                clip_grad_norm=clip_grad_norm,
                scaler=scaler,
                accum_steps=accum_steps,
                max_steps=args.max_steps_per_epoch,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_seconds = time.perf_counter() - train_start
            total_train_seconds += train_seconds

            if device.type == "cuda":
                torch.cuda.empty_cache()

            dev_loss = evaluate_dev_loss(model, dev_loader, criterion, device, vocab_size, use_amp=(scaler is not None))

            # Generate predictions on dev for validation BLEU
            dev_hyps, _ = generate_translations(
                model=model,
                dataloader=dev_loader,
                tokenizer=tokenizer,
                device=device,
                max_len=max_decode_len,
                decoding=decoding_strategy,
                beam_size=beam_size,
                alpha=length_penalty,
            )
            dev_bleu = bleu_scorer.corpus_score(dev_hyps, [dev_references]).score

            epoch_duration = time.perf_counter() - epoch_start
            current_lr = float(scheduler.rate())
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(float(train_loss), 6),
                    "dev_loss": round(float(dev_loss), 6),
                    "dev_bleu": round(float(dev_bleu), 4),
                    "learning_rate": round(current_lr, 8),
                    "scheduler_step": int(scheduler.step_num),
                    "train_seconds": round(float(train_seconds), 3),
                    "steps": int(steps),
                }
            )
            improved = dev_bleu > best_dev_bleu
            if improved:
                best_dev_bleu = dev_bleu
                best_epoch = epoch
                patience_counter = 0
                best = {
                    "resumable": False,
                    "epoch": epoch,
                    "dev_bleu": dev_bleu,
                    "model_state_dict": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()},
                    "total_train_seconds": total_train_seconds,
                    "scheduler_step_num": scheduler.step_num,
                    "history": list(history),
                    "config": config,
                    "seed": seed,
                    "tokenizer_metadata_sha256": settings["tokenizer_sha256"],
                }
            else:
                patience_counter += 1

            save_checkpoint(last_checkpoint_path, {
                "resume_version": 1, "settings": settings,
                "epoch": epoch, "dev_bleu": dev_bleu,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_step_num": scheduler.step_num,
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "rng_state": capture_rng(device),
                "patience_counter": patience_counter,
                "best": best, "total_train_seconds": total_train_seconds,
                "history": history, "config": config, "seed": seed,
            })
            if improved:
                save_checkpoint(best_checkpoint_path, best)
                write_lines(dev_hyp_path, dev_hyps)
            write_json(run_history_path, history)
            write_json(latest_history_path, history)
            _log_epoch(writer, history[-1])
            writer.flush()

            print(
                f"Epoch {epoch:02d}/{max_epochs:02d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Dev Loss: {dev_loss:.4f} | "
                f"Dev BLEU: {dev_bleu:.2f} | "
                f"LR: {current_lr:.6f} | "
                f"Train: {train_seconds:.1f}s (Tổng epoch: {epoch_duration:.1f}s)",
                end="",
                flush=True,
            )

            if improved:
                print(" -> [Đã lưu checkpoint tốt nhất]", flush=True)
            else:
                print(f" -> (Patience: {patience_counter}/{patience})", flush=True)
                if patience_counter >= patience:
                    stop_reason = f"early stopping sau {patience} epoch liên tiếp không cải thiện BLEU dev"
                    print(f"\n[Early Stopping] Dev BLEU không cải thiện sau {patience} epoch liên tiếp.", flush=True)
                    break

            if device.type == "cuda":
                torch.cuda.empty_cache()

    print(
        f"\n=== Huấn luyện hoàn tất ở epoch {last_epoch}/{max_epochs} ({stop_reason}). "
        f"Checkpoint tốt nhất ở epoch {best_epoch}, BLEU dev = {best_dev_bleu:.2f}. ===",
        flush=True,
    )
    print(f"Lịch sử huấn luyện đã lưu tại: {latest_history_path} (và {run_history_path})", flush=True)

    # Load best checkpoint for final dev evaluation only (không tự chấm tập test trong lúc train)
    model.load_state_dict(best["model_state_dict"])
    model.eval()

    print("\n--- Đang sinh bản dịch cuối cùng trên tập Dev ---")
    dev_hyps, dev_decode_seconds = generate_translations(
        model, dev_loader, tokenizer, device, max_len=max_decode_len,
        decoding=decoding_strategy, beam_size=beam_size, alpha=length_penalty
    )
    write_lines(dev_hyp_path, dev_hyps)
    dev_speed = len(dev_hyps) / dev_decode_seconds if dev_decode_seconds > 0 else 0.0
    final_dev_bleu = bleu_scorer.corpus_score(dev_hyps, [dev_references]).score
    print(f"Dev: {len(dev_hyps)} câu sinh trong {dev_decode_seconds:.2f}s ({dev_speed:.1f} câu/giây)")
    print(f"[DEV SCORE] SacreBLEU: {final_dev_bleu:.2f} | Bản dịch: {dev_hyp_path}")
    print(f"Thời gian huấn luyện thuần: {total_train_seconds:.1f}s")
    print(
        f"Để khóa selection và chấm tập TEST chính thức, chạy: "
        f"python scripts/evaluate_model.py --checkpoint {best_checkpoint_path} --config {args.config} --seed {seed}",
        flush=True,
    )


if __name__ == "__main__":
    main()
