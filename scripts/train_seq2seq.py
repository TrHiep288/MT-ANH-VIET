"""Huấn luyện Seq2seq, đánh giá greedy trên dev và theo dõi bằng TensorBoard."""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ROOT, read_json, read_lines, sha256, write_json, write_lines
from src.dataset import TranslationDataset, collate_batch
from src.evaluate import corpus_bleu
from src.inference.predictor import translate_batch
from src.models.seq2seq.model import Seq2Seq
from src.samplers import BucketBatchSampler
from src.tokenizer import PAD


LOG_TAGS = {
    "train_loss": "Loss/Train",
    "dev_loss": "Loss/Dev",
    "dev_bleu": "Metric/Dev_BLEU",
    "learning_rate": "Hyperparameters/Learning_Rate",
}


def parse_args(argv=None):
    """Mặc định train chính thức; mọi giới hạn tập nhỏ phải bật tường minh."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Mặc định configs/seq2seq.json; resume dùng cấu hình đã lưu")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, help="Thư mục lượt chạy; mặc định tạo mới trong ./runs")
    parser.add_argument("--log-root", type=Path, help="Ghi đè gốc TensorBoard; đường dẫn tương đối tính từ cwd")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int, help="Ghi đè max_epochs khi tạo lượt mới")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--no-amp", action="store_true", help="Tắt AMP để kiểm tra FP32")
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--resume", type=Path, help="Tiếp tục từ last.pt, không dùng best.pt")
    parser.add_argument("--stop-after-epoch", type=int,
                        help="Dừng sau epoch chỉ định để tiếp tục sau; không đổi max_epochs")
    parser.add_argument("--smoke-test", action="store_true", help="Chạy thử trên tập con, không phải thực nghiệm chính thức")
    parser.add_argument("--smoke-train-samples", type=int)
    parser.add_argument("--smoke-dev-samples", type=int)
    parser.add_argument("--smoke-max-length", type=int)
    parser.add_argument("--quiet", action="store_true", help="Ẩn thanh tiến trình từng batch")
    args = parser.parse_args(argv)
    for name in ("epochs", "batch_size", "cpu_threads", "stop_after_epoch",
                 "smoke_train_samples", "smoke_dev_samples", "smoke_max_length"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"{name} phải lớn hơn 0")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("seed phải nằm trong khoảng từ 0 đến 2**32 - 1")
    if args.learning_rate is not None and (
        not math.isfinite(args.learning_rate) or args.learning_rate <= 0
    ):
        parser.error("learning-rate phải hữu hạn và lớn hơn 0")
    limits = (args.smoke_train_samples, args.smoke_dev_samples, args.smoke_max_length)
    if any(value is not None for value in limits) and (not args.smoke_test or args.resume):
        parser.error("Giới hạn smoke chỉ dùng khi tạo lượt mới với --smoke-test")
    return args


def set_seed(seed):
    """Đặt seed; không cam kết kết quả giống bit giữa phần cứng khác nhau."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_config(config):
    """Kiểm tra các lựa chọn hiện được hỗ trợ và quy ước chung của nhóm."""
    train, data, batching = config["training"], config["data"], config["batching"]
    if config["model"] != "seq2seq" or train["optimizer"] != "adam":
        raise ValueError("Script yêu cầu mô hình seq2seq và optimizer adam")
    if (train["loss"] != "cross_entropy" or train["ignore_padding"] is not True
            or train["teacher_forcing_ratio"] != 1.0):
        raise ValueError("Cần cross entropy bỏ PAD và teacher forcing 1.0")
    if train["early_stopping_metric"] != "dev_bleu" or train["amp_dtype"] != "float16":
        raise ValueError("Chọn mô hình bằng dev_bleu, AMP dùng float16")
    for value in (train["learning_rate"], train["gradient_clip_norm"]):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Learning rate và ngưỡng gradient phải hữu hạn, lớn hơn 0")
    for value in (train["max_epochs"], train["early_stopping_patience"],
                  batching["batch_size"], batching["bucket_size_multiplier"]):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("Số epoch, patience và kích thước batch/bucket phải là số nguyên dương")
    if batching["strategy"] != "length_bucket" or batching["drop_last"] is not False:
        raise ValueError("Cần length_bucket và drop_last=false để giữ đủ mẫu")
    if batching["shuffle_eval"] is not False or not isinstance(batching["shuffle_train"], bool):
        raise ValueError("Dev phải giữ thứ tự; shuffle_train phải là bool")
    if not isinstance(train["amp"], bool):
        raise ValueError("training.amp phải là bool")
    if data["truncate"] is not False or data["vocab_size_source"] != "tokenizer":
        raise ValueError("Dùng vocabulary của tokenizer và không cắt câu")
    limit = data["max_train_length"]
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("max_train_length phải là null hoặc số nguyên dương")
    decoding, logging = config["decoding"], config["logging"]
    if (decoding["strategy"] != "greedy" or decoding["precision"] != "float32"
            or set(decoding["suppress_tokens"]) != {"<pad>", "<bos>"}):
        raise ValueError("Dev BLEU phải dùng greedy FP32 và chặn PAD/BOS")
    cap = decoding["max_new_tokens"]
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError("max_new_tokens phải là số nguyên dương")
    if (logging["backend"] != "tensorboard" or logging["log_every_epochs"] != 1
            or logging["step_unit"] != "epoch" or logging["tags"] != LOG_TAGS):
        raise ValueError("Cấu hình TensorBoard không khớp quy ước nhóm")
    if not isinstance(logging["log_root"], str) or not logging["log_root"].strip():
        raise ValueError("logging.log_root phải là đường dẫn không rỗng")


def _json_hash(value):
    """Hash đúng định dạng mà write_json dùng khi lưu config.json."""
    return hashlib.sha256((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")).hexdigest()


def _index_hash(indices):
    return hashlib.sha256(json.dumps(indices, separators=(",", ":")).encode()).hexdigest()


def build_loaders(data_dir, config, seed, device, smoke_settings=None):
    """Lọc train theo cấu hình; dev chính thức luôn đầy đủ và đúng thứ tự."""
    print("Đang nạp và mã hóa train...", flush=True)
    train_data = TranslationDataset(data_dir, "train")
    print("Đang nạp và mã hóa dev...", flush=True)
    dev_data = TranslationDataset(data_dir, "dev")
    references = read_lines(Path(data_dir) / "references/dev.vi")
    manifest = read_json(Path(data_dir) / "manifest.json")
    expected_ref = manifest["files"]["references/dev.vi"]
    if sha256(Path(data_dir) / "references/dev.vi") != expected_ref:
        raise ValueError("Reference dev đã thay đổi")
    if len(references) != len(dev_data):
        raise ValueError("Số reference dev không khớp dữ liệu dev")
    if smoke_settings is None and len(dev_data) != 1553:
        raise ValueError("Train chính thức yêu cầu đầy đủ 1.553 câu dev; dữ liệu nhỏ chỉ dùng --smoke-test")

    train_limit = config["data"]["max_train_length"]
    if smoke_settings:
        train_limit = min(train_limit or smoke_settings["max_length"], smoke_settings["max_length"])
    train_indices = [i for i, (src, tgt) in enumerate(train_data.examples)
                     if train_limit is None or max(len(src), len(tgt) - 1) <= train_limit]
    dev_indices = list(range(len(dev_data)))
    if smoke_settings:
        dev_indices = [i for i, (src, tgt) in enumerate(dev_data.examples)
                       if max(len(src), len(tgt) - 1) <= smoke_settings["max_length"]]
        train_indices = sorted(random.Random(seed).sample(
            train_indices, min(len(train_indices), smoke_settings["train_samples"])))
        dev_indices = sorted(random.Random(seed + 1).sample(
            dev_indices, min(len(dev_indices), smoke_settings["dev_samples"])))
    if not train_indices or not dev_indices:
        raise ValueError("Tập train hoặc dev rỗng sau khi chọn mẫu")
    train_subset, dev_subset = Subset(train_data, train_indices), Subset(dev_data, dev_indices)
    batching = config["batching"]
    sampler = BucketBatchSampler(
        train_subset, batch_size=batching["batch_size"],
        bucket_size_multiplier=batching["bucket_size_multiplier"],
        shuffle=batching["shuffle_train"], drop_last=False, seed=seed,
    )
    # Generator riêng giúp việc tạo iterator không tiêu thụ RNG của dropout.
    common = {"collate_fn": collate_batch, "num_workers": 0,
              "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_subset, batch_sampler=sampler,
                              generator=torch.Generator().manual_seed(seed), **common)
    dev_loader = DataLoader(dev_subset, batch_size=batching["batch_size"], shuffle=False,
                            drop_last=False, generator=torch.Generator().manual_seed(seed + 1), **common)
    selection = {
        "train_total": len(train_data), "train_used": len(train_indices),
        "train_indices_sha256": _index_hash(train_indices),
        "dev_total": len(dev_data), "dev_used": len(dev_indices),
        "dev_indices_sha256": _index_hash(dev_indices),
    }
    return (train_loader, dev_loader, sampler, train_data.tokenizer,
            [references[i] for i in dev_indices], [dev_data.ids[i] for i in dev_indices], selection)


def _batch_loss(model, batch, criterion, device):
    """Trả tổng loss và số token hợp lệ, không lấy trung bình theo batch."""
    count = int(batch["tgt_out"].ne(PAD).sum().item())
    if count == 0:
        raise ValueError("Batch không có token đích hợp lệ")
    inputs = {key: batch[key].to(device, non_blocking=True)
              for key in ("src", "tgt_in", "src_padding_mask")}
    logits = model(src_lengths=batch["src_lengths"], **inputs)
    target = batch["tgt_out"].to(device, non_blocking=True)
    loss_sum = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
    if not torch.isfinite(loss_sum).item():
        raise FloatingPointError("Loss không hữu hạn; dừng lượt chạy để kiểm tra")
    return loss_sum, count


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_one_epoch(model, loader, optimizer, scaler, criterion, device, clip_norm, quiet=False):
    """Train FP32/AMP; unscale trước khi clipping, đếm bước AMP bị bỏ qua."""
    model.train()
    total_loss, total_tokens, skipped_steps = 0.0, 0, 0
    max_grad_norm = None
    _synchronize(device)
    started = perf_counter()
    for batch in tqdm(loader, desc="Train", leave=False, disable=quiet):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            loss_sum, count = _batch_loss(model, batch, criterion, device)
            loss = loss_sum / count
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        # Khi AMP tràn gradient, GradScaler bỏ cập nhật và giảm scale để thử lại.
        norm = nn.utils.clip_grad_norm_(model.parameters(), clip_norm,
                                       error_if_nonfinite=not scaler.is_enabled()).item()
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped_steps += int(scaler.get_scale() < old_scale)
        if math.isfinite(norm):
            max_grad_norm = max(max_grad_norm or 0.0, norm)
        total_loss += loss_sum.detach().item()
        total_tokens += count
    if total_tokens == 0:
        raise ValueError("DataLoader train rỗng")
    _synchronize(device)
    return {"loss": total_loss / total_tokens, "tokens": total_tokens,
            "batches": len(loader), "optimizer_steps": len(loader) - skipped_steps,
            "amp_skipped_steps": skipped_steps, "max_gradient_norm_before_clip": max_grad_norm,
            "seconds": perf_counter() - started}


@torch.no_grad()
def evaluate_dev(model, loader, tokenizer, references, expected_ids, criterion,
                 device, max_new_tokens, quiet=False):
    """Tính dev loss FP32 và corpus BLEU từ greedy tự do trên toàn bộ loader."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        total_loss, total_tokens = 0.0, 0
        _synchronize(device)
        started = perf_counter()
        with torch.autocast(device_type=device.type, enabled=False):
            for batch in tqdm(loader, desc="Dev loss", leave=False, disable=quiet):
                loss_sum, count = _batch_loss(model, batch, criterion, device)
                total_loss += loss_sum.item()
                total_tokens += count
        if total_tokens == 0:
            raise ValueError("DataLoader dev rỗng")
        _synchronize(device)
        loss_seconds = perf_counter() - started

        hypotheses, ids = [], []
        unfinished = 0
        started = perf_counter()
        for batch in tqdm(loader, desc="Dev greedy", leave=False, disable=quiet):
            texts, decoded = translate_batch(
                model, tokenizer, batch["src"], batch["src_lengths"],
                batch["src_padding_mask"], max_new_tokens=max_new_tokens,
            )
            hypotheses.extend(texts)
            ids.extend(batch["ids"].tolist())
            unfinished += int((~decoded.finished).sum().item())
        _synchronize(device)
        decode_seconds = perf_counter() - started
        if ids != list(expected_ids) or len(hypotheses) != len(references):
            raise ValueError("Bản dịch dev thiếu câu hoặc sai thứ tự reference")
        bleu = corpus_bleu(hypotheses, references)
        if not math.isfinite(bleu["bleu"]):
            raise FloatingPointError("Dev BLEU không hữu hạn")
        return {"loss": total_loss / total_tokens, "tokens": total_tokens,
                "bleu": bleu["bleu"], "bleu_details": bleu, "sentences": len(hypotheses),
                "unfinished_sentences": unfinished, "loss_seconds": loss_seconds,
                "decode_seconds": decode_seconds}, hypotheses
    finally:
        for module, mode in modes:
            module.training = mode


def _capture_rng():
    """Lưu RNG bằng tensor và kiểu cơ bản để torch.load(weights_only=True) đọc được."""
    state = np.random.get_state()
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "numpy": {"name": state[0], "keys": state[1].tolist(), "position": state[2],
                      "has_gauss": state[3], "cached_gaussian": state[4]},
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng(state):
    random.setstate(state["python"])
    np_state = state["numpy"]
    np.random.set_state((np_state["name"], np.array(np_state["keys"], dtype=np.uint32),
                         np_state["position"], np_state["has_gauss"], np_state["cached_gaussian"]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Số thiết bị CUDA không khớp trạng thái RNG đã lưu")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def save_checkpoint(path, checkpoint):
    """Ghi file tạm rồi thay thế, giữ checkpoint trước nếu ghi chưa hoàn tất."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def _log_epoch(writer, row):
    for key, tag in LOG_TAGS.items():
        writer.add_scalar(tag, row[key], row["epoch"])
    writer.flush()


def main(argv=None):
    """Điều phối lượt mới hoặc tiếp tục từ ranh giới một epoch đã hoàn tất."""
    args = parse_args(argv)
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != 1
                or checkpoint.get("model") != "seq2seq"
                or checkpoint.get("resumable") is not True):
            raise ValueError("Chỉ tiếp tục từ last.pt có trạng thái huấn luyện đầy đủ")
        config = copy.deepcopy(checkpoint["config"])
        if _json_hash(config) != checkpoint["config_sha256"]:
            raise ValueError("Hash cấu hình checkpoint không hợp lệ")
        if args.config and read_json(args.config) != config:
            raise ValueError("Cấu hình resume phải khớp cấu hình đã lưu")
        seed = checkpoint["seed"]
        if args.seed is not None and args.seed != seed:
            raise ValueError("Không đổi seed khi resume")
        smoke_settings = checkpoint["run_metadata"]["smoke_settings"]
        if args.smoke_test and smoke_settings is None:
            raise ValueError("Không chuyển lượt chính thức thành smoke khi resume")
    else:
        config = copy.deepcopy(read_json(args.config or ROOT / "configs/seq2seq.json"))
        seed = args.seed if args.seed is not None else 42
        smoke_settings = None
        if args.smoke_test:
            smoke_settings = {"train_samples": args.smoke_train_samples or 16,
                              "dev_samples": args.smoke_dev_samples or 16,
                              "max_length": args.smoke_max_length or 32}

    # CLI được phép đặt cấu hình khi tạo mới; resume giữ nguyên thí nghiệm.
    for value, section, key in ((args.epochs, "training", "max_epochs"),
                                (args.batch_size, "batching", "batch_size"),
                                (args.learning_rate, "training", "learning_rate")):
        if value is not None:
            if checkpoint and value != config[section][key]:
                raise ValueError(f"Không đổi {key} khi resume")
            config[section][key] = value
    if args.no_amp:
        if checkpoint and config["training"]["amp"]:
            raise ValueError("Không đổi chế độ AMP khi resume")
        config["training"]["amp"] = False
    name = args.device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Không dùng được CUDA; kiểm tra môi trường GPU hoặc chọn --device cpu")
    device = torch.device(name)
    if device.type == "cpu" and config["training"]["amp"]:
        if checkpoint:
            raise ValueError("Checkpoint AMP cần resume trên CUDA")
        config["training"]["amp"] = False
    validate_config(config)
    training = config["training"]
    old_metadata = checkpoint["run_metadata"] if checkpoint else {}
    threads = args.cpu_threads or old_metadata.get("cpu_threads", 2)
    if checkpoint and threads != old_metadata["cpu_threads"]:
        raise ValueError("Không đổi cpu_threads khi resume")
    torch.set_num_threads(threads)
    set_seed(seed)
    start_epoch = checkpoint["epoch"] + 1 if checkpoint else 1
    if start_epoch > training["max_epochs"]:
        raise ValueError("Checkpoint đã hoàn tất số epoch tối đa")
    if checkpoint and checkpoint["bad_epochs"] >= training["early_stopping_patience"]:
        raise ValueError("Lượt chạy đã đạt điều kiện early stopping")
    if args.stop_after_epoch is not None and not start_epoch <= args.stop_after_epoch <= training["max_epochs"]:
        raise ValueError("stop-after-epoch phải nằm từ epoch tiếp theo đến max_epochs")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    stage = "smoke" if smoke_settings else "train"
    fresh_id = f"{stage}_seed{seed}_{stamp}"
    output_dir = (args.output_dir or (args.resume.resolve().parent if checkpoint
                                    else Path.cwd() / "runs" / f"seq2seq_{fresh_id}")).resolve()
    same_run = bool(checkpoint and output_dir == args.resume.resolve().parent)
    run_id = old_metadata["run_id"] if same_run else fresh_id
    if output_dir.exists():
        if not checkpoint:
            raise FileExistsError("Thư mục kết quả đã tồn tại; chọn thư mục mới hoặc --resume")
        if any(output_dir.iterdir()):
            existing = read_json(output_dir / "run.json")
            history_path = output_dir / "history.json"
            history_on_disk = read_json(history_path) if history_path.is_file() else []
            if (not same_run or existing["run_id"] != run_id
                    or history_on_disk != checkpoint["history"][:len(history_on_disk)]
                    or len(history_on_disk) > len(checkpoint["history"])):
                raise ValueError("Thư mục đích có kết quả khác checkpoint; chọn thư mục mới")

    loaded = build_loaders(args.data_dir, config, seed, device, smoke_settings)
    train_loader, dev_loader, sampler, tokenizer, references, dev_ids, selection = loaded
    identity = {"data_manifest_sha256": sha256(args.data_dir / "manifest.json"),
                "tokenizer_metadata_sha256": sha256(args.data_dir / "bpe/metadata.json"),
                "reference_sha256": sha256(args.data_dir / "references/dev.vi")}
    if checkpoint:
        if any(checkpoint[key] != value for key, value in identity.items()):
            raise ValueError("Dữ liệu, tokenizer hoặc reference đã đổi so với checkpoint")
        if checkpoint["vocab_size"] != len(tokenizer) or selection != old_metadata["selection"]:
            raise ValueError("Vocabulary hoặc tập mẫu đã đổi so với checkpoint")

    model = Seq2Seq(vocab_size=len(tokenizer), **config["architecture"]).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=training["amp"])
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
    if checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    history = copy.deepcopy(checkpoint["history"]) if checkpoint else []
    best_bleu = checkpoint["best_dev_bleu"] if checkpoint else -1.0
    bad_epochs = checkpoint["bad_epochs"] if checkpoint else 0
    best_state = checkpoint["best_model_state_dict"] if checkpoint else None
    best_metrics = checkpoint["best_metrics"] if checkpoint else None
    best_predictions = checkpoint["best_predictions"] if checkpoint else None
    train_seconds_total = checkpoint["train_seconds_total"] if checkpoint else 0.0
    global_step = checkpoint["global_step"] if checkpoint else 0
    log_root = args.log_root or Path(config["logging"]["log_root"])
    log_dir = log_root.resolve() / "seq2seq" / f"seed_{seed}" / run_id
    metadata = {"schema_version": 1, "run_id": run_id, "stage": stage, "seed": seed,
                "smoke_settings": smoke_settings, "selection": selection,
                "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
                "cpu_threads": threads, "amp_enabled": training["amp"],
                "parameters": sum(p.numel() for p in model.parameters()),
                "config_sha256": _json_hash(config), **identity,
                "tensorboard_log_dir": str(log_dir), "status": "running",
                "resumed_from": str(args.resume.resolve()) if checkpoint else None,
                "parent_run_id": old_metadata.get("run_id") if checkpoint and not same_run else None}
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "config.json", config)
    write_json(output_dir / "run.json", metadata)
    write_json(output_dir / "history.json", history)
    print(f"Chế độ={stage}, thiết bị={device}, AMP={training['amp']}, "
          f"train={selection['train_used']}/{selection['train_total']}, "
          f"dev={selection['dev_used']}/{selection['dev_total']}", flush=True)
    print(f"Kết quả: {output_dir}\nTensorBoard: {log_dir}", flush=True)

    def base_checkpoint():
        return {"schema_version": 1, "model": "seq2seq", "stage": stage, "seed": seed,
                "config": config, "config_sha256": metadata["config_sha256"],
                "vocab_size": len(tokenizer), **identity}

    def write_best():
        # best.pt chỉ dùng suy luận; last.pt lưu đủ trạng thái để resume.
        save_checkpoint(output_dir / "best.pt", {
            **base_checkpoint(), "resumable": False, "epoch": best_metrics["epoch"],
            "model_state_dict": best_state, "metrics": best_metrics,
        })
        write_lines(output_dir / "best_dev_predictions.txt", best_predictions)
        write_json(output_dir / "best_dev_metrics.json", {
            "record_type": "training_dev_metrics", "stage": stage,
            "epoch": best_metrics["epoch"], "dev": best_metrics["dev"],
            "checkpoint_sha256": sha256(output_dir / "best.pt"),
            "config_sha256": metadata["config_sha256"], **identity,
        })

    # Dựng lại best từ last để sửa cả trường hợp lần chạy cũ bị ngắt giữa hai lần lưu.
    if checkpoint:
        write_best()
    # Resume dựng lại biểu đồ từ lịch sử checkpoint, loại các điểm cũ để không lặp epoch.
    with SummaryWriter(log_dir=str(log_dir), purge_step=1 if checkpoint else None) as writer:
        if checkpoint:
            for row in history:
                _log_epoch(writer, row)
            _restore_rng(checkpoint["rng_state"])
        for epoch in range(start_epoch, training["max_epochs"] + 1):
            sampler.set_epoch(epoch - 1)
            train = train_one_epoch(model, train_loader, optimizer, scaler, criterion, device,
                                    training["gradient_clip_norm"], args.quiet)
            dev, predictions = evaluate_dev(
                model, dev_loader, tokenizer, references, dev_ids, criterion, device,
                config["decoding"]["max_new_tokens"], args.quiet,
            )
            train_seconds_total += train["seconds"]
            global_step += train["optimizer_steps"]
            row = {"epoch": epoch, "train_loss": train["loss"], "dev_loss": dev["loss"],
                   "dev_bleu": dev["bleu"], "learning_rate": optimizer.param_groups[0]["lr"],
                   "train": train, "dev": dev}
            history.append(row)
            improved = dev["bleu"] > best_bleu
            if improved:
                best_bleu, bad_epochs = dev["bleu"], 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best_metrics, best_predictions = copy.deepcopy(row), list(predictions)
                write_best()
            else:
                bad_epochs += 1
            status = "running"
            if bad_epochs >= training["early_stopping_patience"]:
                status = "early_stopped"
            elif epoch == training["max_epochs"]:
                status = "completed"
            elif args.stop_after_epoch == epoch:
                status = "stopped_by_limit"
            metadata.update(status=status, completed_epochs=epoch, best_epoch=best_metrics["epoch"],
                            best_dev_bleu=best_bleu, train_seconds_total=train_seconds_total)
            save_checkpoint(output_dir / "last.pt", {
                **base_checkpoint(), "resumable": True, "epoch": epoch,
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(), "rng_state": _capture_rng(),
                "history": history, "global_step": global_step, "bad_epochs": bad_epochs,
                "best_dev_bleu": best_bleu, "best_model_state_dict": best_state,
                "best_metrics": best_metrics, "best_predictions": best_predictions,
                "train_seconds_total": train_seconds_total, "run_metadata": metadata,
            })
            write_json(output_dir / "history.json", history)
            write_json(output_dir / "run.json", metadata)
            _log_epoch(writer, row)
            print(f"Epoch {epoch}: train_loss={row['train_loss']:.4f}, dev_loss={row['dev_loss']:.4f}, "
                  f"dev_BLEU={row['dev_bleu']:.2f}, best={best_bleu:.2f}, "
                  f"patience={bad_epochs}/{training['early_stopping_patience']}", flush=True)
            if status != "running":
                break
    print(f"Đã dừng: {metadata['status']}; best ở epoch {metadata['best_epoch']}. "
          f"Dùng best_dev_predictions.txt với src.evaluate score để xuất bản ghi đánh giá chuẩn.", flush=True)
    return output_dir


if __name__ == "__main__":
    main()
