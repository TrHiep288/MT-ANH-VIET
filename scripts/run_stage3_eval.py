"""Tự động chạy toàn bộ đánh giá Chặng 3 (Seed 42) trên cùng thiết bị GPU/CPU.

Quy trình thực hiện:
1. Kiểm tra dữ liệu, SHA-256 manifest/BPE và các checkpoint Seed 42.
2. Giải mã và chấm khóa `dev -> freeze -> test` cho Seq2seq (Greedy, Beam4)
   và Sweep `beam2`, `beam6` trên tập dev (FP32, CUDA warm-up).
3. Giải mã và chấm khóa `dev -> freeze -> test` cho Transformer (`h=4` Greedy/Beam4,
   `h=2`, `no_warmup`) và Sweep `beam2`, `beam6` trên tập dev (`--no-amp` FP32, warm-up).
4. Đồng bộ kết quả sang `reports/`, chạy tổng hợp bảng, phân tích lỗi và vẽ toàn bộ biểu đồ.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from typing import Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import read_json, verify_manifest


@dataclass(frozen=True)
class Seq2SeqSpec:
    name: str
    config_rel: str
    decoding: str
    dev_only: bool
    dev_report_name: str
    test_report_name: Optional[str] = None
    selection_report_name: Optional[str] = None
    dev_hyp_report_name: Optional[str] = None
    test_hyp_report_name: Optional[str] = None


@dataclass(frozen=True)
class TransformerSpec:
    run_stem: str
    ckpt_arg: str
    config_rel: str
    decoding: str
    dev_only: bool
    required: bool = True


SEQ2SEQ_SPECS = (
    Seq2SeqSpec(
        name="greedy",
        config_rel="configs/seq2seq.json",
        decoding="greedy",
        dev_only=False,
        dev_report_name="dev_score.json",
        test_report_name="test_score.json",
        selection_report_name="selection.json",
        dev_hyp_report_name="best_dev_predictions.txt",
        test_hyp_report_name="test_predictions.txt",
    ),
    Seq2SeqSpec(
        name="beam4",
        config_rel="configs/seq2seq_beam4.json",
        decoding="beam4",
        dev_only=False,
        dev_report_name="dev_beam4_score.json",
        test_report_name="test_beam4_score.json",
        selection_report_name="selection_beam4.json",
        dev_hyp_report_name="dev_beam4_predictions.txt",
        test_hyp_report_name="test_beam4_predictions.txt",
    ),
    Seq2SeqSpec(
        name="beam2",
        config_rel="configs/seq2seq_beam2.json",
        decoding="beam2",
        dev_only=True,
        dev_report_name="dev_beam2_score.json",
        dev_hyp_report_name="dev_beam2_predictions.txt",
    ),
    Seq2SeqSpec(
        name="beam6",
        config_rel="configs/seq2seq_beam6.json",
        decoding="beam6",
        dev_only=True,
        dev_report_name="dev_beam6_score.json",
        dev_hyp_report_name="dev_beam6_predictions.txt",
    ),
)

TRANSFORMER_SPECS = (
    TransformerSpec("transformer", "transformer", "configs/transformer.json", "greedy", False, True),
    TransformerSpec("transformer", "transformer", "configs/transformer_beam4.json", "beam4", False, True),
    TransformerSpec("transformer", "transformer", "configs/transformer_beam2.json", "beam2", True, True),
    TransformerSpec("transformer", "transformer", "configs/transformer_beam6.json", "beam6", True, True),
    TransformerSpec("transformer_h2", "transformer_h2", "configs/transformer_h2.json", "greedy", False, False),
    TransformerSpec("transformer_no_warmup", "transformer_no_warmup", "configs/transformer_no_warmup.json", "greedy", False, False),
)


def _run_cmd(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Đã chọn --device cuda nhưng PyTorch không thấy GPU CUDA.")
    return requested


def resolve_seq2seq_train_seconds(reports_dir: Path, run_dir: Path) -> Optional[float]:
    """Đọc tổng thời gian huấn luyện Seq2seq từ run.json hoặc test_score.json có sẵn."""
    for candidate, key in (
        (reports_dir / "run.json", "train_seconds_total"),
        (run_dir / "run.json", "train_seconds_total"),
        (reports_dir / "test_score.json", "train_seconds"),
        (run_dir / "test_score.json", "train_seconds"),
    ):
        if candidate.is_file():
            val = read_json(candidate).get(key)
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
    return None


def preflight_check(
    data_dir: Path,
    seq2seq_ckpt: Path,
    tr_ckpt: Path,
) -> None:
    """Xác minh dữ liệu và checkpoint bắt buộc trước khi chạy giải mã hàng loạt."""
    if not (data_dir / "manifest.json").is_file():
        raise FileNotFoundError(
            f"Thiếu {data_dir / 'manifest.json'}. Cần chép đủ thư mục data/ (gồm cả raw/, processed/, references/, bpe/)."
        )
    verify_manifest(data_dir)
    if not (data_dir / "bpe/metadata.json").is_file():
        raise FileNotFoundError(f"Thiếu {data_dir / 'bpe/metadata.json'}")
    if not seq2seq_ckpt.is_file():
        raise FileNotFoundError(f"Thiếu checkpoint Seq2seq: {seq2seq_ckpt}")
    if not tr_ckpt.is_file():
        raise FileNotFoundError(f"Thiếu checkpoint Transformer: {tr_ckpt}")


def run_seq2seq_eval(
    spec: Seq2SeqSpec,
    *,
    python_exe: str,
    data_dir: Path,
    checkpoint: Path,
    reports_dir: Path,
    work_dir: Path,
    batch_size: int,
    device: str,
    seed: int,
    train_seconds: Optional[float],
) -> None:
    """Chạy predict_seq2seq + src.evaluate cho một cấu hình và đồng bộ sang reports/."""
    stage_dir = work_dir / f"seq2seq_{spec.name}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    config_path = ROOT / spec.config_rel
    dev_hyp = stage_dir / f"{spec.name}.dev.txt"
    dev_metrics_path = stage_dir / f"{spec.name}.dev.metrics.json"
    dev_score_path = stage_dir / f"{spec.name}.dev.score.json"

    _run_cmd([
        python_exe, str(ROOT / "scripts/predict_seq2seq.py"),
        "--checkpoint", str(checkpoint),
        "--config", str(config_path),
        "--data-dir", str(data_dir),
        "--split", "dev",
        "--batch-size", str(batch_size),
        "--device", device,
        "--output", str(dev_hyp),
        "--metrics-output", str(dev_metrics_path),
        "--quiet",
    ])
    dev_metrics = read_json(dev_metrics_path)
    score_dev_cmd = [
        python_exe, "-m", "src.evaluate", "score",
        "--data-dir", str(data_dir),
        "--split", "dev",
        "--hyp", str(dev_hyp),
        "--model", "seq2seq",
        "--seed", str(seed),
        "--checkpoint", str(checkpoint),
        "--config", str(config_path),
        "--decoding", spec.decoding,
        "--parameters", str(dev_metrics["parameters"]),
        "--decode-seconds", repr(max(1e-9, float(dev_metrics["decode_seconds"]))),
        "--device", str(dev_metrics["device"]),
        "--output", str(dev_score_path),
    ]
    if train_seconds is not None:
        score_dev_cmd.extend(["--train-seconds", f"{train_seconds:.6f}"])
    _run_cmd(score_dev_cmd)

    shutil.copy2(dev_score_path, reports_dir / spec.dev_report_name)
    if spec.dev_hyp_report_name:
        shutil.copy2(dev_hyp, reports_dir / spec.dev_hyp_report_name)

    if spec.dev_only:
        return

    selection_path = stage_dir / f"{spec.name}.selection.json"
    _run_cmd([
        python_exe, "-m", "src.evaluate", "freeze",
        "--dev-results", str(dev_score_path),
        "--output", str(selection_path),
    ])

    test_hyp = stage_dir / f"{spec.name}.test.txt"
    test_metrics_path = stage_dir / f"{spec.name}.test.metrics.json"
    test_score_path = stage_dir / f"{spec.name}.test.score.json"
    _run_cmd([
        python_exe, str(ROOT / "scripts/predict_seq2seq.py"),
        "--checkpoint", str(checkpoint),
        "--config", str(config_path),
        "--data-dir", str(data_dir),
        "--split", "test",
        "--batch-size", str(batch_size),
        "--device", device,
        "--output", str(test_hyp),
        "--metrics-output", str(test_metrics_path),
        "--quiet",
    ])
    test_metrics = read_json(test_metrics_path)
    score_test_cmd = [
        python_exe, "-m", "src.evaluate", "score",
        "--data-dir", str(data_dir),
        "--split", "test",
        "--hyp", str(test_hyp),
        "--model", "seq2seq",
        "--seed", str(seed),
        "--checkpoint", str(checkpoint),
        "--config", str(config_path),
        "--decoding", spec.decoding,
        "--selection", str(selection_path),
        "--parameters", str(test_metrics["parameters"]),
        "--decode-seconds", repr(max(1e-9, float(test_metrics['decode_seconds']))),
        "--device", str(test_metrics["device"]),
        "--output", str(test_score_path),
    ]
    if train_seconds is not None:
        score_test_cmd.extend(["--train-seconds", f"{train_seconds:.6f}"])
    _run_cmd(score_test_cmd)

    if spec.test_report_name:
        shutil.copy2(test_score_path, reports_dir / spec.test_report_name)
    if spec.selection_report_name:
        shutil.copy2(selection_path, reports_dir / spec.selection_report_name)
    if spec.test_hyp_report_name:
        shutil.copy2(test_hyp, reports_dir / spec.test_hyp_report_name)


def run_transformer_eval(
    spec: TransformerSpec,
    *,
    python_exe: str,
    data_dir: Path,
    checkpoint: Path,
    results_dir: Path,
    reports_dir: Path,
    work_dir: Path,
    batch_size: int,
    device: str,
    seed: int,
) -> None:
    """Chạy evaluate_model.py (--no-amp FP32, warm-up) trong staging sạch rồi đồng bộ sang results/ và reports/."""
    stage_dir = work_dir / f"{spec.run_stem}_{spec.decoding}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        python_exe, str(ROOT / "scripts/evaluate_model.py"),
        "--checkpoint", str(checkpoint),
        "--config", str(ROOT / spec.config_rel),
        "--seed", str(seed),
        "--data-dir", str(data_dir),
        "--results-dir", str(stage_dir),
        "--decoding", spec.decoding,
        "--batch-size", str(batch_size),
        "--device", device,
        "--no-amp",
    ]
    if spec.dev_only:
        cmd.append("--dev-only")
    _run_cmd(cmd)

    results_dir.mkdir(parents=True, exist_ok=True)
    scores_out = reports_dir / "scores"
    selections_out = reports_dir / "selections"
    scores_out.mkdir(parents=True, exist_ok=True)
    selections_out.mkdir(parents=True, exist_ok=True)

    seed_str = str(seed)
    stem = (
        checkpoint.stem
        if checkpoint.stem == seed_str or checkpoint.stem.endswith((f"-{seed_str}", f"_{seed_str}"))
        else f"transformer-{seed_str}"
    )
    suffix = f"-{spec.decoding}" if spec.decoding != "greedy" else ""
    output_stem = f"{spec.run_stem}-{seed}{suffix}"

    dev_hyp = stage_dir / f"{stem}{suffix}.dev.txt"
    shutil.copy2(dev_hyp, results_dir / f"{output_stem}.dev.txt")
    dev_json = stage_dir / "runs" / f"{stem}{suffix}.dev.json"
    shutil.copy2(dev_json, scores_out / f"{output_stem}.dev.json")

    if not spec.dev_only:
        test_hyp = stage_dir / f"{stem}{suffix}.test.txt"
        shutil.copy2(test_hyp, results_dir / f"{output_stem}.test.txt")
        test_json = stage_dir / "runs" / f"{stem}{suffix}.test.json"
        sel_json = stage_dir / "selections" / f"{stem}{suffix}.json"
        shutil.copy2(test_json, scores_out / f"{output_stem}.test.json")
        shutil.copy2(sel_json, selections_out / f"{output_stem}.json")


def create_bundle_zip(bundle_path: Path, seq_reports: Path, tr_reports: Path, results_dir: Path) -> Path:
    """Đóng gói toàn bộ bảng, bản dịch, JSON và ảnh Chặng 3 (không gồm .pt/tensorboard)."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    patterns = [
        results_dir / "summary.md",
        results_dir / "runs.csv",
        ROOT / "reports/error_analysis.md",
        ROOT / "reports/error_analysis_stats.json",
    ]
    globs = [
        (results_dir, "*.txt"),
        (ROOT / "reports/figures", "*.png"),
        (seq_reports, "*"),
        (tr_reports / "scores", "**/*.json"),
        (tr_reports / "selections", "*.json"),
    ]
    files: list[Path] = [p for p in patterns if p.is_file()]
    for folder, pat in globs:
        if folder.is_dir():
            files.extend(
                p for p in sorted(folder.glob(pat))
                if p.is_file() and p.suffix not in {".pt", ".pth", ".ckpt"}
            )

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(set(files)):
            zf.write(path, arcname=str(path.relative_to(ROOT)).replace("\\", "/"))
    print(f"\nĐã đóng gói kết quả Chặng 3 ({len(set(files))} tệp): {bundle_path}", flush=True)
    return bundle_path


def run_stage3(args) -> None:
    device = resolve_device(args.device)
    seq_reports = ROOT / f"reports/seq2seq_b16_seed{args.seed}"
    seq2seq_ckpt = args.seq2seq_checkpoint or (ROOT / f"runs/seq2seq_b16_seed{args.seed}/best.pt")
    transformer_ckpt = args.transformer_checkpoint or (ROOT / f"checkpoints/transformer-{args.seed}.pt")
    transformer_h2_ckpt = args.transformer_h2_checkpoint or (ROOT / f"checkpoints/transformer_h2-{args.seed}.pt")
    transformer_no_warmup_ckpt = args.transformer_no_warmup_checkpoint or (ROOT / f"checkpoints/transformer_no_warmup-{args.seed}.pt")

    seq_run_dir = seq2seq_ckpt.parent
    tr_reports = ROOT / f"reports/transformer_seed{args.seed}"
    results_dir = ROOT / "results"

    preflight_check(args.data_dir, seq2seq_ckpt, transformer_ckpt)
    train_seconds = resolve_seq2seq_train_seconds(seq_reports, seq_run_dir)

    print(f"=== BẮT ĐẦU CHẶNG 3 (Seed {args.seed} | Device: {device} | Batch: {args.batch_size} | Precision: FP32) ===", flush=True)
    for spec in SEQ2SEQ_SPECS:
        run_seq2seq_eval(
            spec,
            python_exe=sys.executable,
            data_dir=args.data_dir,
            checkpoint=seq2seq_ckpt,
            reports_dir=seq_reports,
            work_dir=args.work_dir,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed,
            train_seconds=train_seconds,
        )

    ckpt_map = {
        "transformer": transformer_ckpt,
        "transformer_h2": transformer_h2_ckpt,
        "transformer_no_warmup": transformer_no_warmup_ckpt,
    }
    transformer_test_scores = []
    for spec in TRANSFORMER_SPECS:
        if args.skip_ablation and not spec.required:
            continue
        ckpt_path = ckpt_map[spec.ckpt_arg]
        if not ckpt_path.is_file():
            if spec.required:
                raise FileNotFoundError(f"Thiếu checkpoint bắt buộc: {ckpt_path}")
            print(f"-> Bỏ qua ablation {spec.ckpt_arg} vì không có {ckpt_path}", flush=True)
            continue
        run_transformer_eval(
            spec,
            python_exe=sys.executable,
            data_dir=args.data_dir,
            checkpoint=ckpt_path,
            results_dir=results_dir,
            reports_dir=tr_reports,
            work_dir=args.work_dir,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed,
        )
        if not spec.dev_only:
            suffix = f"-{spec.decoding}" if spec.decoding != "greedy" else ""
            transformer_test_scores.append(tr_reports / f"scores/{spec.run_stem}-{args.seed}{suffix}.test.json")

    if not args.skip_postprocess:
        test_jsons = [
            seq_reports / "test_score.json",
            seq_reports / "test_beam4_score.json",
            *transformer_test_scores,
        ]
        _run_cmd([sys.executable, str(ROOT / "scripts/summarize_results.py"), "--results", *map(str, test_jsons), "--output-dir", str(results_dir)])
        _run_cmd([
            sys.executable, str(ROOT / "scripts/summarize_results.py"),
            "--results", str(seq_reports / "test_score.json"), str(seq_reports / "test_beam4_score.json"),
            "--output-dir", str(seq_reports),
        ])
        if args.seed == 42:
            _run_cmd([sys.executable, str(ROOT / "scripts/error_analysis.py"), "--data-dir", str(args.data_dir)])
            _run_cmd([sys.executable, str(ROOT / "scripts/plot_week4_figures.py")])
            _run_cmd([
                sys.executable, str(ROOT / "scripts/plot_week5_figures.py"),
                "--checkpoint", str(transformer_ckpt), "--data-dir", str(args.data_dir),
                "--device", device, "--verify-predictions",
            ])
        else:
            print("-> Biểu đồ và phân tích lỗi của báo cáo chỉ dùng seed 42.", flush=True)

    if args.bundle_zip is not None:
        create_bundle_zip(args.bundle_zip, seq_reports, tr_reports, results_dir)

    print("\n=== HOÀN TẤT TOÀN BỘ CHẶNG 3 ===", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--seq2seq-checkpoint", type=Path, default=None)
    parser.add_argument("--transformer-checkpoint", type=Path, default=None)
    parser.add_argument("--transformer-h2-checkpoint", type=Path, default=None)
    parser.add_argument("--transformer-no-warmup-checkpoint", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "runs/stage3_eval")
    parser.add_argument("--bundle-zip", type=Path, default=None, help="Đóng gói tất cả kết quả nhỏ vào file zip để tải từ Colab về máy")
    parser.add_argument("--skip-postprocess", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true", help="Chỉ đánh giá hai checkpoint chính")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_stage3(parse_args())
