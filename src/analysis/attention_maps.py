"""Vẽ và lưu heatmap attention của một câu dịch."""

from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure


def _attention_array(value: Any) -> np.ndarray:
    """Chuyển ma trận attention (Tensor hoặc mảng) thành NumPy trên CPU."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    matrix = np.asarray(value, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("Ma trận attention phải có đúng 2 chiều")
    if not np.isfinite(matrix).all():
        raise ValueError("Ma trận attention chứa giá trị NaN hoặc vô hạn")
    return matrix


def build_attention_figure(
    result: dict,
    *,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    cmap: str = "viridis",
    show_colorbar: bool = True,
) -> Figure:
    """Tạo heatmap từ kết quả của Seq2SeqPredictor.translate.

    Mỗi hàng của ma trận là một token đích; mỗi cột là một token nguồn.
    Hàm trả về Figure để có thể hiển thị trực tiếp trong Gradio hoặc lưu ảnh.
    """
    if not isinstance(result, dict):
        raise TypeError("result phải là dictionary từ predictor.translate()")

    source_tokens = result.get("source_tokens")
    target_tokens = result.get("target_tokens")
    attention = result.get("attention")
    if not isinstance(source_tokens, list) or not isinstance(target_tokens, list):
        raise ValueError("result cần có source_tokens và target_tokens dạng list")
    if attention is None:
        raise ValueError("Không có attention; hãy gọi translate(..., return_attention=True)")

    matrix = _attention_array(attention)
    expected_shape = (len(target_tokens), len(source_tokens))
    if matrix.shape != expected_shape:
        raise ValueError(
            f"Kích thước attention {matrix.shape} không khớp với token {expected_shape}"
        )

    if figsize is None:
        # Tăng kích thước theo số token và đặt giới hạn để ảnh không quá lớn.
        width = min(20.0, max(7.0, 0.38 * len(source_tokens)))
        height = min(16.0, max(4.0, 0.34 * len(target_tokens)))
        figsize = (width, height)

    # Figure độc lập không được pyplot giữ lại sau mỗi lần gọi Gradio.
    fig = Figure(figsize=figsize)
    ax = fig.subplots()
    if matrix.size == 0:
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "Không có token để hiển thị attention",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        if title is not None:
            ax.set_title(title)
        else:
            ax.set_title("Attention của câu dịch")
        fig.tight_layout()
        return fig

    image = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
    )
    tick_size = 8.8 if max(len(source_tokens), len(target_tokens)) <= 20 else 7.6
    ax.set_xticks(np.arange(len(source_tokens)))
    ax.set_xticklabels(
        source_tokens,
        rotation=42,
        ha="right",
        va="top",
        rotation_mode="anchor",
        fontsize=tick_size,
    )
    ax.set_yticks(np.arange(len(target_tokens)))
    ax.set_yticklabels(target_tokens, fontsize=tick_size)
    ax.set_xticks(np.arange(-0.5, len(source_tokens), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(target_tokens), 1), minor=True)
    ax.grid(which="minor", color="#e3eaf4", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False, top=False, right=False)
    ax.set_xlabel("Token nguồn (EN)", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Token đích (VI)", fontsize=9.2, fontweight="bold")

    chart_title = (
        result.get("translation") or "Attention của câu dịch"
        if title is None else title
    )
    if chart_title:
        ax.set_title(str(chart_title))
    if show_colorbar:
        fig.colorbar(image, ax=ax, label="Trọng số attention")
    fig.tight_layout()
    return fig


def save_attention_map(
    result: dict,
    output_path: str | Path,
    *,
    title: str | None = None,
    dpi: int = 160,
) -> Path:
    """Vẽ heatmap, lưu thành PNG và trả về đường dẫn ảnh."""
    if dpi <= 0:
        raise ValueError("dpi phải là số nguyên dương")

    path = Path(output_path)
    if path.suffix.lower() != ".png":
        path = path.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)

    figure = build_attention_figure(result, title=title)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
