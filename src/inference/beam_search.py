"""Beam Search cho bộ giải mã Seq2seq LSTM với Bahdanau attention."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from src.models.seq2seq.model import Seq2Seq
from src.tokenizer import BOS, EOS, PAD


@dataclass
class BeamSearchResult:
    """Kết quả giải mã trên CPU, giữ thứ tự câu nguồn.

    token_ids: long [B, L], không chứa BOS; EOS được giữ nếu đã sinh.
        Các vị trí sau EOS được đệm bằng PAD.
    lengths: long [B], số token thật đã sinh, tính cả EOS.
    finished: bool [B], True nếu chuỗi tốt nhất đã kết thúc bằng EOS.
    attention: float [B, L, S] hoặc None; hàng sau EOS bằng 0.
    """

    token_ids: Tensor
    lengths: Tensor
    finished: Tensor
    attention: Tensor | None


def _validate_max_tokens(value: int) -> None:
    """Giới hạn giải mã phải là số nguyên dương, không chấp nhận bool."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("max_new_tokens phải là số nguyên lớn hơn 0")


def _validate_beam(beam_size: int, alpha: float) -> None:
    if isinstance(beam_size, bool) or not isinstance(beam_size, int) or beam_size < 1:
        raise ValueError("beam_size phải là số nguyên dương")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError("alpha phải là số thực không âm")
    if not math.isfinite(float(alpha)) or alpha < 0:
        raise ValueError("alpha phải là số thực hữu hạn không âm")


def _prepare_decode_inputs(
    model: Seq2Seq,
    src: Tensor,
    src_lengths: Tensor,
    src_padding_mask: Tensor | None,
    *,
    max_new_tokens: int,
    return_attention: bool,
) -> tuple[Tensor, Tensor, Tensor, torch.device]:
    """Kiểm tra đầu vào giải mã, tính mask nguồn và xác nhận mô hình FP32."""
    _validate_max_tokens(max_new_tokens)
    if not isinstance(return_attention, bool):
        raise ValueError("return_attention phải là True hoặc False")
    if src.ndim != 2 or src.size(0) == 0 or src.size(1) == 0:
        raise ValueError("src phải có kích thước [B, S] không rỗng")
    if src.dtype != torch.long:
        raise ValueError("src phải dùng kiểu torch.long")
    if src_lengths.shape != (src.size(0),) or src_lengths.dtype != torch.long:
        raise ValueError("src_lengths phải là torch.long [B]")

    lengths_cpu = src_lengths.detach().cpu()
    if (lengths_cpu < 1).any() or (lengths_cpu > src.size(1)).any():
        raise ValueError("Độ dài nguồn phải nằm trong khoảng từ 1 đến S")

    source_lengths = lengths_cpu.to(src.device)
    expected_mask = (
        torch.arange(src.size(1), device=src.device).unsqueeze(0)
        >= source_lengths.unsqueeze(1)
    )
    if not torch.equal(src.eq(PAD), expected_mask):
        raise ValueError("PAD phải nằm bên phải và khớp với src_lengths")
    if src_padding_mask is not None:
        if src_padding_mask.shape != src.shape or src_padding_mask.dtype != torch.bool:
            raise ValueError("src_padding_mask phải là bool [B, S]")
        if not torch.equal(src_padding_mask.to(src.device), expected_mask):
            raise ValueError("src_padding_mask không khớp với dữ liệu nguồn")

    last_tokens = src.gather(1, (source_lengths - 1).unsqueeze(1)).squeeze(1)
    if not last_tokens.eq(EOS).all():
        raise ValueError("Mỗi câu nguồn phải kết thúc bằng EOS trước phần padding")

    parameter = next(model.parameters(), None)
    if parameter is None or parameter.dtype != torch.float32:
        raise ValueError("Giải mã FP32 yêu cầu mô hình có trọng số torch.float32")
    device = parameter.device
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Giải mã hiện hỗ trợ thiết bị CPU hoặc CUDA")

    return src.to(device), lengths_cpu, expected_mask.to(device), device


@torch.no_grad()
def beam_search_decode(
    model: Seq2Seq,
    src: Tensor,
    src_lengths: Tensor,
    src_padding_mask: Tensor | None = None,
    *,
    beam_size: int = 4,
    max_new_tokens: int = 149,
    alpha: float = 0.6,
    return_attention: bool = False,
) -> BeamSearchResult:
    """Sinh chuỗi bằng Beam Search với GNMT length penalty.

    Encoder chạy một lần cho mỗi batch. Mỗi beam giữ một cặp trạng thái LSTM
    riêng; khi chọn token mới, các trạng thái và lịch sử attention được sắp
    xếp lại theo beam cha của ứng viên được chọn.

    Điểm trong quá trình mở rộng là tổng log-probability. Ở bước chọn chuỗi
    cuối, điểm được chuẩn hóa theo công thức GNMT:
        score / (((5 + length) / 6) ** alpha)
    length không tính BOS/PAD và có tính EOS.

    max_new_tokens đếm token sinh ra, không tính BOS. PAD/BOS bị chặn.
    Các beam đã gặp EOS được giữ nguyên điểm, rồi đệm PAD đến khi batch dừng.
    """
    _validate_beam(beam_size, alpha)
    src, lengths_cpu, source_mask, device = _prepare_decode_inputs(
        model,
        src,
        src_lengths,
        src_padding_mask,
        max_new_tokens=max_new_tokens,
        return_attention=return_attention,
    )
    batch_size, source_width = src.shape
    flat_beams = batch_size * beam_size

    training_modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.autocast(device_type=device.type, enabled=False):
            encoder_outputs, hidden, cell, projected_keys = model.encode(src, lengths_cpu)

            # Mỗi câu nguồn có beam_size bản sao encoder và trạng thái ban đầu.
            encoder_outputs = encoder_outputs.repeat_interleave(beam_size, dim=0)
            projected_keys = projected_keys.repeat_interleave(beam_size, dim=0)
            source_mask = source_mask.repeat_interleave(beam_size, dim=0)
            hidden = hidden.repeat_interleave(beam_size, dim=1)
            cell = cell.repeat_interleave(beam_size, dim=1)

            # Mỗi câu bắt đầu bằng một beam hợp lệ; các beam còn lại chưa hoạt động.
            beam_scores = torch.full(
                (batch_size, beam_size), float("-inf"), dtype=torch.float32, device=device
            )
            beam_scores[:, 0] = 0.0
            finished = torch.zeros((batch_size, beam_size), dtype=torch.bool, device=device)
            input_tokens = torch.full((flat_beams,), BOS, dtype=torch.long, device=device)
            sequences = torch.empty(
                (batch_size, beam_size, 0), dtype=torch.long, device=device
            )
            attention_history = (
                torch.empty(
                    (batch_size, beam_size, 0, source_width),
                    dtype=torch.float32,
                    device=device,
                )
                if return_attention
                else None
            )

            for _ in range(max_new_tokens):
                logits, next_hidden, next_cell, step_attention = model.decoder(
                    input_tokens=input_tokens,
                    hidden=hidden,
                    cell=cell,
                    encoder_outputs=encoder_outputs,
                    src_padding_mask=source_mask,
                    projected_keys=projected_keys,
                )
                if (
                    logits.ndim != 2
                    or logits.size(0) != flat_beams
                    or logits.size(1) <= max(PAD, BOS, EOS)
                ):
                    raise ValueError("Decoder phải trả logits [B*K, V] với đủ token đặc biệt")
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Logits chứa NaN hoặc giá trị vô cùng")
                if return_attention and step_attention.shape != (flat_beams, source_width):
                    raise ValueError("Decoder phải trả attention [B*K, S]")

                vocab_size = logits.size(1)
                masked_logits = logits.float().clone()
                masked_logits[:, PAD] = float("-inf")
                masked_logits[:, BOS] = float("-inf")
                log_probs = torch.log_softmax(masked_logits, dim=-1).view(
                    batch_size, beam_size, vocab_size
                )

                # Beam đã kết thúc chỉ được nối PAD với chi phí bằng 0.
                if finished.any():
                    log_probs = log_probs.masked_fill(finished.unsqueeze(-1), float("-inf"))
                    pad_scores = log_probs[:, :, PAD]
                    log_probs[:, :, PAD] = torch.where(
                        finished, torch.zeros_like(pad_scores), pad_scores
                    )

                candidates = (beam_scores.unsqueeze(-1) + log_probs).reshape(
                    batch_size, beam_size * vocab_size
                )
                next_scores, flat_indices = candidates.topk(beam_size, dim=-1)
                parent_beams = flat_indices // vocab_size
                next_tokens = flat_indices % vocab_size

                # Lấy trạng thái sau khi decoder đọc token trước, theo beam cha.
                offsets = (
                    torch.arange(batch_size, device=device).unsqueeze(1) * beam_size
                )
                flat_parents = (offsets + parent_beams).reshape(-1)
                hidden = next_hidden.index_select(1, flat_parents)
                cell = next_cell.index_select(1, flat_parents)

                if sequences.size(2):
                    parent_sequences = sequences.gather(
                        1,
                        parent_beams.unsqueeze(-1).expand(
                            batch_size, beam_size, sequences.size(2)
                        ),
                    )
                else:
                    parent_sequences = sequences
                sequences = torch.cat((parent_sequences, next_tokens.unsqueeze(-1)), dim=-1)

                parent_finished = finished.gather(1, parent_beams)
                finished = parent_finished | next_tokens.eq(EOS)
                beam_scores = next_scores
                input_tokens = next_tokens.masked_fill(finished, PAD).reshape(-1)

                if return_attention:
                    step_weights = step_attention.float().view(
                        batch_size, beam_size, source_width
                    )
                    selected_weights = step_weights.gather(
                        1,
                        parent_beams.unsqueeze(-1).expand(
                            batch_size, beam_size, source_width
                        ),
                    )
                    selected_weights = selected_weights.masked_fill(
                        parent_finished.unsqueeze(-1), 0.0
                    )
                    if attention_history is not None and attention_history.size(2):
                        parent_history = attention_history.gather(
                            1,
                            parent_beams[:, :, None, None].expand(
                                batch_size,
                                beam_size,
                                attention_history.size(2),
                                source_width,
                            ),
                        )
                    else:
                        parent_history = attention_history
                    if parent_history is not None:
                        attention_history = torch.cat(
                            (parent_history, selected_weights.unsqueeze(2)), dim=2
                        )

                if finished.all():
                    break

            lengths = sequences.ne(PAD).sum(dim=-1)
            penalty_lengths = lengths.float().clamp_min(1.0)
            length_penalty = ((5.0 + penalty_lengths) / 6.0).pow(float(alpha))
            normalized_scores = beam_scores / length_penalty
            best_beams = normalized_scores.argmax(dim=1)
            batch_indices = torch.arange(batch_size, device=device)

            best_tokens = sequences[batch_indices, best_beams]
            best_lengths = lengths[batch_indices, best_beams]
            best_finished = finished[batch_indices, best_beams]
            best_attention = (
                attention_history[batch_indices, best_beams]
                if attention_history is not None
                else None
            )

            return BeamSearchResult(
                token_ids=best_tokens.cpu(),
                lengths=best_lengths.cpu(),
                finished=best_finished.cpu(),
                attention=best_attention.cpu() if best_attention is not None else None,
            )
    finally:
        for module, was_training in training_modes:
            module.training = was_training
