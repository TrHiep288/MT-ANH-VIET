"""Dịch greedy theo lô và nạp mô hình Seq2seq từ checkpoint."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from src.data import ROOT, sha256
from src.models.seq2seq.model import Seq2Seq
from src.tokenizer import BOS, EOS, PAD, SharedTokenizer


@dataclass
class GreedyResult:
    """Kết quả trên CPU, giữ nguyên thứ tự câu đầu vào.

    token_ids: long [B, L], không chứa BOS, có EOS nếu đã kết thúc.
        Các bước sau EOS của câu ngắn được đệm bằng PAD.
    lengths: long [B], số token đã sinh, tính cả EOS nếu có.
    finished: bool [B], True khi câu đã sinh EOS; False nếu chạm giới hạn.
    attention: [B, L, S] hoặc None; hàng sau EOS bằng 0.
        Hàng sinh EOS vẫn được giữ để khớp với token_ids.
    """

    token_ids: Tensor
    lengths: Tensor
    finished: Tensor
    attention: Tensor | None


def _check_max_tokens(value: int) -> None:
    """Giới hạn giải mã phải là số nguyên dương, không chấp nhận bool."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("max_new_tokens phải là số nguyên lớn hơn 0")


@torch.no_grad()
def greedy_decode(
    model: Seq2Seq,
    src: Tensor,
    src_lengths: Tensor,
    src_padding_mask: Tensor | None = None,
    *,
    max_new_tokens: int = 150,
    return_attention: bool = False,
) -> GreedyResult:
    """Tự sinh token từ câu nguồn, không sử dụng tgt_in hoặc bản dịch đúng.

    src: long [B, S], có EOS và padding bên phải.
    src_lengths: long [B], tính cả EOS, không tính PAD.
    src_padding_mask: bool [B, S], True tại PAD; có thể tự suy ra nếu bỏ qua.

    Đầu vào được chuyển đến thiết bị của mô hình, độ dài giữ trên CPU.
    Giải mã bằng FP32, tắt dropout và gradient trong phạm vi lời gọi.
    Các cờ train/eval ban đầu được khôi phục cả khi có lỗi.
    """
    _check_max_tokens(max_new_tokens)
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

    # Đối chiếu độ dài và padding một lần trước vòng giải mã.
    source_lengths = lengths_cpu.to(src.device)
    expected_mask = torch.arange(src.size(1), device=src.device).unsqueeze(0) >= source_lengths.unsqueeze(1)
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
    src = src.to(device)
    source_mask = expected_mask.to(device)

    # Lưu cờ của từng lớp, kể cả khi các lớp đang có chế độ khác nhau.
    training_modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        # Giữ FP32 ngay cả khi bên gọi đang ở trong vùng autocast để train AMP.
        with torch.autocast(device_type=device.type, enabled=False):
            encoder_outputs, hidden, cell, keys = model.encode(src, lengths_cpu)
            batch_size = src.size(0)
            input_tokens = torch.full((batch_size,), BOS, dtype=torch.long, device=device)
            finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
            generated_lengths = torch.zeros(batch_size, dtype=torch.long, device=device)
            token_steps: list[Tensor] = []
            attention_steps: list[Tensor] = []

            for _ in range(max_new_tokens):
                logits, hidden, cell, weights = model.decoder(
                    input_tokens=input_tokens,
                    hidden=hidden,
                    cell=cell,
                    encoder_outputs=encoder_outputs,
                    src_padding_mask=source_mask,
                    projected_keys=keys,
                )
                if logits.ndim != 2 or logits.size(0) != batch_size or logits.size(1) <= EOS:
                    raise ValueError("Decoder phải trả logits [B, V] với đủ token đặc biệt")
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Logits chứa NaN hoặc giá trị vô cùng")

                # Argmax trên logits tương đương argmax sau softmax.
                # Sao chép để không thay đổi tensor mà Decoder trả về.
                logits = logits.float().clone()
                logits[:, PAD] = float("-inf")
                logits[:, BOS] = float("-inf")
                active = ~finished
                next_tokens = logits.argmax(dim=-1).masked_fill(finished, PAD)
                token_steps.append(next_tokens)
                generated_lengths += active.long()
                if return_attention:
                    # Giữ hàng ứng với EOS, chỉ xóa các hàng sau khi đã kết thúc.
                    attention_steps.append(weights.float().masked_fill(~active.unsqueeze(1), 0.0))
                finished = finished | (active & next_tokens.eq(EOS))
                input_tokens = next_tokens.masked_fill(finished, PAD)
                if finished.all():
                    break

            return GreedyResult(
                token_ids=torch.stack(token_steps, dim=1).cpu(),
                lengths=generated_lengths.cpu(),
                finished=finished.cpu(),
                attention=torch.stack(attention_steps, dim=1).cpu() if return_attention else None,
            )
    finally:
        for module, was_training in training_modes:
            module.training = was_training


def translate_batch(
    model: Seq2Seq,
    tokenizer: SharedTokenizer,
    src: Tensor,
    src_lengths: Tensor,
    src_padding_mask: Tensor | None = None,
    *,
    max_new_tokens: int = 150,
    return_attention: bool = False,
) -> tuple[list[str], GreedyResult]:
    """Trả danh sách câu dịch và kết quả giải mã, cùng thứ tự nguồn.

    Script train có thể gom danh sách câu dịch của mọi batch để chấm một lần
    trên toàn bộ dev. Tokenizer loại token điều khiển và ghép lại BPE.
    """
    result = greedy_decode(
        model, src, src_lengths, src_padding_mask,
        max_new_tokens=max_new_tokens, return_attention=return_attention,
    )
    translations = [
        tokenizer.decode(row[:length].tolist())
        for row, length in zip(result.token_ids, result.lengths.tolist())
    ]
    return translations, result


class Seq2SeqPredictor:
    """Giữ mô hình và tokenizer để dịch nhiều câu, dùng lại cho Gradio."""

    def __init__(
        self, model: Seq2Seq, tokenizer: SharedTokenizer, max_new_tokens: int = 150
    ) -> None:
        _check_max_tokens(max_new_tokens)
        if (
            model.encoder.embedding.num_embeddings != len(tokenizer)
            or model.decoder.embedding.num_embeddings != len(tokenizer)
            or model.decoder.output_projection.out_features != len(tokenizer)
        ):
            raise ValueError("Kích thước vocabulary của mô hình và tokenizer không khớp")
        if model.encoder.embedding.padding_idx != PAD or model.decoder.embedding.padding_idx != PAD:
            raise ValueError("Mô hình phải sử dụng PAD có mã 0")
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        data_dir: str | Path = ROOT / "data",
        device: str | torch.device = "auto",
    ) -> "Seq2SeqPredictor":
        """Nạp checkpoint theo hợp đồng sẽ dùng chung với script train.

        Các khóa bắt buộc: schema_version=1, model='seq2seq', config,
        vocab_size, model_state_dict, data_manifest_sha256 và
        tokenizer_metadata_sha256. config chứa architecture và decoding.
        Trạng thái optimizer nếu có không được dùng cho suy luận.
        """
        if str(device) == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("PyTorch hiện tại không dùng được CUDA")
        if device.type not in ("cpu", "cuda"):
            raise ValueError("Predictor hiện hỗ trợ CPU hoặc CUDA")

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != 1:
            raise ValueError("Checkpoint phải là dictionary có schema_version=1")
        if checkpoint.get("model") != "seq2seq":
            raise ValueError("Checkpoint không thuộc mô hình seq2seq")
        config = checkpoint.get("config")
        if not isinstance(config, dict) or not isinstance(config.get("architecture"), dict):
            raise ValueError("Checkpoint thiếu cấu hình architecture")
        if config.get("model") != "seq2seq":
            raise ValueError("Cấu hình nhúng trong checkpoint không thuộc seq2seq")
        decoding = config.get("decoding")
        if not isinstance(decoding, dict):
            raise ValueError("Checkpoint thiếu cấu hình decoding")
        if decoding.get("strategy") != "greedy" or decoding.get("precision") != "float32":
            raise ValueError("Predictor yêu cầu cấu hình giải mã greedy FP32")
        suppress_tokens = decoding.get("suppress_tokens")
        if not isinstance(suppress_tokens, list) or set(suppress_tokens) != {"<pad>", "<bos>"}:
            raise ValueError("Cấu hình phải chặn đúng hai token PAD và BOS")

        data_dir = Path(data_dir)
        tokenizer = SharedTokenizer(data_dir / "bpe")
        if checkpoint.get("vocab_size") != len(tokenizer):
            raise ValueError("Vocabulary trong checkpoint không khớp với tokenizer")
        if checkpoint.get("tokenizer_metadata_sha256") != sha256(data_dir / "bpe/metadata.json"):
            raise ValueError("Checkpoint được tạo với tokenizer khác")
        data_hash = sha256(data_dir / "manifest.json")
        if (checkpoint.get("data_manifest_sha256") != data_hash
                or tokenizer.metadata.get("data_manifest_sha256") != data_hash):
            raise ValueError("Checkpoint, tokenizer và dữ liệu không cùng bản chuẩn bị")
        if not isinstance(checkpoint.get("model_state_dict"), dict):
            raise ValueError("Checkpoint thiếu model_state_dict")

        model = Seq2Seq(vocab_size=len(tokenizer), **config["architecture"])
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(device=device, dtype=torch.float32)
        model.eval()
        return cls(model, tokenizer, max_new_tokens=decoding.get("max_new_tokens"))

    def translate(self, text: str, *, return_attention: bool = True) -> dict:
        """Dịch một câu và chuẩn bị nhãn BPE cho phần vẽ heatmap.

        Kết quả gồm translation, source_tokens, target_tokens, attention và
        finished. Ma trận attention trên CPU có hàng ứng với token đích,
        cột ứng với token nguồn; đã bỏ EOS/PAD ở cả hai phía.
        Các cột còn lại giữ nguyên trọng số, không chuẩn hóa lại sau khi bỏ EOS.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Hãy nhập một câu tiếng Anh không rỗng")
        source_ids = self.tokenizer.encode(text)
        src = torch.tensor([source_ids], dtype=torch.long)
        lengths = torch.tensor([len(source_ids)], dtype=torch.long)
        translations, result = translate_batch(
            self.model, self.tokenizer, src, lengths,
            max_new_tokens=self.max_new_tokens, return_attention=return_attention,
        )
        target_ids = result.token_ids[0, :int(result.lengths[0])].tolist()
        finished = bool(result.finished[0])
        if finished:
            target_ids = target_ids[:-1]
        source_tokens = [self.tokenizer.tokens[index] for index in source_ids[:-1]]
        target_tokens = [self.tokenizer.tokens[index] for index in target_ids]
        attention = None
        if result.attention is not None:
            attention = result.attention[0, :len(target_tokens), :len(source_tokens)]
        return {
            "translation": translations[0],
            "source_tokens": source_tokens,
            "target_tokens": target_tokens,
            "attention": attention,
            "finished": finished,
        }
