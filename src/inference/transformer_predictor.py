"""Chuẩn hóa suy luận Transformer và trích xuất Cross-Attention cho demo chung."""

from pathlib import Path

import torch

from src.data import ROOT, read_json, sha256, verify_manifest
from src.inference.beam_search import _validate_max_tokens as _check_max_tokens
from src.inference.predictor import (
    FIXED_BEAM_SIZES,
    VALID_DECODING_STRATEGIES,
    _validate_strategy_and_beam,
)
from src.models import Transformer
from src.tokenizer import BOS, EOS, PAD, load_tokenizer, resolve_tokenizer_dir


class TransformerPredictor:
    """Giữ mô hình Transformer và tokenizer trong bộ nhớ, trả cùng chuẩn kết quả với Seq2SeqPredictor."""

    def __init__(
        self,
        model: Transformer,
        tokenizer,
        max_new_tokens: int = 150,
        *,
        strategy: str = "beam4",
        beam_size: int = 4,
        alpha: float = 0.6,
    ) -> None:
        _check_max_tokens(max_new_tokens)
        _validate_strategy_and_beam(strategy, beam_size, alpha)
        if model.vocab_size != len(tokenizer):
            raise ValueError("Kích thước vocabulary của Transformer và tokenizer không khớp")
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.strategy = strategy
        self.beam_size = beam_size
        self.alpha = float(alpha)
        param = next(model.parameters(), None)
        self.device = param.device if param is not None else torch.device("cpu")

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        config_path: str | Path = ROOT / "configs/transformer.json",
        data_dir: str | Path = ROOT / "data",
        device: str | torch.device = "auto",
        tokenizer_dir: str | Path | None = None,
    ) -> "TransformerPredictor":
        """Nạp checkpoint Transformer và tokenizer tương ứng (BPE/SPM/Word) để phục vụ suy luận."""
        if str(device) == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("PyTorch hiện tại không dùng được CUDA")
        if device.type not in ("cpu", "cuda"):
            raise ValueError("TransformerPredictor hiện hỗ trợ CPU hoặc CUDA")

        checkpoint_path = Path(checkpoint_path)
        config_path = Path(config_path)
        data_dir = Path(data_dir)
        verify_manifest(data_dir)

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state_dict"), dict):
            raise ValueError("Checkpoint Transformer phải chứa model_state_dict hợp lệ")

        file_config = read_json(config_path) if config_path.is_file() else {}
        ckpt_config = checkpoint.get("config") if isinstance(checkpoint.get("config"), dict) else {}
        arch_config = ckpt_config if ckpt_config else file_config

        resolved_tokenizer_dir = resolve_tokenizer_dir(data_dir, arch_config, tokenizer_dir)
        actual_tok_hash = sha256(resolved_tokenizer_dir / "metadata.json")
        ckpt_tok_hash = checkpoint.get("tokenizer_metadata_sha256")
        if ckpt_tok_hash is not None and ckpt_tok_hash != actual_tok_hash:
            raise ValueError(
                f"Tokenizer không khớp checkpoint Transformer (checkpoint={ckpt_tok_hash[:12]}, "
                f"tokenizer_dir={actual_tok_hash[:12]})."
            )
        tokenizer = load_tokenizer(resolved_tokenizer_dir)

        model = Transformer(
            vocab_size=len(tokenizer),
            d_model=arch_config.get("d_model", 256),
            nhead=arch_config.get("nhead", 4),
            num_encoder_layers=arch_config.get("num_encoder_layers", 3),
            num_decoder_layers=arch_config.get("num_decoder_layers", 3),
            d_ff=arch_config.get("dim_feedforward", 1024),
            dropout=arch_config.get("dropout", 0.1),
            max_len=5000,
            share_embeddings=arch_config.get("share_embeddings", True),
        )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(device)
        model.eval()

        decoding_cfg = file_config if file_config else arch_config
        strategy = decoding_cfg.get("decoding", "beam4")
        if strategy not in VALID_DECODING_STRATEGIES:
            strategy = "beam4"
        beam_size = decoding_cfg.get("beam_size", FIXED_BEAM_SIZES.get(strategy, 4))
        alpha = float(decoding_cfg.get("alpha", decoding_cfg.get("length_penalty", 0.6)))
        max_new_tokens = int(decoding_cfg.get("max_len", 150))

        return cls(
            model,
            tokenizer,
            max_new_tokens=max_new_tokens,
            strategy=strategy,
            beam_size=beam_size,
            alpha=alpha,
        )

    @torch.no_grad()
    def translate(
        self,
        text: str,
        *,
        return_attention: bool = True,
        strategy: str | None = None,
        beam_size: int | None = None,
        alpha: float | None = None,
        max_new_tokens: int | None = None,
        hide_eos: bool = True,
    ) -> dict:
        """Dịch một câu tiếng Anh và trả về bản dịch kèm Cross-Attention tầng cuối (TB các heads)."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Hãy nhập một câu tiếng Anh không rỗng")

        effective_strategy = self.strategy if strategy is None else strategy
        if effective_strategy not in VALID_DECODING_STRATEGIES:
            raise ValueError(f"strategy phải thuộc {VALID_DECODING_STRATEGIES}")
        effective_beam_size = (
            beam_size
            if beam_size is not None
            else FIXED_BEAM_SIZES.get(effective_strategy, self.beam_size)
        )
        effective_alpha = self.alpha if alpha is None else alpha
        if effective_strategy != "greedy":
            _validate_strategy_and_beam(effective_strategy, effective_beam_size, effective_alpha)
        effective_max_tokens = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        _check_max_tokens(effective_max_tokens)

        src_ids = self.tokenizer.encode(text)
        src = torch.tensor([src_ids], dtype=torch.long, device=self.device)
        src_mask = torch.zeros_like(src, dtype=torch.bool, device=self.device)

        self.model.eval()
        if effective_strategy == "greedy":
            generated_ids = self.model.generate_greedy(
                src=src,
                src_padding_mask=src_mask,
                max_len=effective_max_tokens,
                bos_id=BOS,
                eos_id=EOS,
            )
        else:
            generated_ids = self.model.generate_beam_search(
                src=src,
                src_padding_mask=src_mask,
                beam_size=effective_beam_size,
                max_len=effective_max_tokens,
                alpha=float(effective_alpha),
                bos_id=BOS,
                eos_id=EOS,
            )

        raw_out = generated_ids[0].cpu().tolist()
        finished = EOS in raw_out[1:]
        if finished:
            clean_out = raw_out[: raw_out.index(EOS, 1) + 1]
        else:
            clean_out = [tok for tok in raw_out if tok != PAD]

        tgt_ids = clean_out[1:]
        attention = None
        if return_attention:
            if len(clean_out) > 1:
                clean_tensor = torch.tensor([clean_out], dtype=torch.long, device=self.device)
                cross_attns = self.model.get_cross_attention_weights(
                    src=src,
                    tgt_in=clean_tensor[:, :-1],
                    src_padding_mask=src_mask,
                )
                attention = cross_attns[-1][0].mean(dim=0).float().cpu()
            else:
                attention = torch.empty((0, len(src_ids)), dtype=torch.float32)

        disp_src_ids = list(src_ids)
        disp_tgt_ids = list(tgt_ids)
        if hide_eos:
            if disp_src_ids and disp_src_ids[-1] == EOS:
                disp_src_ids = disp_src_ids[:-1]
                if attention is not None and attention.size(1) > 0:
                    attention = attention[:, :-1]
            if disp_tgt_ids and disp_tgt_ids[-1] == EOS:
                disp_tgt_ids = disp_tgt_ids[:-1]
                if attention is not None and attention.size(0) > 0:
                    attention = attention[:-1, :]

        source_tokens = [self.tokenizer.tokens[i] for i in disp_src_ids]
        target_tokens = [self.tokenizer.tokens[i] for i in disp_tgt_ids]

        return {
            "translation": self.tokenizer.decode(clean_out),
            "source_tokens": source_tokens,
            "target_tokens": target_tokens,
            "attention": attention,
            "finished": finished,
            "decoding": effective_strategy,
            "beam_size": effective_beam_size if effective_strategy != "greedy" else None,
            "alpha": float(effective_alpha) if effective_strategy != "greedy" else None,
        }
