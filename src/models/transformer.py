"""Mô hình Transformer hoàn chỉnh cho bài toán Dịch máy Anh - Việt (MT-ANH-VIET - Đề tài 8).

Ghép nối các module:
- TransformerEncoder (src.models.encoder)
- TransformerDecoder (src.models.decoder)
- Đầu phát sinh xác suất từ vựng (Generator Linear Layer)
- Các thuật toán giải mã suy luận: Greedy Search và Beam Search.
"""

from typing import Optional, Tuple, List
import torch
import torch.nn as nn

from src.tokenizer import PAD, BOS, EOS
from src.models.embeddings import PositionalEncoding
from src.models.attention import MultiHeadAttention
from src.models.feedforward import PositionwiseFeedForward
from src.models.encoder import EncoderLayer, TransformerEncoder
from src.models.decoder import DecoderLayer, TransformerDecoder


class Transformer(nn.Module):
    """Mô hình Sequence-to-Sequence dựa hoàn toàn trên kiến trúc Transformer (Vaswani et al., 2017).

    Nguyên lý hoạt động tổng thể:
        1. Encode: Câu nguồn (tiếng Anh) đi qua TransformerEncoder tạo ra ma trận ngữ cảnh 'memory'.
        2. Decode: Câu đích (tiếng Việt) đi qua TransformerDecoder kết hợp với 'memory' qua Cross-Attention.
        3. Generator: Tầng Linear chiếu từ số chiều ẩn d_model (256) lên kích thước từ vựng vocab_size (8360)
           để tính phân phối xác suất của từ tiếp theo.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_len: int = 5000,
        share_embeddings: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.nhead = nhead

        # 1. Bộ mã hóa Encoder
        self.encoder = TransformerEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len,
        )

        # 2. Bộ giải mã Decoder
        self.decoder = TransformerDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_decoder_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len,
        )

        # Cơ chế chia sẻ trọng số tầng nhúng (Weight Sharing): Tiết kiệm tham số khi từ vựng dùng chung
        if share_embeddings:
            self.decoder.embedding = self.encoder.embedding

        # 3. Tầng phát sinh từ vựng (Generator Head)
        self.generator = nn.Linear(d_model, vocab_size)

        # Khởi tạo trọng số Xavier Uniform theo bài báo gốc
        self._init_parameters()

    def _init_parameters(self):
        """Khởi tạo trọng số ngẫu nhiên theo phân phối đều Xavier để gradient ổn định khi bắt đầu huấn luyện."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            self.encoder.embedding.weight[PAD].zero_()
            self.decoder.embedding.weight[PAD].zero_()

    def encode(self, src: torch.Tensor, src_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Mã hóa câu nguồn."""
        return self.encoder(src, src_padding_mask=src_padding_mask)

    def decode(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        src_padding_mask: Optional[torch.Tensor] = None,
        tgt_padding_mask: Optional[torch.Tensor] = None,
        tgt_causal_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Giải mã chuỗi đích với thông tin ngữ cảnh từ Encoder.

        Mặt nạ self-attention của Decoder luôn được chuẩn hóa về dạng 3D
        [batch_size, tgt_len, tgt_len]. Nếu truyền causal mask 2D [L, L] thẳng
        vào MultiHeadAttention, khi batch_size == L nó sẽ bị nhận nhầm thành
        padding mask [batch_size, k_len] và che sai vị trí.
        """
        bsz, tgt_len = tgt_in.shape
        combined_mask: Optional[torch.Tensor] = None
        if tgt_causal_mask is not None:
            causal = tgt_causal_mask.unsqueeze(0) if tgt_causal_mask.dim() == 2 else tgt_causal_mask
            combined_mask = causal.expand(bsz, tgt_len, tgt_len)
        if tgt_padding_mask is not None:
            padding = tgt_padding_mask.unsqueeze(1).expand(bsz, tgt_len, tgt_len)
            combined_mask = padding if combined_mask is None else (combined_mask | padding)

        return self.decoder(
            tgt=tgt_in,
            memory=memory,
            tgt_mask=combined_mask,
            memory_mask=src_padding_mask,
        )

    def forward(
        self,
        src: torch.Tensor,
        tgt_in: torch.Tensor,
        src_padding_mask: Optional[torch.Tensor] = None,
        tgt_padding_mask: Optional[torch.Tensor] = None,
        tgt_causal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Lan truyền tiến phục vụ huấn luyện (Training Forward Pass).

        Tham số:
            src: [batch_size, src_len]
            tgt_in: [batch_size, tgt_len] (chứa token BOS ở đầu, bỏ token cuối)
        Trả về:
            logits: [batch_size, tgt_len, vocab_size]
        """
        memory = self.encode(src, src_padding_mask=src_padding_mask)
        dec_out, _ = self.decode(
            tgt_in=tgt_in,
            memory=memory,
            src_padding_mask=src_padding_mask,
            tgt_padding_mask=tgt_padding_mask,
            tgt_causal_mask=tgt_causal_mask,
        )
        logits = self.generator(dec_out)
        return logits

    @torch.no_grad()
    def generate_greedy(
        self,
        src: torch.Tensor,
        src_padding_mask: Optional[torch.Tensor] = None,
        max_len: int = 150,
        bos_id: int = BOS,
        eos_id: int = EOS,
    ) -> torch.Tensor:
        """Giải mã tham lam tự hồi quy (Autoregressive Greedy Decoding).

        Tại mỗi bước thời gian t, chọn token có xác suất cao nhất: y_t = argmax P(y | y_{<t}, X).
        `max_len` là số token sinh tối đa (không tính BOS), giống `max_new_tokens=150`
        của Seq2seq greedy. PAD và BOS bị cấm khi câu chưa kết thúc; sau EOS chỉ điền PAD.
        """
        if max_len < 1:
            raise ValueError("max_len phải là số nguyên dương")
        self.eval()
        bsz = src.size(0)
        device = src.device

        memory = self.encode(src, src_padding_mask=src_padding_mask)
        generated = torch.full((bsz, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)

        for _ in range(max_len):
            tgt_len = generated.size(1)
            tgt_causal_mask = torch.ones(tgt_len, tgt_len, dtype=torch.bool, device=device).triu(1)

            dec_out, _ = self.decode(
                tgt_in=generated,
                memory=memory,
                src_padding_mask=src_padding_mask,
                tgt_padding_mask=None,
                tgt_causal_mask=tgt_causal_mask,
            )

            logits = self.generator(dec_out[:, -1:, :]).float()
            logits = self._block_special_tokens(logits, bos_id)
            next_tokens = logits.argmax(dim=-1)

            next_tokens = next_tokens.masked_fill(finished.unsqueeze(1), PAD)
            generated = torch.cat([generated, next_tokens], dim=1)

            finished = finished | (next_tokens.squeeze(1) == eos_id)
            if finished.all():
                break

        return generated

    @torch.no_grad()
    def generate_beam_search(
        self,
        src: torch.Tensor,
        src_padding_mask: Optional[torch.Tensor] = None,
        beam_size: int = 4,
        max_len: int = 150,
        alpha: float = 0.6,
        bos_id: int = BOS,
        eos_id: int = EOS,
    ) -> torch.Tensor:
        """Giải mã tìm kiếm chùm tia (Beam Search decoding) với chuẩn hóa độ dài GNMT.

        Công thức chuẩn hóa độ dài:
            LP(Y) = ((5 + |Y|) / 6) ^ alpha
            Score(Y, X) = log P(Y|X) / LP(Y)

        Chuỗi trả về dài tối đa `max_len + 1` token kể cả BOS, tức sinh tối đa
        `max_len` token mới (thống nhất hoàn toàn với `generate_greedy`).
        Beam chưa kết thúc bị cấm sinh PAD/BOS; chỉ beam đã gặp EOS mới được nối PAD.
        log_softmax luôn tính bằng float32 kể cả khi chạy dưới autocast.
        """
        if max_len < 1:
            raise ValueError("max_len phải là số nguyên dương")
        if beam_size <= 1:
            return self.generate_greedy(src, src_padding_mask=src_padding_mask, max_len=max_len, bos_id=bos_id, eos_id=eos_id)

        self.eval()
        bsz = src.size(0)
        device = src.device

        memory = self.encode(src, src_padding_mask=src_padding_mask)
        src_len = src.size(1)

        initial_tgt = torch.full((bsz, 1), bos_id, dtype=torch.long, device=device)
        tgt_causal_mask = torch.zeros((1, 1), dtype=torch.bool, device=device)

        dec_out, _ = self.decode(
            tgt_in=initial_tgt,
            memory=memory,
            src_padding_mask=src_padding_mask,
            tgt_padding_mask=None,
            tgt_causal_mask=tgt_causal_mask,
        )
        logits = self.generator(dec_out[:, -1, :])
        log_probs = self._block_special_tokens(torch.log_softmax(logits.float(), dim=-1), bos_id)

        topk_scores, topk_tokens = log_probs.topk(beam_size, dim=-1)

        memory = memory.unsqueeze(1).repeat(1, beam_size, 1, 1).view(bsz * beam_size, src_len, -1)
        if src_padding_mask is not None:
            src_padding_mask = src_padding_mask.unsqueeze(1).repeat(1, beam_size, 1).view(bsz * beam_size, src_len)

        init_bos = torch.full((bsz, beam_size, 1), bos_id, dtype=torch.long, device=device)
        sequences = torch.cat([init_bos, topk_tokens.unsqueeze(-1)], dim=-1).view(bsz * beam_size, 2)
        beam_scores = topk_scores.view(bsz * beam_size)
        is_finished = (sequences[:, -1] == eos_id)

        vocab_size = logits.size(-1)

        for step in range(2, max_len + 1):
            if is_finished.all():
                break

            tgt_len = sequences.size(1)
            tgt_causal_mask = torch.ones((tgt_len, tgt_len), dtype=torch.bool, device=device).triu(1)

            dec_out, _ = self.decode(
                tgt_in=sequences,
                memory=memory,
                src_padding_mask=src_padding_mask,
                tgt_padding_mask=None,
                tgt_causal_mask=tgt_causal_mask,
            )
            logits = self.generator(dec_out[:, -1, :])
            next_log_probs = self._block_special_tokens(torch.log_softmax(logits.float(), dim=-1), bos_id)

            if is_finished.any():
                pad_probs = torch.full_like(next_log_probs, float("-inf"))
                pad_probs[:, PAD] = 0.0
                next_log_probs = torch.where(is_finished.unsqueeze(1), pad_probs, next_log_probs)

            candidate_scores = beam_scores.unsqueeze(1) + next_log_probs
            candidate_scores = candidate_scores.view(bsz, beam_size * vocab_size)

            topk_scores, topk_indices = candidate_scores.topk(beam_size, dim=-1)

            prev_beam_indices = topk_indices // vocab_size
            next_tokens = topk_indices % vocab_size

            batch_offsets = (torch.arange(bsz, device=device) * beam_size).unsqueeze(1)
            flat_beam_indices = (batch_offsets + prev_beam_indices).view(-1)

            sequences = sequences[flat_beam_indices]
            next_tokens_flat = next_tokens.view(bsz * beam_size, 1)
            sequences = torch.cat([sequences, next_tokens_flat], dim=1)

            beam_scores = topk_scores.view(bsz * beam_size)
            is_finished = is_finished[flat_beam_indices] | (next_tokens_flat.squeeze(1) == eos_id)

        sequences = sequences.view(bsz, beam_size, -1)
        beam_scores = beam_scores.view(bsz, beam_size)

        lengths = (sequences != PAD).sum(dim=-1).float() - 1.0
        lengths = torch.clamp(lengths, min=1.0)
        length_penalty = ((5.0 + lengths) / 6.0) ** alpha
        normalized_scores = beam_scores / length_penalty

        best_beam_indices = normalized_scores.argmax(dim=-1)
        best_sequences = sequences[torch.arange(bsz, device=device), best_beam_indices]

        return best_sequences

    @staticmethod
    def _block_special_tokens(scores: torch.Tensor, bos_id: int = BOS) -> torch.Tensor:
        """Cấm PAD và BOS ở trục từ vựng cuối cùng (gán -inf) để không bao giờ được chọn khi đang sinh."""
        scores = scores.clone()
        scores[..., PAD] = float("-inf")
        scores[..., bos_id] = float("-inf")
        return scores

    @torch.no_grad()
    def get_cross_attention_weights(
        self,
        src: torch.Tensor,
        tgt_in: torch.Tensor,
        src_padding_mask: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        """Trích xuất ma trận Cross-Attention để trực quan hóa Attention Heatmap."""
        self.eval()
        tgt_len = tgt_in.size(1)
        tgt_causal_mask = torch.ones(tgt_len, tgt_len, dtype=torch.bool, device=src.device).triu(1)
        memory = self.encode(src, src_padding_mask=src_padding_mask)
        _, cross_attns = self.decode(
            tgt_in=tgt_in,
            memory=memory,
            src_padding_mask=src_padding_mask,
            tgt_padding_mask=None,
            tgt_causal_mask=tgt_causal_mask,
        )
        return cross_attns

    def count_parameters(self) -> int:
        """Đếm tổng số tham số có thể huấn luyện của mô hình."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
