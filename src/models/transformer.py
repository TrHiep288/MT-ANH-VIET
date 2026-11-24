"""Cài đặt kiến trúc mô hình Transformer cho bài toán Dịch máy Anh - Việt.

Thiết kế và triển khai cho đồ án MT-ANH-VIET (Môn Học sâu - Đề tài 8).
Kiến trúc bám sát bản Proposal đã nộp:
- 3 tầng Encoder, 3 tầng Decoder
- d_model = 256, nhead = 4, d_ff = 1024, dropout = 0.1
- Mã hóa vị trí Sinusoidal Positional Encoding
- Cơ chế Scaled Dot-Product Multi-Head Attention
- Kết nối phần dư (Residual connections) & Chuẩn hóa tầng (Layer Normalization)
- Xử lý mặt nạ (Masking) tương thích chuẩn với src.dataset.collate_batch
"""

import math
from typing import Optional, Tuple, List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tokenizer import PAD, BOS, EOS


class PositionalEncoding(nn.Module):
    """Mã hóa vị trí hình sin (Sinusoidal Positional Encoding) có khả năng tự động mở rộng độ dài."""

    def __init__(self, d_model: int = 256, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)

        pe = self._build_pe(max_len, d_model)
        self.register_buffer("pe", pe)

    @staticmethod
    def _build_pe(max_len: int, d_model: int) -> torch.Tensor:
        """Xây dựng ma trận mã hóa vị trí theo công thức của Vaswani et al. (2017)."""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Tham số:
            x: Tensor đầu vào có kích thước [batch_size, seq_len, d_model]
        """
        seq_len = x.size(1)
        # Nếu chuỗi đầu vào dài hơn bộ đệm hiện tại, tự động cấp phát ma trận PE mới lớn hơn
        if seq_len > self.pe.size(1):
            new_max = max(seq_len + 500, self.pe.size(1) * 2)
            self.pe = self._build_pe(new_max, self.d_model).to(device=x.device, dtype=self.pe.dtype)

        x = x + self.pe[:, :seq_len, :].to(dtype=x.dtype, device=x.device)
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """Cơ chế chú ý đa đầu (Scaled Dot-Product Multi-Head Attention), có trích xuất ma trận trọng số chú ý."""

    def __init__(self, d_model: int = 256, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0, f"d_model ({d_model}) phải chia hết cho số đầu nhead ({nhead})"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tham số:
            q: Tensor truy vấn Query [batch_size, query_len, d_model]
            k: Tensor khóa Key [batch_size, key_len, d_model]
            v: Tensor giá trị Value [batch_size, key_len, d_model]
            mask: Tensor mặt nạ kiểu bool (True là vị trí cần che / bỏ qua)

        Trả về:
            out: Vector ngữ cảnh đầu ra [batch_size, query_len, d_model]
            attn_weights: Ma trận trọng số chú ý [batch_size, nhead, query_len, key_len]
        """
        bsz, q_len, _ = q.shape
        _, k_len, _ = k.shape

        # Chiếu tuyến tính và chia thành các đầu chú ý: [batch_size, nhead, seq_len, head_dim]
        q_h = self.q_proj(q).view(bsz, q_len, self.nhead, self.head_dim).transpose(1, 2)
        k_h = self.k_proj(k).view(bsz, k_len, self.nhead, self.head_dim).transpose(1, 2)
        v_h = self.v_proj(v).view(bsz, k_len, self.nhead, self.head_dim).transpose(1, 2)

        # Tính điểm chú ý scaled dot-product: [batch_size, nhead, q_len, k_len]
        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            # Điều chỉnh chiều của mặt nạ để broadcast với scores
            if mask.dim() == 2:  # [batch_size, key_len]
                mask = mask.unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, key_len]
            elif mask.dim() == 3:  # [batch_size, q_len, key_len]
                mask = mask.unsqueeze(1)  # [batch_size, 1, q_len, key_len]
            fill_val = -1e4 if scores.dtype in (torch.float16, torch.bfloat16) else -1e9
            scores = scores.masked_fill(mask, fill_val)

        attn_weights = F.softmax(scores, dim=-1)
        dropped_attn = self.dropout(attn_weights)

        # Nhân ma trận trọng số với Value: [batch_size, nhead, q_len, head_dim]
        context = torch.matmul(dropped_attn, v_h)
        # Nối các đầu chú ý lại với nhau: [batch_size, q_len, d_model]
        context = context.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)

        out = self.out_proj(context)
        return out, attn_weights


class PositionwiseFeedForward(nn.Module):
    """Mạng truyền thẳng theo từng vị trí (Position-wise Feed-Forward Network) dùng kích hoạt ReLU."""

    def __init__(self, d_model: int = 256, d_ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class EncoderLayer(nn.Module):
    """Một tầng mã hóa đơn lẻ (Transformer Encoder Layer)."""

    def __init__(self, d_model: int = 256, nhead: int = 4, d_ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 1. Cơ chế tự chú ý (Self-Attention) + Kết nối phần dư + Chuẩn hóa tầng
        attn_out, _ = self.self_attn(src, src, src, mask=src_mask)
        x = self.norm1(src + self.dropout1(attn_out))

        # 2. Mạng truyền thẳng FFN + Kết nối phần dư + Chuẩn hóa tầng
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_out))
        return x


class DecoderLayer(nn.Module):
    """Một tầng giải mã đơn lẻ (Transformer Decoder Layer) có theo dõi trọng số chú ý chéo (Cross-Attention)."""

    def __init__(self, d_model: int = 256, nhead: int = 4, d_ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Trả về:
            x: Biểu diễn đầu ra [batch_size, tgt_len, d_model]
            cross_weights: Trọng số chú ý chéo [batch_size, nhead, tgt_len, src_len]
        """
        # 1. Tự chú ý có mặt nạ (Masked Self-Attention)
        self_attn_out, _ = self.self_attn(tgt, tgt, tgt, mask=tgt_mask)
        x = self.norm1(tgt + self.dropout1(self_attn_out))

        # 2. Chú ý chéo qua đầu ra bộ mã hóa (Cross-Attention)
        cross_attn_out, cross_weights = self.cross_attn(q=x, k=memory, v=memory, mask=memory_mask)
        x = self.norm2(x + self.dropout2(cross_attn_out))

        # 3. Mạng truyền thẳng FFN
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout3(ffn_out))

        return x, cross_weights


class TransformerEncoder(nn.Module):
    """Bộ mã hóa Transformer hoàn chỉnh gồm tầng nhúng, vị trí và chuỗi các tầng EncoderLayer."""

    def __init__(self, vocab_size: int, d_model: int = 256, nhead: int = 4, num_layers: int = 3,
                 d_ff: int = 1024, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos_encoder = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, nhead, d_ff, dropout) for _ in range(num_layers)
        ])
        self.scale = math.sqrt(d_model)

    def forward(self, src: torch.Tensor, src_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embedding(src) * self.scale
        x = self.pos_encoder(x)
        for layer in self.layers:
            x = layer(x, src_mask=src_padding_mask)
        return x


class TransformerDecoder(nn.Module):
    """Bộ giải mã Transformer hoàn chỉnh gồm tầng nhúng, vị trí và chuỗi các tầng DecoderLayer."""

    def __init__(self, vocab_size: int, d_model: int = 256, nhead: int = 4, num_layers: int = 3,
                 d_ff: int = 1024, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos_encoder = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, nhead, d_ff, dropout) for _ in range(num_layers)
        ])
        self.scale = math.sqrt(d_model)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x = self.embedding(tgt) * self.scale
        x = self.pos_encoder(x)
        all_cross_attns = []
        for layer in self.layers:
            x, cross_weights = layer(x, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
            all_cross_attns.append(cross_weights)
        return x, all_cross_attns


class Transformer(nn.Module):
    """Mô hình Transformer hoàn chỉnh cho bài toán Dịch máy (Anh - Việt)."""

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

        self.encoder = TransformerEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len,
        )

        self.decoder = TransformerDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_decoder_layers,
            d_ff=d_ff,
            dropout=dropout,
            max_len=max_len,
        )

        if share_embeddings:
            self.decoder.embedding = self.encoder.embedding

        self.generator = nn.Linear(d_model, vocab_size)

        # Khởi tạo trọng số ngẫu nhiên theo phân phối đều Xavier (Xavier uniform)
        self._init_parameters()

    def _init_parameters(self):
        """Khởi tạo trọng số cho toàn bộ tham số của mô hình."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src: torch.Tensor, src_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Mã hóa chuỗi câu nguồn thành biểu diễn không gian ẩn (memory representations)."""
        return self.encoder(src, src_padding_mask=src_padding_mask)

    def decode(
        self,
        tgt_in: torch.Tensor,
        memory: torch.Tensor,
        src_padding_mask: Optional[torch.Tensor] = None,
        tgt_padding_mask: Optional[torch.Tensor] = None,
        tgt_causal_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Giải mã chuỗi câu đích dựa trên biểu diễn ngữ cảnh từ bộ mã hóa."""
        # Kết hợp mặt nạ tương lai (causal mask) với mặt nạ padding của câu đích
        tgt_mask = None
        if tgt_causal_mask is not None:
            tgt_mask = tgt_causal_mask.unsqueeze(0).unsqueeze(1)  # [1, 1, T, T]
            if tgt_padding_mask is not None:
                tgt_mask = tgt_mask | tgt_padding_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T]
        elif tgt_padding_mask is not None:
            tgt_mask = tgt_padding_mask.unsqueeze(1).unsqueeze(2)

        out, cross_attns = self.decoder(
            tgt_in,
            memory,
            tgt_mask=tgt_mask,
            memory_mask=src_padding_mask,
        )
        return out, cross_attns

    def forward(
        self,
        src: torch.Tensor,
        tgt_in: torch.Tensor,
        src_padding_mask: Optional[torch.Tensor] = None,
        tgt_padding_mask: Optional[torch.Tensor] = None,
        tgt_causal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Lan truyền xuôi (Forward pass) phục vụ quá trình huấn luyện.

        Trả về logits có kích thước: [batch_size, tgt_len, vocab_size]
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
        """Giải mã tham lam tự hồi quy (Autoregressive greedy decoding) phục vụ suy luận / đánh giá.

        Tham số:
            src: [batch_size, src_len] - Tensor chuỗi token nguồn
            src_padding_mask: [batch_size, src_len] - Mặt nạ padding của câu nguồn
            max_len: Độ dài giải mã tối đa
            bos_id: ID token bắt đầu câu BOS (mặc định 2)
            eos_id: ID token kết thúc câu EOS (mặc định 3)

        Trả về:
            generated_ids: [batch_size, generated_len] - Tensor chuỗi token dự đoán sinh ra
        """
        self.eval()
        bsz = src.size(0)
        device = src.device

        memory = self.encode(src, src_padding_mask=src_padding_mask)

        # Khởi đầu chuỗi sinh bằng token BOS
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

            # Chiếu tuyến tính lấy phân phối từ vựng tại vị trí cuối cùng
            logits = self.generator(dec_out[:, -1:, :])  # [bsz, 1, vocab_size]
            next_tokens = logits.argmax(dim=-1)  # [bsz, 1]

            # Nếu câu đã kết thúc (gặp EOS), gán token tiếp theo thành PAD
            next_tokens = next_tokens.masked_fill(finished.unsqueeze(1), PAD)
            generated = torch.cat([generated, next_tokens], dim=1)

            finished = finished | (next_tokens.squeeze(1) == eos_id)
            if finished.all():
                break

        return generated

    @torch.no_grad()
    def get_cross_attention_weights(
        self,
        src: torch.Tensor,
        tgt_in: torch.Tensor,
        src_padding_mask: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        """Trích xuất ma trận trọng số chú ý chéo (Cross-Attention) phục vụ trực quan hóa bản đồ chú ý.

        Trả về:
            Danh sách các tensor [batch_size, nhead, tgt_len, src_len] tương ứng với từng tầng decoder.
        """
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
        """Đếm tổng số tham số có thể huấn luyện (trainable parameters) của mô hình."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
