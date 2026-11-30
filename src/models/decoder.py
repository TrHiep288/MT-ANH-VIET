"""Module Bộ giải mã (Transformer Decoder) và tầng giải mã đơn lẻ (DecoderLayer)."""

import math
from typing import Optional, Tuple, List
import torch
import torch.nn as nn

from src.tokenizer import PAD
from src.models.embeddings import PositionalEncoding
from src.models.attention import MultiHeadAttention
from src.models.feedforward import PositionwiseFeedForward


class DecoderLayer(nn.Module):
    """Một tầng giải mã đơn lẻ (Transformer Decoder Layer).

    Cấu trúc gồm 3 khối con (Sub-layers) với kết nối phần dư và chuẩn hóa tầng:
        1. Masked Self-Attention: Tự chú ý trên câu đích, có mặt nạ nhân quả (Causal Mask)
           để ngăn không cho vị trí hiện tại "nhìn trộm" các từ ở tương lai.
        2. Cross-Attention (Encoder-Decoder Attention):
           - Query (Q) lấy từ đầu ra của Decoder (tiếng Việt).
           - Key (K) và Value (V) lấy từ bộ nhớ Encoder (tiếng Anh).
           Khối này là cầu nối giúp Decoder nhìn vào câu nguồn để dịch từ chính xác.
        3. Position-wise Feed-Forward Network.
    """

    def __init__(self, d_model: int = 256, nhead: int = 4, d_ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        # Khối con 1: Tự chú ý có mặt nạ (Masked Self-Attention)
        self.self_attn = MultiHeadAttention(d_model=d_model, nhead=nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(p=dropout)

        # Khối con 2: Chú ý chéo (Cross-Attention)
        self.cross_attn = MultiHeadAttention(d_model=d_model, nhead=nhead, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(p=dropout)

        # Khối con 3: Mạng truyền thẳng (Feed-Forward Network)
        self.ffn = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout3 = nn.Dropout(p=dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tham số:
            tgt: Chuỗi đích đang giải mã [batch_size, tgt_len, d_model]
            memory: Biểu diễn đầu ra của Encoder [batch_size, src_len, d_model]
            tgt_mask: Mặt nạ tam giác nhân quả (Causal Mask) che các từ tương lai
            memory_mask: Mặt nạ padding của câu nguồn
        Trả về:
            x: Biểu diễn đầu ra của tầng [batch_size, tgt_len, d_model]
            cross_weights: Ma trận trọng số Cross-Attention [batch_size, nhead, tgt_len, src_len]
        """
        # 1. Masked Self-Attention (Query = Key = Value = tgt)
        self_attn_out, _ = self.self_attn(tgt, tgt, tgt, mask=tgt_mask)
        x = self.norm1(tgt + self.dropout1(self_attn_out))

        # 2. Cross-Attention: Query từ Decoder (x), Key và Value từ Encoder (memory)
        cross_attn_out, cross_weights = self.cross_attn(q=x, k=memory, v=memory, mask=memory_mask)
        x = self.norm2(x + self.dropout2(cross_attn_out))

        # 3. Position-wise Feed-Forward Network
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout3(ffn_out))

        return x, cross_weights


class TransformerDecoder(nn.Module):
    """Bộ giải mã Transformer hoàn chỉnh (Transformer Decoder).

    Bao gồm:
        - Tầng nhúng từ vựng đích (Token Embedding)
        - Nhân hệ số co giãn sqrt(d_model)
        - Cộng mã hóa vị trí (Positional Encoding)
        - Chuỗi N tầng DecoderLayer xếp chồng lên nhau (mặc định N = 3)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 3,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_len: int = 5000,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=max_len, dropout=dropout)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model=d_model, nhead=nhead, d_ff=d_ff, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.scale = math.sqrt(d_model)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Tham số:
            tgt: Chuỗi token đích [batch_size, tgt_len]
            memory: Biểu diễn đầu ra của bộ mã hóa [batch_size, src_len, d_model]
            tgt_mask: Mặt nạ nhân quả cho Decoder
            memory_mask: Mặt nạ padding của Encoder
        Trả về:
            x: Biểu diễn ẩn cuối cùng [batch_size, tgt_len, d_model]
            all_cross_attns: Danh sách trọng số Cross-Attention của từng tầng
        """
        x = self.embedding(tgt) * self.scale
        x = self.pos_encoder(x)
        all_cross_attns = []
        for layer in self.layers:
            x, cross_weights = layer(x, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
            all_cross_attns.append(cross_weights)
        return x, all_cross_attns
