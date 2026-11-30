"""Module Bộ mã hóa (Transformer Encoder) và tầng mã hóa đơn lẻ (EncoderLayer)."""

import math
from typing import Optional
import torch
import torch.nn as nn

from src.tokenizer import PAD
from src.models.embeddings import PositionalEncoding
from src.models.attention import MultiHeadAttention
from src.models.feedforward import PositionwiseFeedForward


class EncoderLayer(nn.Module):
    """Một tầng mã hóa đơn lẻ (Transformer Encoder Layer).

    Cấu trúc gồm 2 khối con (Sub-layers) với kết nối phần dư (Residual) và chuẩn hóa tầng (Layer Normalization):
        1. Multi-Head Self-Attention + Add & Norm
        2. Position-wise Feed-Forward Network + Add & Norm
    """

    def __init__(self, d_model: int = 256, nhead: int = 4, d_ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        # Khối con 1: Tự chú ý (Self-Attention)
        self.self_attn = MultiHeadAttention(d_model=d_model, nhead=nhead, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(p=dropout)

        # Khối con 2: Mạng truyền thẳng (Feed-Forward Network)
        self.ffn = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Tham số:
            src: Biểu diễn đầu vào [batch_size, src_len, d_model]
            src_mask: Mặt nạ padding của câu nguồn [batch_size, src_len]
        """
        # Bước 1: Self-Attention (Query = Key = Value = src)
        attn_out, _ = self.self_attn(src, src, src, mask=src_mask)
        # Kết nối phần dư (Residual connection: src + dropout(attn_out)) rồi chuẩn hóa (LayerNorm)
        x = self.norm1(src + self.dropout1(attn_out))

        # Bước 2: Feed-Forward Network
        ffn_out = self.ffn(x)
        # Kết nối phần dư (x + dropout(ffn_out)) rồi chuẩn hóa (LayerNorm)
        x = self.norm2(x + self.dropout2(ffn_out))
        return x


class TransformerEncoder(nn.Module):
    """Bộ mã hóa Transformer hoàn chỉnh (Transformer Encoder).

    Bao gồm:
        - Tầng nhúng từ vựng (Token Embedding)
        - Nhân hệ số co giãn căn bậc 2 của d_model (sqrt(d_model)) theo Vaswani et al.
        - Cộng mã hóa vị trí (Positional Encoding)
        - Chuỗi N tầng EncoderLayer xếp chồng lên nhau (mặc định N = 3)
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
            EncoderLayer(d_model=d_model, nhead=nhead, d_ff=d_ff, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.scale = math.sqrt(d_model)

    def forward(self, src: torch.Tensor, src_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Tham số:
            src: Tensor chuỗi token nguồn [batch_size, src_len]
            src_padding_mask: Tensor mặt nạ padding [batch_size, src_len]
        Trả về:
            memory: Biểu diễn ngữ cảnh sâu của câu nguồn [batch_size, src_len, d_model]
        """
        # 1. Chuyển token ID thành vector nhúng và nhân tỷ lệ sqrt(d_model)
        x = self.embedding(src) * self.scale
        # 2. Cộng thông tin vị trí vào từng từ
        x = self.pos_encoder(x)
        # 3. Cho chuỗi đi qua lần lượt N tầng EncoderLayer
        for layer in self.layers:
            x = layer(x, src_mask=src_padding_mask)
        return x
