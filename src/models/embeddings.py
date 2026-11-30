"""Module xử lý tầng nhúng từ (Embedding) và mã hóa vị trí (Positional Encoding)."""

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Mã hóa vị trí hình sin (Sinusoidal Positional Encoding) theo Vaswani et al. (2017).

    Lý do sử dụng:
        Vì kiến trúc Transformer không sử dụng mạng hồi quy (RNN) hay tích chập (CNN),
        mô hình không có khái niệm tự nhiên về trật tự trước/sau của các từ trong câu.
        Positional Encoding cộng thêm một vector biểu diễn vị trí vào vector nhúng từ (word embedding)
        giúp mô hình phân biệt được vị trí của từng từ trong chuỗi.

    Công thức toán học:
        PE(pos, 2i)     = sin(pos / 10000^(2i / d_model))
        PE(pos, 2i + 1) = cos(pos / 10000^(2i / d_model))
    """

    def __init__(self, d_model: int = 256, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)

        # Xây dựng ma trận vị trí cố định
        pe = self._build_pe(max_len, d_model)
        # register_buffer giúp lưu pe như một tensor trạng thái của module (chuyển theo device) nhưng không tính gradient
        self.register_buffer("pe", pe)

    @staticmethod
    def _build_pe(max_len: int, d_model: int) -> torch.Tensor:
        """Xây dựng ma trận vị trí kích thước [1, max_len, d_model]."""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # [max_len, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)  # Tọa độ chẵn dùng hàm sin
        pe[:, 1::2] = torch.cos(position * div_term)  # Tọa độ lẻ dùng hàm cos
        return pe.unsqueeze(0)  # Thêm chiều batch: [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Cộng ma trận vị trí vào ma trận nhúng từ: x = x + PE.

        Tham số:
            x: Tensor đầu vào có kích thước [batch_size, seq_len, d_model]
        """
        seq_len = x.size(1)
        # Cơ chế cấp phát động: Nếu gặp câu dài hơn bộ đệm ban đầu, tự động mở rộng PE
        if seq_len > self.pe.size(1):
            new_max = max(seq_len + 500, self.pe.size(1) * 2)
            self.pe = self._build_pe(new_max, self.d_model).to(device=x.device, dtype=self.pe.dtype)

        # Cắt đúng độ dài seq_len và cộng trực tiếp vào x
        x = x + self.pe[:, :seq_len, :].to(dtype=x.dtype, device=x.device)
        return self.dropout(x)
