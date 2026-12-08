"""Module mạng truyền thẳng theo từng vị trí (Position-wise Feed-Forward Network)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionwiseFeedForward(nn.Module):
    """Mạng truyền thẳng MLP áp dụng độc lập và đồng nhất cho từng vị trí token (Position-wise).

    Lý do sử dụng:
        Trong khi Multi-Head Attention giúp các từ tương tác và trao đổi thông tin với nhau,
        thì tầng Feed-Forward Network (FFN) giúp mô hình biến đổi phi tuyến và học các đặc trưng
        trừu tượng sâu hơn cho chính bản thân từng từ đó.

    Kiến trúc:
        FFN(x) = max(0, x * W_1 + b_1) * W_2 + b_2
        - Tầng 1: Mở rộng số chiều từ d_model (256) lên d_ff (1024)
        - Hàm phi tuyến: ReLU (kèm Dropout)
        - Tầng 2: Thu hẹp lại từ d_ff (1024) về d_model (256)
    """

    def __init__(self, d_model: int = 256, d_ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Tham số:
            x: Tensor đầu vào kích thước [batch_size, seq_len, d_model]
        Trả về:
            Tensor đầu ra kích thước [batch_size, seq_len, d_model]
        """
        # x -> Linear -> ReLU -> Dropout -> Linear
        return self.w_2(self.dropout(F.relu(self.w_1(x))))
