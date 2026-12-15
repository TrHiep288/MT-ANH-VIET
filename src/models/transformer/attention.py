"""Module cơ chế chú ý đa đầu (Multi-Head Attention)."""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Cơ chế chú ý đa đầu (Scaled Dot-Product Multi-Head Attention).

    Lý do sử dụng Multi-Head thay vì 1 Single Head:
        Thay vì chỉ học một mối quan hệ chú ý duy nhất, Multi-Head chia không gian d_model thành h không gian con nhỏ hơn
        (mỗi head có số chiều head_dim = d_model / h). Nhờ đó, mô hình có thể cùng lúc quan sát thông tin
        từ nhiều khía cạnh khác nhau (ví dụ: một head chú ý vào ngữ pháp, một head chú ý vào nghĩa của từ,
        một head chú ý vào đối tượng đứng trước).

    Công thức:
        Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V
        MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W_o
    """

    def __init__(self, d_model: int = 256, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0, f"d_model ({d_model}) phải chia hết cho số đầu nhead ({nhead})"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead  # Ví dụ: 256 // 4 = 64 chiều cho mỗi đầu

        # 4 ma trận chiếu tuyến tính cho Query, Key, Value và Output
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
        """Tính toán Multi-Head Attention.

        Tham số:
            q: Tensor truy vấn Query [batch_size, q_len, d_model]
            k: Tensor khóa Key [batch_size, k_len, d_model]
            v: Tensor giá trị Value [batch_size, k_len, d_model]
            mask: Tensor mặt nạ kiểu bool (True tại vị trí cần che / cấm chú ý tới)

        Trả về:
            out: Biểu diễn ngữ cảnh đầu ra [batch_size, q_len, d_model]
            attn_weights: Ma trận trọng số chú ý [batch_size, nhead, q_len, k_len]
        """
        bsz, q_len, _ = q.shape
        _, k_len, _ = k.shape

        # Bước 1: Chiếu tuyến tính và phân tách thành nhead đầu chú ý
        # Shape chuyển từ: [batch_size, seq_len, d_model] -> [batch_size, nhead, seq_len, head_dim]
        q_h = self.q_proj(q).view(bsz, q_len, self.nhead, self.head_dim).transpose(1, 2)
        k_h = self.k_proj(k).view(bsz, k_len, self.nhead, self.head_dim).transpose(1, 2)
        v_h = self.v_proj(v).view(bsz, k_len, self.nhead, self.head_dim).transpose(1, 2)

        # Bước 2: Tính tích vô hướng Scaled Dot-Product: Q * K^T / sqrt(d_k)
        # Điểm tương đồng giữa các từ có kích thước: [batch_size, nhead, q_len, k_len]
        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Bước 3: Áp dụng Mask (Mặt nạ) nếu có
        # Gán giá trị cực âm (-1e9 hoặc -1e4) vào những vị trí cần che để khi qua hàm softmax xác suất sẽ xấp xỉ bằng 0.
        if mask is not None:
            if mask.dim() == 2:
                # Phân biệt: Padding Mask [batch_size, k_len] vs Causal Mask [q_len, k_len]
                is_causal_2d = (
                    mask.size(0) == q_len
                    and mask.size(1) == k_len
                    and q_len == k_len
                    and q_len > 1
                    and torch.equal(
                        mask.bool(),
                        torch.triu(torch.ones(q_len, k_len, dtype=torch.bool, device=mask.device), diagonal=1),
                    )
                )
                if not is_causal_2d and mask.size(0) == bsz and mask.size(1) == k_len:
                    mask = mask.unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, k_len]
                else:
                    mask = mask.unsqueeze(0).unsqueeze(1)  # [1, 1, q_len, k_len]
            elif mask.dim() == 3:  # Look-ahead Mask kết hợp [batch_size, q_len, k_len]
                mask = mask.unsqueeze(1)  # Mở rộng thành [batch_size, 1, q_len, k_len]

            # Lưu ý kỹ thuật: Với kiểu dữ liệu float16 (AMP), dùng -1e4 để tránh tràn số dưới (overflow)
            fill_val = -1e4 if scores.dtype in (torch.float16, torch.bfloat16) else -1e9
            scores = scores.masked_fill(mask, fill_val)

        # Bước 4: Chuẩn hóa Softmax để biến điểm số thành phân phối xác suất tổng = 1
        attn_weights = F.softmax(scores, dim=-1)
        dropped_attn = self.dropout(attn_weights)

        # Bước 5: Nhân ma trận trọng số với Value V
        # context: [batch_size, nhead, q_len, head_dim]
        context = torch.matmul(dropped_attn, v_h)

        # Bước 6: Ghép nối (Concat) các đầu lại với nhau thành kích thước ban đầu d_model
        # [batch_size, q_len, nhead, head_dim] -> [batch_size, q_len, d_model]
        context = context.transpose(1, 2).contiguous().view(bsz, q_len, self.d_model)

        # Bước 7: Chiếu tuyến tính lần cuối qua ma trận W_o
        out = self.out_proj(context)
        return out, attn_weights
