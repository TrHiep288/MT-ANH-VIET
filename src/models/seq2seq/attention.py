"""Cơ chế chú ý cộng Bahdanau trên các đầu ra của Encoder."""

import torch
from torch import Tensor, nn


class BahdanauAttention(nn.Module):
    """Sử dụng trạng thái ẩn của tầng cuối Decoder ở bước trước làm query.

    Điểm chú ý tại vị trí j của câu nguồn là v^T tanh(W_h h_j + W_s query).
    Giá trị True trong source mask biểu thị PAD và phải có trọng số chú ý bằng 0.
    """

    def __init__(
        self,
        encoder_output_size: int = 256,
        decoder_hidden_size: int = 256,
        attention_dim: int = 256,
    ) -> None:
        super().__init__()
        self.key_projection = nn.Linear(
            encoder_output_size, attention_dim, bias=False
        )
        self.query_projection = nn.Linear(
            decoder_hidden_size, attention_dim, bias=False
        )
        self.score_projection = nn.Linear(attention_dim, 1, bias=False)

    def project_keys(self, encoder_outputs: Tensor) -> Tensor:
        """Chiếu [B, S, encoder_output_size] thành [B, S, attention_dim].

        Chỉ tính một lần cho mỗi batch nguồn đã được mã hóa
        và tái sử dụng tại mỗi bước của Decoder.
        Giữ nguyên đồ thị tính toán trong quá trình huấn luyện;
        không detach kết quả lưu tạm, không tái sử dụng cho batch khác
        hoặc sau khi optimizer cập nhật trọng số.
        """
        if encoder_outputs.ndim != 3:
            raise ValueError("encoder_outputs must have shape [batch, source, features]")
        return self.key_projection(encoder_outputs)

    def forward(
        self,
        query: Tensor,
        encoder_outputs: Tensor,
        src_padding_mask: Tensor,
        projected_keys: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Trả về context [B, encoder_output_size] và trọng số chú ý [B, S].

        Tham số:
            query: [B, decoder_hidden_size], trạng thái trước bước Decoder hiện tại.
            encoder_outputs: [B, S, encoder_output_size], được sử dụng làm value.
            src_padding_mask: bool [B, S]; mỗi hàng phải có ít nhất một vị trí không phải PAD.
            projected_keys: kết quả tùy chọn của project_keys cho batch hiện tại.

        Trọng số chú ý sử dụng float32 để đảm bảo tính ổn định
        của softmax khi sử dụng AMP.
        Khi tính context, trọng số được chuyển về cùng kiểu dữ liệu
        với đầu ra của Encoder.
        Tất cả đầu vào phải nằm trên cùng một thiết bị.
        """
        if (
            encoder_outputs.ndim != 3
            or encoder_outputs.size(-1) != self.key_projection.in_features
        ):
            raise ValueError("encoder_outputs has the wrong shape or feature size")
        batch_size, source_length, _ = encoder_outputs.shape
        if batch_size == 0 or source_length == 0:
            raise ValueError("Attention needs a non-empty source batch")
        if query.shape != (batch_size, self.query_projection.in_features):
            raise ValueError("query must have shape [batch, decoder_hidden_size]")
        if (
            src_padding_mask.shape != (batch_size, source_length)
            or src_padding_mask.dtype != torch.bool
        ):
            raise ValueError("src_padding_mask must be bool with shape [batch, source]")
        if src_padding_mask.all(dim=1).any():
            raise ValueError("Every source sequence must contain a non-PAD token")

        if projected_keys is None:
            projected_keys = self.project_keys(encoder_outputs)
        expected_shape = (
            batch_size, source_length, self.key_projection.out_features
        )
        if projected_keys.shape != expected_shape:
            raise ValueError("projected_keys has the wrong shape for this batch")

        # [B, 1, A] được broadcast qua S vị trí của câu nguồn;
        # trong đó A = attention_dim.
        projected_query = self.query_projection(query).unsqueeze(1)
        energy = torch.tanh(projected_keys + projected_query)
        scores = self.score_projection(energy).squeeze(-1)

        # Áp dụng mask TRƯỚC softmax để xác suất chỉ được phân bổ
        # cho các token thực, không bao gồm PAD.
        scores = scores.masked_fill(src_padding_mask, float("-inf"))
        attention_weights = torch.softmax(scores, dim=-1, dtype=torch.float32)

        # Tính tổng có trọng số của các đầu ra Encoder ban đầu,
        # không sử dụng các key đã được chiếu.
        weights_for_context = attention_weights.to(encoder_outputs.dtype)
        context = torch.bmm(
            weights_for_context.unsqueeze(1), encoder_outputs
        ).squeeze(1)
        return context, attention_weights