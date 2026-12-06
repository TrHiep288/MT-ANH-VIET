"""Giải mã một bước bằng LSTM kết hợp cơ chế chú ý Bahdanau."""

import torch
from torch import Tensor, nn

from .attention import BahdanauAttention


class Decoder(nn.Module):
    """Thực hiện một bước giải mã và trả về trạng thái cho bước tiếp theo.

    Cơ chế chú ý dùng trạng thái ẩn của tầng cuối trước khi cập nhật LSTM
    làm truy vấn. Vòng lặp giải mã cả câu và việc khởi tạo trạng thái
    từ bộ mã hóa được thực hiện trong model.py.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 256,
        hidden_size: int = 256,
        num_layers: int = 2,
        encoder_output_size: int = 256,
        attention_dim: int = 256,
        dropout: float = 0.1,
        padding_idx: int = 0,
    ) -> None:
        """Khởi tạo các thành phần của bộ giải mã.

        Tham số:
            vocab_size: số lượng token trong bộ từ vựng đích.
            embedding_dim: số chiều vector biểu diễn mỗi token đích.
            hidden_size: số chiều trạng thái ẩn của mỗi tầng LSTM.
            num_layers: số tầng LSTM xếp chồng.
            encoder_output_size: số chiều vector đầu ra của bộ mã hóa.
            attention_dim: số chiều trung gian để tính điểm chú ý.
            dropout: xác suất đặt ngẫu nhiên phần tử về 0 khi huấn luyện.
            padding_idx: mã token đệm PAD, mặc định là 0.
        """
        super().__init__()

        # Tra vector biểu diễn của token đích bằng bảng trọng số cần học.
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )
        # Đặt ngẫu nhiên một số phần tử của vector token về 0 khi huấn luyện.
        self.embedding_dropout = nn.Dropout(dropout)

        # Tổng hợp thông tin câu nguồn thành vector ngữ cảnh cho mỗi bước.
        self.attention = BahdanauAttention(
            encoder_output_size=encoder_output_size,
            decoder_hidden_size=hidden_size,
            attention_dim=attention_dim,
        )
        # LSTM một chiều nhận vector token ghép với vector ngữ cảnh.
        self.lstm = nn.LSTM(
            input_size=embedding_dim + encoder_output_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            # Dropout của LSTM chỉ được áp dụng giữa các tầng.
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Chiếu đầu ra LSTM ghép với ngữ cảnh thành điểm số cho bộ từ vựng.
        self.output_projection = nn.Linear(
            hidden_size + encoder_output_size, vocab_size
        )

    def forward(
        self,
        input_tokens: Tensor,
        hidden: Tensor,
        cell: Tensor,
        encoder_outputs: Tensor,
        src_padding_mask: Tensor,
        projected_keys: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Nhận một token trước đó cho mỗi câu trong lô và dự đoán token sau.

        Đầu vào:
            input_tokens: [B], kiểu torch.long; dùng BOS ở bước đầu tiên,
                các bước sau do bên gọi lựa chọn token đầu vào.
            hidden, cell: trạng thái ẩn và ô nhớ trước bước hiện tại;
                mỗi tensor có kích thước [num_layers, B, hidden_size].
            encoder_outputs: các vector nguồn [B, S, encoder_output_size].
            src_padding_mask: mặt nạ [B, S], kiểu bool, True tại vị trí PAD.
            projected_keys: kết quả tùy chọn của attention.project_keys cho
                lô nguồn hiện tại, được dùng lại qua các bước giải mã.

        Trả về theo thứ tự:
            logits: [B, vocab_size], điểm số chưa qua softmax.
            next_hidden, next_cell: trạng thái mới cho bước tiếp theo,
                cùng kích thước với trạng thái đầu vào.
            attention_weights: trọng số chú ý [B, S], dùng để phân tích
                hoặc vẽ bản đồ nhiệt.

        B là số câu trong lô; S là chiều dài nguồn sau khi thêm token đệm.
        Tất cả đầu vào và bộ giải mã phải ở cùng thiết bị.
        Trạng thái được truyền tường minh giữa các bước và không được lưu
        trong đối tượng Decoder.
        """
        # Mỗi câu cung cấp đúng một mã token nguyên cho bước giải mã này.
        if input_tokens.ndim != 1 or input_tokens.size(0) == 0:
            raise ValueError("input_tokens must have non-empty shape [batch]")
        if input_tokens.dtype != torch.long:
            raise ValueError("input_tokens must use torch.long")

        # Kiểm tra số tầng, số câu và số chiều của trạng thái LSTM.
        expected_state_shape = (
            self.lstm.num_layers, input_tokens.size(0), self.lstm.hidden_size
        )
        if hidden.shape != expected_state_shape or cell.shape != expected_state_shape:
            raise ValueError("hidden and cell must have shape [layers, batch, hidden_size]")

        # Tra vector token rồi áp dụng dropout nếu đang huấn luyện.
        embedded = self.embedding_dropout(self.embedding(input_tokens))

        # Dùng trạng thái ẩn tầng cuối của bước trước để tính vector ngữ cảnh.
        context, attention_weights = self.attention(
            query=hidden[-1],
            encoder_outputs=encoder_outputs,
            src_padding_mask=src_padding_mask,
            projected_keys=projected_keys,
        )

        # Ghép vector token với ngữ cảnh rồi thêm chiều thời gian có độ dài 1.
        # E là số chiều token, C là số chiều ngữ cảnh: [B, E + C] -> [B, 1, E + C].
        lstm_input = torch.cat((embedded, context), dim=-1).unsqueeze(1)
        output, (next_hidden, next_cell) = self.lstm(lstm_input, (hidden, cell))
        # Bỏ chiều thời gian vừa thêm, giữ nguyên chiều số câu trong lô.
        output = output.squeeze(1)

        # Ghép đầu ra LSTM với ngữ cảnh rồi tính điểm mỗi token trong bộ từ vựng.
        # Trả điểm số thô để hàm mất mát hoặc bên giải mã xử lý tiếp.
        combined = torch.cat((output, context), dim=-1)
        logits = self.output_projection(combined)
        return logits, next_hidden, next_cell, attention_weights
