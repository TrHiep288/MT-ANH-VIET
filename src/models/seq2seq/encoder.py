"""Mã hóa các ID token nguồn đã được padding bằng LSTM hai chiều nhiều tầng."""

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Encoder(nn.Module):
    """Trả về đặc trưng của câu nguồn và các trạng thái cuối cho Attention và Decoder.

    Các chuỗi nguồn phải được padding ở bên phải. Độ dài chuỗi bao gồm EOS
    và không bao gồm PAD, theo quy ước của ``collate_batch``.
    Các chuỗi trong batch không cần được sắp xếp trước.
    Chỉ số padding mặc định là ID của PAD (0) trong bộ từ vựng dùng chung.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 256,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.output_size = hidden_size * 2

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )
        self.embedding_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            # Dropout của LSTM được áp dụng giữa các tầng,
            # nên nếu chỉ có một tầng thì không cần dropout.
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(
        self, src: Tensor, src_lengths: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Mã hóa ``src [B, S]`` dựa trên độ dài nguyên ``src_lengths [B]``.

        Giá trị trả về:
            outputs: [B, S, 2 * hidden_size], đầu ra của tầng LSTM cuối cùng.
                Các vị trí padding có giá trị 0; Attention vẫn cần sử dụng mask.
            hidden: [2 * num_layers, B, hidden_size], các trạng thái ẩn cuối cùng.
            cell: [2 * num_layers, B, hidden_size], các trạng thái ô nhớ cuối cùng.

        Tất cả đầu ra đều giữ nguyên thứ tự batch ban đầu.
        Trong hidden/cell, chiều đầu tiên chứa các trạng thái theo thứ tự
        xen kẽ chiều thuận và chiều nghịch của từng tầng, từ dưới lên trên.
        Việc chuyển đổi trạng thái Encoder sang trạng thái Decoder
        được thực hiện trong mô hình Seq2seq hoàn chỉnh.
        """
        if src.ndim != 2 or src.size(0) == 0 or src.size(1) == 0:
            raise ValueError("src must have non-empty shape [batch, sequence]")
        if src_lengths.ndim != 1 or src_lengths.size(0) != src.size(0):
            raise ValueError("src_lengths must have one length per source sequence")
        if src_lengths.dtype != torch.long:
            raise ValueError("src_lengths must use torch.long")

        # Packing yêu cầu độ dài chuỗi nằm trên CPU,
        # ngay cả khi src và mô hình sử dụng CUDA.
        lengths = src_lengths.cpu()
        if (lengths < 1).any() or (lengths > src.size(1)).any():
            raise ValueError("Source lengths must be between 1 and src.size(1)")

        embedded = self.embedding(src)
        embedded = self.embedding_dropout(embedded)

        # Bỏ qua các token padding bên phải ở cả hai chiều LSTM.
        # Việc sắp xếp các chuỗi được thực hiện tự động bên trong hàm.
        packed = pack_padded_sequence(
            embedded,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, (hidden, cell) = self.lstm(packed)

        # Khôi phục thứ tự batch và độ dài chuỗi ban đầu
        # để khớp với mask của câu nguồn.
        outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            padding_value=0.0,
            total_length=src.size(1),
        )
        return outputs, hidden, cell