"""Ghép bộ mã hóa và bộ giải mã thành mô hình dịch Seq2seq LSTM."""

import torch
from torch import Tensor, nn

from .decoder import Decoder
from .encoder import Encoder


class Seq2Seq(nn.Module):
    """Mã hóa câu nguồn và dự đoán cả chuỗi đích bằng teacher forcing.

    Mô hình dùng bộ mã hóa hai chiều và bộ giải mã một chiều.
    Hai chiều của từng tầng được ghép trực tiếp để khởi tạo bộ giải mã.
    Embedding nguồn và đích dùng chung bộ từ vựng nhưng có trọng số riêng.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 256,
        encoder_hidden_size: int = 128,
        num_encoder_layers: int = 2,
        encoder_bidirectional: bool = True,
        decoder_hidden_size: int = 256,
        num_decoder_layers: int = 2,
        attention_type: str = "bahdanau",
        attention_dim: int = 256,
        dropout: float = 0.1,
        share_embeddings: bool = False,
        padding_idx: int = 0,
    ) -> None:
        """Nhận kích thước từ vựng và các khóa trong cấu hình architecture.

        Phương án hiện tại yêu cầu hai bộ có cùng số tầng và số chiều ẩn
        của bộ giải mã bằng hai lần số chiều ẩn mỗi chiều của bộ mã hóa.
        Các điều kiện này cho phép ghép trạng thái trực tiếp, không cần
        thêm lớp chiếu có trọng số. PAD mặc định có mã 0.
        """
        super().__init__()

        # Kiểm tra cấu hình phù hợp với kiến trúc và cách nối trạng thái đã chọn.
        if encoder_bidirectional is not True:
            raise ValueError("Bộ mã hóa hiện tại phải sử dụng LSTM hai chiều")
        if attention_type != "bahdanau":
            raise ValueError("Mô hình hiện tại chỉ hỗ trợ chú ý Bahdanau")
        if share_embeddings is not False:
            raise ValueError("Mô hình hiện tại dùng trọng số embedding nguồn và đích riêng")
        if num_encoder_layers != num_decoder_layers:
            raise ValueError("Hai bộ phải có cùng số tầng để ghép trạng thái trực tiếp")
        if decoder_hidden_size != 2 * encoder_hidden_size:
            raise ValueError("decoder_hidden_size phải bằng 2 * encoder_hidden_size")

        self.encoder = Encoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_size=encoder_hidden_size,
            num_layers=num_encoder_layers,
            dropout=dropout,
            padding_idx=padding_idx,
        )
        self.decoder = Decoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_size=decoder_hidden_size,
            num_layers=num_decoder_layers,
            encoder_output_size=self.encoder.output_size,
            attention_dim=attention_dim,
            dropout=dropout,
            padding_idx=padding_idx,
        )

    def _bridge_state(self, state: Tensor) -> Tensor:
        """Ghép hai chiều của từng tầng, dùng riêng cho cả hidden và cell.

        Đầu vào từ bộ mã hóa: [2 * số tầng, B, encoder_hidden_size].
        Đầu ra cho bộ giải mã: [số tầng, B, 2 * encoder_hidden_size].
        Ví dụ với cấu hình mặc định: [4, B, 128] -> [2, B, 256].
        """
        # Các vị trí 0, 2, ... là chiều thuận; 1, 3, ... là chiều nghịch.
        # Ghép theo chiều đặc trưng để giữ đúng cặp trạng thái của từng tầng.
        return torch.cat((state[0::2], state[1::2]), dim=-1)

    def encode(
        self, src: Tensor, src_lengths: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Chuẩn bị thông tin nguồn cho cả quá trình giải mã của một lô.

        Đầu vào: src [B, S] và src_lengths [B], theo quy ước collate_batch.
        Trả về theo thứ tự:
            encoder_outputs: [B, S, 2 * encoder_hidden_size].
            hidden, cell: trạng thái khởi tạo bộ giải mã,
                mỗi tensor [num_decoder_layers, B, decoder_hidden_size].
            projected_keys: [B, S, attention_dim], dùng lại qua các bước.

        Giữ nguyên đường truyền gradient trong quá trình huấn luyện.
        Khi dịch tự do, bên gọi có thể dùng hàm này rồi lặp self.decoder.
        """
        encoder_outputs, encoder_hidden, encoder_cell = self.encoder(src, src_lengths)
        hidden = self._bridge_state(encoder_hidden)
        cell = self._bridge_state(encoder_cell)

        # Chỉ chiếu thông tin nguồn một lần cho mỗi lần mã hóa.
        projected_keys = self.decoder.attention.project_keys(encoder_outputs)
        return encoder_outputs, hidden, cell, projected_keys

    def forward(
        self,
        src: Tensor,
        src_lengths: Tensor,
        tgt_in: Tensor,
        src_padding_mask: Tensor,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Dự đoán chuỗi đích từ các token đúng trong tgt_in.

        Đầu vào:
            src: long [B, S], token nguồn có EOS và được đệm bên phải.
            src_lengths: long [B], độ dài thật của nguồn, tính cả EOS.
            tgt_in: long [B, T], bắt đầu bằng BOS theo collate_batch.
            src_padding_mask: bool [B, S], True tại vị trí PAD.
            return_attention: bật để thu thập trọng số chú ý của mọi bước.

        Mặc định trả logits [B, T, vocab_size], chưa qua softmax.
        Nếu return_attention=True, trả (logits, attention_weights), trong đó
        attention_weights có kích thước [B, T, S].

        Teacher forcing luôn bằng 1.0: đầu vào mỗi bước lấy từ tgt_in,
        kể cả khi gọi eval(). Nhãn tgt_out được dùng tính mất mát bên ngoài.
        Các bước đích đệm vẫn được tính; hàm mất mát cần bỏ qua nhãn PAD.
        Trọng số chú ý ở bước đích đệm cũng cần bỏ khi phân tích hoặc vẽ hình.
        """
        if tgt_in.ndim != 2 or tgt_in.size(0) == 0 or tgt_in.size(1) == 0:
            raise ValueError("tgt_in phải có kích thước [B, T] với B và T lớn hơn 0")
        if tgt_in.dtype != torch.long:
            raise ValueError("tgt_in phải dùng kiểu torch.long")
        if src.ndim != 2 or src.size(0) != tgt_in.size(0):
            raise ValueError("src phải có kích thước [B, S] và cùng số câu với tgt_in")
        if src_padding_mask.shape != src.shape or src_padding_mask.dtype != torch.bool:
            raise ValueError("src_padding_mask phải có kiểu bool và cùng kích thước src")
        if not isinstance(return_attention, bool):
            raise ValueError("return_attention phải là True hoặc False")

        encoder_outputs, hidden, cell, projected_keys = self.encode(src, src_lengths)
        logits_steps: list[Tensor] = []
        attention_steps: list[Tensor] = []

        # Mỗi lần gọi bộ giải mã xử lý một cột thời gian của tgt_in.
        for step in range(tgt_in.size(1)):
            step_logits, hidden, cell, step_attention = self.decoder(
                input_tokens=tgt_in[:, step],
                hidden=hidden,
                cell=cell,
                encoder_outputs=encoder_outputs,
                src_padding_mask=src_padding_mask,
                projected_keys=projected_keys,
            )
            logits_steps.append(step_logits)
            if return_attention:
                attention_steps.append(step_attention)

        # Thêm chiều thời gian: T tensor [B, V] -> một tensor [B, T, V].
        logits = torch.stack(logits_steps, dim=1)
        if return_attention:
            return logits, torch.stack(attention_steps, dim=1)
        return logits
