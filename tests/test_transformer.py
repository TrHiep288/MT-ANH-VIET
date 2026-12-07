"""Kiểm thử tính đúng đắn cho mô hình Transformer và thuật toán Beam Search."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
from src.models import Transformer
from src.tokenizer import PAD, BOS, EOS


def test_transformer_forward_and_shapes():
    vocab_size = 100
    model = Transformer(
        vocab_size=vocab_size,
        d_model=64,
        nhead=2,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=128,
        dropout=0.0,
    )
    src = torch.randint(4, vocab_size, (2, 8))
    tgt_in = torch.randint(4, vocab_size, (2, 10))
    tgt_in[:, 0] = BOS
    causal_mask = torch.ones(10, 10, dtype=torch.bool).triu(1)

    logits = model(src, tgt_in, tgt_causal_mask=causal_mask)
    assert logits.shape == (2, 10, vocab_size)


def test_transformer_greedy_and_beam_search():
    vocab_size = 50
    model = Transformer(
        vocab_size=vocab_size,
        d_model=64,
        nhead=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        d_ff=128,
        dropout=0.0,
    )
    model.eval()

    src = torch.tensor([[5, 6, 7, EOS], [8, 9, EOS, PAD]])
    src_mask = torch.tensor([[False, False, False, False], [False, False, False, True]])

    # 1. Greedy Search
    greedy_out = model.generate_greedy(src, src_padding_mask=src_mask, max_len=15)
    assert greedy_out.dim() == 2
    assert greedy_out.size(0) == 2
    assert greedy_out[:, 0].tolist() == [BOS, BOS]

    # 2. Beam Search (beam_size=3)
    beam_out = model.generate_beam_search(src, src_padding_mask=src_mask, beam_size=3, max_len=15)
    assert beam_out.dim() == 2
    assert beam_out.size(0) == 2
    assert beam_out[:, 0].tolist() == [BOS, BOS]
