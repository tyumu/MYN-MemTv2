"""Unit tests for Kill Test 2 (Issue #9) KV quantization and Japanese TF-IDF retriever."""

from __future__ import annotations

import torch

from colab_kill_test_2_kv_quant_rag import (
    JapaneseCharTfIdfRetriever,
    quantize_dequantize_blockwise,
)


def test_quantize_dequantize_blockwise_q8_and_q4() -> None:
    torch.manual_seed(42)
    x = torch.randn((1, 8, 64, 256), dtype=torch.bfloat16)

    q8, b8 = quantize_dequantize_blockwise(x, bits=8, group_size=32)
    assert q8.shape == x.shape
    assert q8.dtype == x.dtype
    # 1 byte/elem + 2 bytes per 32 elems = 1.0625 bytes/elem
    assert b8 == x.numel() + (x.numel() // 32) * 2
    max_err_8 = (x.float() - q8.float()).abs().max().item()
    assert max_err_8 < 0.05

    q4, b4 = quantize_dequantize_blockwise(x, bits=4, group_size=32)
    assert q4.shape == x.shape
    assert q4.dtype == x.dtype
    assert b4 == (x.numel() // 2) + (x.numel() // 32) * 2
    max_err_4 = (x.float() - q4.float()).abs().max().item()
    assert max_err_4 < 0.6


def test_japanese_char_tfidf_retriever() -> None:
    docs = [
        "今日は朝から少し曇っていて洗濯物を迷ったよ。",
        "カズトの好きな飲み物は白桃ティーだよ。",
        "レントが今住んでる町はミナモ港市だよ。",
        "ハナコの暗証番号は8913だよ。",
    ]
    ret = JapaneseCharTfIdfRetriever(docs)
    top = ret.retrieve("カズトの好きな飲み物って何だっけ？", top_k=2)
    assert len(top) == 2
    assert top[0][0] == 1  # exact hit at rank 1
    assert ret.index_size_kib() > 0
