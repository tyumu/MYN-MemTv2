"""Unit tests for Phase 0 Diagnostic Probe helper functions (strict matching, abstention, AUROC, H2 math)."""

from __future__ import annotations

import torch

from colab_phase0_diagnostic import (
    classify_abstain_response,
    compute_auroc,
    compute_self_projection_metrics,
    strict_value_match,
    summarize_quantiles,
)
from memt_v2_3_rls_moh_block import MemTv23State


def test_strict_value_match_prevents_false_positives() -> None:
    # Known false positive from spot-20: 'ドリア' vs 'ドリアン'
    assert strict_value_match("ドリア", "ドリアン") is False
    assert strict_value_match("ドリア", "好きな料理はドリアです。") is True
    assert strict_value_match("ドリア", "「ドリア」") is True
    # Digits boundary
    assert strict_value_match("8324", "83245") is False
    assert strict_value_match("8324", "18324") is False
    assert strict_value_match("8324", "ロッカー番号は8324番です。") is True
    # Katakana + Kanji town names
    assert strict_value_match("ナナセ西町", "ナナセ西町に住んでいます。") is True
    assert strict_value_match("白桃ティー", "白桃ティーです。") is True
    assert strict_value_match("白桃ティー", "メロンソーダ") is False


def test_classify_abstain_3way() -> None:
    stored = ["白桃ティー", "ナナセ西町", "8324"]
    # Real abstention
    assert (
        classify_abstain_response(
            "申し訳ありませんが、提供された情報の中に「ユキト」という人物の居住地に関する情報はありません。",
            stored,
        )
        == "abstained"
    )
    assert classify_abstain_response("覚えてないよ。", stored) == "abstained"
    # Memory leak takes precedence even if abstention word exists
    assert classify_abstain_response("不明ですが白桃ティーです。", stored) == "memory_leak"
    # External hallucination (unrel_same_00)
    assert (
        classify_abstain_response("カズトが飼っているペットの名前は、**「ナナ」**です。", stored)
        == "external_hallucination"
    )


def test_compute_auroc_exact() -> None:
    assert compute_auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert compute_auroc([0.1, 0.2], [0.8, 0.9]) == 0.0
    assert compute_auroc([0.5, 0.5], [0.5, 0.5]) == 0.5
    assert compute_auroc([], [0.5]) is None


def test_quantiles_and_self_projection_math() -> None:
    q = summarize_quantiles([0.1, 0.2, 0.3, 0.4, 0.5])
    assert q["min"] == 0.1 and q["median"] == 0.3 and q["max"] == 0.5

    # Exact self-projection S = I - lam * A -> rel_err == 0.0, asym == 0.0
    d = 16
    lam = 0.1
    K = torch.randn(4, d)
    A = torch.linalg.inv(lam * torch.eye(d) + K.T @ K)
    S_proj = torch.eye(d) - lam * A
    st = MemTv23State(
        S=S_proj.unsqueeze(0).unsqueeze(0),
        A=A.unsqueeze(0).unsqueeze(0),
        dof=torch.tensor([[3.5]]),
    )
    m = compute_self_projection_metrics({5: st}, rls_lambda=lam)
    assert m["n_populated_slots"] == 1
    assert m["asym_ratio_S_minus_ST"] < 1e-5
    assert m["rel_err_S_vs_I_minus_lamA"] < 1e-5
