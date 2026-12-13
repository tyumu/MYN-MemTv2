"""Unit tests for Kill Test 1 (Issue #8) benchmark helpers and SWA-aware mask hook."""

from __future__ import annotations

import torch

from colab_kill_test_1_swa_bench import (
    build_memory_text,
    build_overwrite_suite,
    is_false_refusal,
    make_swa_aware_prefix_mask_hook,
    sample_stratified_indices,
    wilson_ci_95,
)


def test_wilson_ci_95_bounds() -> None:
    lo, hi = wilson_ci_95(9, 10)
    assert 0.55 <= lo <= 0.65
    assert 0.96 <= hi <= 0.99
    lo2, hi2 = wilson_ci_95(48, 48)
    assert lo2 > 0.90 and hi2 == 1.0
    assert wilson_ci_95(0, 0) == (0.0, 0.0)


def test_sample_stratified_indices_uniform_thirds() -> None:
    s50 = sample_stratified_indices(50, per_bucket=16)
    assert len(s50["head"]) == 16
    assert len(s50["mid"]) == 16
    assert len(s50["tail"]) == 16
    assert max(s50["head"]) < min(s50["mid"])
    assert max(s50["mid"]) < min(s50["tail"])
    assert s50["head"][0] == 0
    assert s50["tail"][-1] == 49
    # Ensure no duplicates
    all_idxs = s50["head"] + s50["mid"] + s50["tail"]
    assert len(set(all_idxs)) == 48


def test_build_memory_text_with_noise() -> None:
    facts = [{"idx": i, "context": f"fact_{i}"} for i in range(6)]
    clean = build_memory_text(facts, noise_every=0)
    assert clean.splitlines() == [f"fact_{i}" for i in range(6)]
    noisy = build_memory_text(facts, noise_every=2, noise_lines_per_gap=2)
    assert len(noisy.splitlines()) == 6 + 3 * 2


def test_build_overwrite_suite_distinct_values() -> None:
    facts = [
        {"idx": i, "name": f"P{i}", "attr": "drink", "val": f"V{i}", "context": f"P{i}の飲み物はV{i}だよ。", "query": f"Q{i}"}
        for i in range(30)
    ]
    strat = sample_stratified_indices(30, per_bucket=5)
    tail_lines, items = build_overwrite_suite(facts, strat, per_bucket=4)
    assert len(items) == 12
    assert len(tail_lines) > 24
    for item in items:
        assert item["orig_val"] != item["v1"]
        assert item["latest_val"] != item["v1"]
        assert item["latest_val"] != item["orig_val"]


def test_swa_aware_prefix_mask_hook_below_and_above_window() -> None:
    # Case 1: prefix_len < sliding_window -> keeps pos=0 (<bos>), masks [1:cached_prefix_cols]
    hits = [0]
    live_ref = [10]
    hook = make_swa_aware_prefix_mask_hook(
        prefix_len=100, live_tokens_ref=live_ref, sliding_window=512, keep_bos=True, hook_hits_ref=hits
    )
    mask = torch.zeros((1, 1, 10, 110), dtype=torch.float32)
    res = hook(None, (), {"attention_mask": mask})
    assert res is not None
    out_mask = res[1]["attention_mask"]
    assert hits[0] == 1
    assert out_mask[0, 0, 0, 0].item() == 0.0  # <bos> preserved
    assert out_mask[0, 0, 0, 1].item() < -1e30  # prefix fact masked
    assert out_mask[0, 0, 0, 99].item() < -1e30
    assert out_mask[0, 0, 0, 100].item() == 0.0  # live query preserved

    # Case 2: prefix_len >= sliding_window -> <bos> already evicted, masks [0:cached_prefix_cols]
    hits2 = [0]
    live_ref2 = [10]
    hook2 = make_swa_aware_prefix_mask_hook(
        prefix_len=2500, live_tokens_ref=live_ref2, sliding_window=512, keep_bos=True, hook_hits_ref=hits2
    )
    # SlidingWindowLayer exposes at most W + q_len = 522 columns, NOT 2510!
    mask2 = torch.zeros((1, 1, 10, 522), dtype=torch.float32)
    res2 = hook2(None, (), {"attention_mask": mask2})
    assert res2 is not None
    out_mask2 = res2[1]["attention_mask"]
    assert hits2[0] == 1
    assert out_mask2[0, 0, 0, 0].item() < -1e30  # column 0 is NOT <bos>, so masked
    assert out_mask2[0, 0, 0, 511].item() < -1e30
    assert out_mask2[0, 0, 0, 512].item() == 0.0  # live query preserved


def test_is_false_refusal() -> None:
    assert is_false_refusal("覚えていません。") is True
    assert is_false_refusal("申し訳ありませんが、記憶にありません。") is True
    assert is_false_refusal("") is True
    assert is_false_refusal("おはよう！今日もいい一日にしようね。") is False
    assert is_false_refusal("東京です。") is False
