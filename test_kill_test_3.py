"""Unit tests for Kill Test 3 (Issue #10) LSM delta waves and CacheBlend span replacement."""

from __future__ import annotations

import torch

from colab_kill_test_1_swa_bench import sample_stratified_indices
from colab_kill_test_3_lsm_and_blend import build_lsm_delta_waves, replace_cache_span


class _DummyLayer:
    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys = k
        self.values = v
        self.cumulative_length = int(k.shape[2])


class _DummyCache:
    def __init__(self, layers: list[_DummyLayer]) -> None:
        self.layers = layers


def test_build_lsm_delta_waves_structure() -> None:
    facts = [
        {"idx": i, "name": f"P{i}", "attr": "drink", "val": f"V{i}", "context": f"P{i}の飲み物はV{i}だよ。", "query": f"Q{i}"}
        for i in range(120)
    ]
    strat = sample_stratified_indices(100, per_bucket=16)
    w1, w2, ow_items, untouched = build_lsm_delta_waves(facts[:100], facts[100:110], facts[110:120], strat)
    assert len(ow_items) == 12
    assert sum(1 for x in ow_items if x["kind"] == "double_overwrite") == 6
    assert sum(1 for x in ow_items if x["kind"] == "single_overwrite") == 6
    assert len(untouched) == 36
    # Ensure no overlap between overwritten and untouched
    ow_idxs = {x["idx"] for x in ow_items}
    assert ow_idxs.isdisjoint(set(untouched))
    assert "P100" in w1 and "P110" in w2


def test_replace_cache_span_in_place_copy() -> None:
    k_base = torch.zeros((1, 2, 20, 4))
    v_base = torch.zeros((1, 2, 20, 4))
    k_rep = torch.ones((1, 2, 12, 4)) * 7.0
    v_rep = torch.ones((1, 2, 12, 4)) * 3.0
    base = _DummyCache([_DummyLayer(k_base, v_base)])
    rep = _DummyCache([_DummyLayer(k_rep, v_rep)])

    merged = replace_cache_span(base, rep, start=8, length=4)
    assert merged.layers[0].keys[0, 0, 7, 0].item() == 0.0
    assert merged.layers[0].keys[0, 0, 8, 0].item() == 7.0
    assert merged.layers[0].keys[0, 0, 11, 0].item() == 7.0
    assert merged.layers[0].keys[0, 0, 12, 0].item() == 0.0
    assert merged.layers[0].values[0, 0, 8, 0].item() == 3.0
    # Original base remains untouched
    assert base.layers[0].keys[0, 0, 8, 0].item() == 0.0
