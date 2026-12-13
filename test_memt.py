"""Unit tests for MYN MemT dataset generator, SGDN-2 delta-rule math, and eval metrics."""

import numpy as np
from dataset_gen import EVAL_NAMES, TRAIN_NAMES, generate_split
from eval_metrics import compute_delta_swap, summarize_eval
from memt_block import GLOBAL_LAYERS, MemTConfig, MemTMathReference


def test_dataset_zero_leakage_and_valid_spans():
    assert set(TRAIN_NAMES).isdisjoint(set(EVAL_NAMES))
    train = generate_split(100, "train", TRAIN_NAMES, "train_vals", seed=1)
    dev = generate_split(40, "dev", EVAL_NAMES, "eval_vals", seed=2)
    cats = {r["category"] for r in train}
    assert cats == {"basic", "overwrite", "mixed", "unrelated", "empty"}
    for row in train + dev:
        ctx = str(row["context"])
        for start, end in row["value_spans"]:  # type: ignore[union-attr]
            assert 0 <= start < end <= len(ctx)
            assert len(ctx[start:end]) > 0


def test_sgdn2_write_read_overwrite_and_decay():
    ref = MemTMathReference(num_channels=2, mem_dim=8)
    s0 = ref.init_state()
    rng = np.random.default_rng(7)
    k = rng.normal(size=(2, 8)).astype(np.float32)
    v_blue = rng.normal(size=(2, 8)).astype(np.float32)
    v_red = rng.normal(size=(2, 8)).astype(np.float32)
    ones = np.ones((2,), dtype=np.float32)

    # Write blue -> read returns blue exactly
    s1 = ref.commit_step(s0, k, v_blue, write_gate=ones, forget_gate=ones)
    r1 = ref.read_step(s1, k)
    assert np.allclose(r1, v_blue, atol=1e-5)

    # Overwrite same key with red -> read returns red (not blue + red!)
    s2 = ref.commit_step(s1, k, v_red, write_gate=ones, forget_gate=ones)
    r2 = ref.read_step(s2, k)
    assert np.allclose(r2, v_red, atol=1e-5)
    assert s2.shape == s0.shape  # constant state size

    # Forget gate decays magnitude when write_gate = 0
    s3 = ref.commit_step(s2, k, v_red, write_gate=np.zeros(2, np.float32), forget_gate=np.full(2, 0.5, np.float32))
    assert np.allclose(ref.read_step(s3, k), 0.5 * v_red, atol=1e-5)


def test_config_state_size_and_eval_metrics():
    cfg = MemTConfig()
    assert cfg.target_layers == GLOBAL_LAYERS
    assert cfg.state_bytes_fp16 == 8 * 8 * 256 * 256 * 2  # 8.0 MiB exact

    rows = [
        {"category": "basic", "answer": "コハク", "pred": "コハクだよ", "abstain": False},
        {"category": "overwrite", "answer": "赤", "pred": "青", "abstain": False},
        {"category": "empty", "answer": "覚えてないよ。", "pred": "それは覚えてないな", "abstain": True},
    ]
    rep = summarize_eval(rows)
    assert rep["hits"] == 2 and rep["total"] == 3
    assert compute_delta_swap([-0.5, -0.2], [-3.5, -2.2]) == 2.5
