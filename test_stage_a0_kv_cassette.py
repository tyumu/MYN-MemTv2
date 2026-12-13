"""Unit tests for kv_cassette.py (Stage A0 / A0.5 Native DynamicCache KV Cassette)."""

from __future__ import annotations

import torch

from kv_cassette import (
    GLOBAL_LAYERS,
    apply_rope_to_key,
    clone_cache,
    compute_cassette_footprint_mib,
    concat_kv_cassettes,
    get_cache_kv,
    get_cache_seq_len,
    get_num_cache_layers,
    make_sliding_prefix_mask_hook,
    slice_cache,
)


class DummyRotaryEmb:
    """Exact RoPE module supporting full or partial rotary dim."""

    def __init__(self, rot_dim: int, base: float = 10000.0):
        self.rot_dim = rot_dim
        self.inv_freq = 1.0 / (base ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor, layer_type: str | None = None):
        freqs = torch.einsum("bt,d->btd", position_ids.float(), self.inv_freq.to(position_ids.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)

    def __call__(self, x: torch.Tensor, position_ids: torch.Tensor, layer_type: str | None = None):
        return self.forward(x, position_ids, layer_type=layer_type)


class DummyLayerCacheV5:
    def __init__(self, k: torch.Tensor, v: torch.Tensor):
        self.keys = k
        self.values = v
        self.cumulative_length = int(k.shape[2])


class DummyDynamicCacheV5:
    def __init__(self, pairs: list[tuple[torch.Tensor, torch.Tensor]]):
        self.layers = [DummyLayerCacheV5(k, v) for k, v in pairs]


class DummyDynamicCacheV4:
    def __init__(self, pairs: list[tuple[torch.Tensor, torch.Tensor]]):
        self.key_cache = [k for k, _ in pairs]
        self.value_cache = [v for _, v in pairs]


def test_rope_shift_group_property_full_dim():
    torch.manual_seed(0)
    rot = DummyRotaryEmb(rot_dim=64, base=1_000_000.0)
    k_raw = torch.randn(1, 4, 12, 64, dtype=torch.float32)
    pos_0 = torch.arange(12).unsqueeze(0)
    delta = 37
    pos_shifted = pos_0 + delta

    cos_0, sin_0 = rot(k_raw, pos_0)
    k_at_0 = apply_rope_to_key(k_raw, cos_0, sin_0)

    cos_d, sin_d = rot(k_at_0, torch.full_like(pos_0, delta))
    k_shifted = apply_rope_to_key(k_at_0, cos_d, sin_d)

    cos_direct, sin_direct = rot(k_raw, pos_shifted)
    k_direct = apply_rope_to_key(k_raw, cos_direct, sin_direct)

    assert torch.allclose(k_shifted, k_direct, atol=1e-5, rtol=1e-5)


def test_rope_shift_group_property_partial_dim():
    torch.manual_seed(1)
    rot = DummyRotaryEmb(rot_dim=32, base=10000.0)
    k_raw = torch.randn(1, 2, 8, 64, dtype=torch.float32)
    pos_0 = torch.arange(8).unsqueeze(0)
    delta = 19

    cos_0, sin_0 = rot(k_raw, pos_0)
    k_at_0 = apply_rope_to_key(k_raw, cos_0, sin_0)

    cos_d, sin_d = rot(k_at_0, torch.full_like(pos_0, delta))
    k_shifted = apply_rope_to_key(k_at_0, cos_d, sin_d)

    cos_direct, sin_direct = rot(k_raw, pos_0 + delta)
    k_direct = apply_rope_to_key(k_raw, cos_direct, sin_direct)

    assert torch.allclose(k_shifted, k_direct, atol=1e-5, rtol=1e-5)
    assert torch.equal(k_shifted[..., 32:], k_raw[..., 32:])


def test_cache_adapters_v4_and_v5_and_clone_isolation():
    k0 = torch.ones(1, 2, 5, 16)
    v0 = torch.full((1, 2, 5, 16), 2.0)
    for cls in (DummyDynamicCacheV4, DummyDynamicCacheV5):
        c = cls([(k0.clone(), v0.clone())])
        assert get_num_cache_layers(c) == 1
        assert get_cache_seq_len(c, 0) == 5
        c_copy = clone_cache(c)
        kc, _ = get_cache_kv(c_copy, 0)
        kc.zero_()
        k_orig, _ = get_cache_kv(c, 0)
        assert float(k_orig.sum().item()) == float(k0.sum().item())


def test_bos_anchored_slice_and_concat_with_rope_shift():
    """Verify BOS-anchored encoding: anchor(4) + fact1(5) + fact2(7) matches contiguous pos 0..15."""
    torch.manual_seed(3)
    rot = DummyRotaryEmb(rot_dim=32)
    k_anc = torch.randn(1, 1, 4, 32)
    k_f1 = torch.randn(1, 1, 5, 32)
    k_f2 = torch.randn(1, 1, 7, 32)
    v_anc = torch.randn(1, 1, 4, 32)
    v_f1 = torch.randn(1, 1, 5, 32)
    v_f2 = torch.randn(1, 1, 7, 32)

    # Anchor encoded at 0..3
    ca, sa = rot(k_anc, torch.arange(0, 4).unsqueeze(0))
    anc_cache = DummyDynamicCacheV5([(apply_rope_to_key(k_anc, ca, sa), v_anc)])

    # Fact 1 encoded anchored at 4..8, then sliced off anchor
    c1, s1 = rot(k_f1, torch.arange(4, 9).unsqueeze(0))
    f1_full = DummyDynamicCacheV5(
        [(torch.cat([apply_rope_to_key(k_anc, ca, sa), apply_rope_to_key(k_f1, c1, s1)], dim=2),
          torch.cat([v_anc, v_f1], dim=2))]
    )
    f1_slice = slice_cache(f1_full, 4)

    # Fact 2 encoded anchored at 4..10, then sliced off anchor
    c2, s2 = rot(k_f2, torch.arange(4, 11).unsqueeze(0))
    f2_full = DummyDynamicCacheV5(
        [(torch.cat([apply_rope_to_key(k_anc, ca, sa), apply_rope_to_key(k_f2, c2, s2)], dim=2),
          torch.cat([v_anc, v_f2], dim=2))]
    )
    f2_slice = slice_cache(f2_full, 4)

    merged = concat_kv_cassettes(
        [anc_cache, f1_slice, f2_slice],
        apply_rope_shift=True,
        rotary_emb_per_layer={0: (rot, None)},
        encoded_start_positions=[0, 4, 4],
    )
    assert get_cache_seq_len(merged, 0) == 16
    assert merged.layers[0].cumulative_length == 16
    k_m, v_m = get_cache_kv(merged, 0)
    assert k_m.shape == (1, 1, 16, 32)
    assert torch.equal(v_m, torch.cat([v_anc, v_f1, v_f2], dim=2))

    # Fact 2 slice must now sit at exact positions 9..15
    c2_dir, s2_dir = rot(k_f2, torch.arange(9, 16).unsqueeze(0))
    k_f2_direct = apply_rope_to_key(k_f2, c2_dir, s2_dir)
    assert torch.allclose(k_m[:, :, 9:, :], k_f2_direct, atol=1e-5, rtol=1e-5)


def test_footprint_accounting_and_sliding_mask_hook_bos_preserve():
    pairs = [(torch.zeros(1, 1, 10, 64), torch.zeros(1, 1, 10, 64)) for _ in range(48)]
    c = DummyDynamicCacheV5(pairs)
    fp = compute_cassette_footprint_mib(c, global_layers=GLOBAL_LAYERS)
    assert fp["compression_ratio_full_over_g8"] == 6.0

    # mask_start=1 preserves pos=0 (<bos>) while blocking 1..9
    hook = make_sliding_prefix_mask_hook(prefix_len=10, mask_start=1)
    mask = torch.zeros(1, 1, 4, 14, dtype=torch.float32)
    out = hook(None, (), {"attention_mask": mask})
    assert out is not None
    _, new_kwargs = out
    new_mask = new_kwargs["attention_mask"]
    assert torch.all(new_mask[..., 0] == 0.0)
    assert torch.all(new_mask[..., 1:10] < -1e30)
    assert torch.all(new_mask[..., 10:] == 0.0)
