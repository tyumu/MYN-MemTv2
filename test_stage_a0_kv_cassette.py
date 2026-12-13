"""Unit tests for kv_cassette.py (Stage A0 Native DynamicCache KV Cassette)."""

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
)


class DummyRotaryEmb:
    """Exact RoPE module supporting full or partial rotary dim."""

    def __init__(self, rot_dim: int, base: float = 10000.0):
        self.rot_dim = rot_dim
        self.inv_freq = 1.0 / (base ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor, layer_type: str | None = None):
        # position_ids: [B, T]
        freqs = torch.einsum("bt,d->btd", position_ids.float(), self.inv_freq.to(position_ids.device))
        emb = torch.cat((freqs, freqs), dim=-1)  # [B, T, rot_dim]
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)

    def __call__(self, x: torch.Tensor, position_ids: torch.Tensor, layer_type: str | None = None):
        return self.forward(x, position_ids, layer_type=layer_type)


class DummyLayerCacheV5:
    def __init__(self, k: torch.Tensor, v: torch.Tensor):
        self.keys = k
        self.values = v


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

    # Shift post-RoPE keys by +delta
    cos_d, sin_d = rot(k_at_0, torch.full_like(pos_0, delta))
    k_shifted = apply_rope_to_key(k_at_0, cos_d, sin_d)

    # Direct RoPE at pos_0 + delta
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
    # Non-rotary tail channels must be untouched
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


def test_concat_kv_cassettes_with_rope_shift():
    torch.manual_seed(2)
    rot = DummyRotaryEmb(rot_dim=32)
    k1_raw = torch.randn(1, 1, 5, 32)
    k2_raw = torch.randn(1, 1, 7, 32)
    v1 = torch.randn(1, 1, 5, 32)
    v2 = torch.randn(1, 1, 7, 32)

    c1_cos, c1_sin = rot(k1_raw, torch.arange(5).unsqueeze(0))
    c2_cos, c2_sin = rot(k2_raw, torch.arange(7).unsqueeze(0))
    c1 = DummyDynamicCacheV5([(apply_rope_to_key(k1_raw, c1_cos, c1_sin), v1)])
    c2 = DummyDynamicCacheV5([(apply_rope_to_key(k2_raw, c2_cos, c2_sin), v2)])

    merged = concat_kv_cassettes([c1, c2], apply_rope_shift=True, rotary_emb_per_layer={0: (rot, None)})
    k_merged, v_merged = get_cache_kv(merged, 0)
    assert k_merged.shape == (1, 1, 12, 32)
    assert torch.equal(v_merged, torch.cat([v1, v2], dim=2))

    # Compare k2 slice against direct encoding at positions 5..11
    d_cos, d_sin = rot(k2_raw, torch.arange(5, 12).unsqueeze(0))
    k2_direct = apply_rope_to_key(k2_raw, d_cos, d_sin)
    assert torch.allclose(k_merged[:, :, 5:, :], k2_direct, atol=1e-5, rtol=1e-5)


def test_footprint_accounting_and_sliding_mask_hook():
    pairs = [(torch.zeros(1, 1, 10, 64), torch.zeros(1, 1, 10, 64)) for _ in range(48)]
    c = DummyDynamicCacheV5(pairs)
    fp = compute_cassette_footprint_mib(c, global_layers=GLOBAL_LAYERS)
    assert fp["compression_ratio_full_over_g8"] == 6.0
    assert fp["full_fp16_mib"] > fp["global8_fp16_mib"] > 0

    hook = make_sliding_prefix_mask_hook(prefix_len=10)
    mask = torch.zeros(1, 1, 4, 14, dtype=torch.float32)
    out = hook(None, (), {"attention_mask": mask})
    assert out is not None
    _, new_kwargs = out
    new_mask = new_kwargs["attention_mask"]
    assert torch.all(new_mask[..., :10] < -1e30)
    assert torch.all(new_mask[..., 10:] == 0.0)
    # Original mask untouched
    assert torch.all(mask == 0.0)
