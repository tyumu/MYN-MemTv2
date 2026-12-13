"""Unit tests for MemTv2.1 hit_gamma abstention gate & SNR scaling."""

import math

import torch

from memt_v2_1_block import Gemma4MemTv21Block, Gemma4MemTv21Manager, MemTv21Config


def test_empty_state_zero_leakage():
    cfg = MemTv21Config(hidden_size=64, num_q_heads=4, num_kv_heads=1, head_dim=32, q_rank=8, k_rank=8, v_rank=8)
    blk = Gemma4MemTv21Block(cfg)
    s0 = blk.init_state(1, torch.device("cpu"), torch.float32)
    h = torch.randn(1, 5, 64)
    q_nope = torch.randn(1, 5, 4, 32)
    attn_pre_o = torch.randn(1, 5, 4 * 32)

    mixed, _hit_logit, lam_eff = blk.read_and_mix(h, q_nope, attn_pre_o, s0)
    assert torch.allclose(lam_eff, torch.zeros_like(lam_eff), atol=1e-7)
    assert torch.allclose(mixed, attn_pre_o, atol=1e-6)


def test_snr_separates_hit_vs_unrelated_across_n():
    torch.manual_seed(42)
    d = 512
    cfg = MemTv21Config(hidden_size=64, num_q_heads=4, num_kv_heads=1, head_dim=d, q_rank=4, k_rank=4, v_rank=4)
    blk = Gemma4MemTv21Block(cfg)
    h = torch.zeros(1, 1, 64)  # zero h -> dq == 0

    for n_facts in (1, 10, 50, 100):
        # Construct N random unit keys and RMS-normalized values (||v|| ~ sqrt(d))
        keys = torch.nn.functional.normalize(torch.randn(n_facts, d), p=2, dim=-1)
        vals = torch.nn.functional.normalize(torch.randn(n_facts, d), p=2, dim=-1) * math.sqrt(d)
        state = torch.zeros(1, 1, d, d)
        for i in range(n_facts):
            kt = keys[i]
            vt = vals[i]
            v_pred = state[0, 0] @ kt
            state[0, 0] = state[0, 0] + torch.outer(vt - v_pred, kt)

        # Matched query vs unrelated query
        q_hit = keys[0].view(1, 1, 1, d).expand(1, 1, 4, d)
        q_unrel = torch.nn.functional.normalize(torch.randn(1, 1, 4, d), p=2, dim=-1)

        _, logit_hit, gamma_hit = blk.compute_readout_and_hit(h, q_hit, state)
        _, logit_unrel, gamma_unrel = blk.compute_readout_and_hit(h, q_unrel, state)
        assert float(logit_hit.mean()) > float(logit_unrel.mean()) + 1.0, f"Failed separation at N={n_facts}"
        assert float(gamma_hit.mean()) > float(gamma_unrel.mean()) + 0.15, f"Gamma too close at N={n_facts}"


def test_state_bytes_and_param_count():
    cfg = MemTv21Config()
    assert cfg.state_bytes_fp16 == 4 * 1024 * 1024  # exact 4.0 MiB
    mgr = Gemma4MemTv21Manager(cfg)
    n_params = sum(p.numel() for p in mgr.parameters())
    assert 10_000_000 < n_params < 10_200_000
