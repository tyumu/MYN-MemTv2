"""Unit & numerical verification tests for MemTv2.3-RLS-MoH."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from memt_v2_3_rls_moh_block import (
    GLOBAL_LAYERS,
    AsymmetricOrthoLoRA,
    Gemma4MemTv23Manager,
    MemTv23Config,
    MemTv23RLSMoHBlock,
    MemTv23State,
    compute_matrix_diagnostics,
    compute_write_entropy,
)


def _small_cfg(num_slots: int = 1, chunk_size: int = 16) -> MemTv23Config:
    return MemTv23Config(
        hidden_size=64,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=32,
        num_slots=num_slots,
        q_rank=8,
        k_rank=8,
        v_rank=4,
        chunk_size=chunk_size,
        target_layers=(5, 11),
    )


def _sequential_sherman_morrison(
    S0: torch.Tensor,
    A0: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference sequential rank-1 Sherman-Morrison RLS update."""
    S = S0.clone()
    A = A0.clone()
    bsz, seq_len, _ = K.shape
    for t in range(seq_len):
        kt = K[:, t]  # [B, D]
        vt = V[:, t]  # [B, D]
        wt = w[:, t]  # [B]
        for b in range(bsz):
            wb = float(wt[b].item())
            if wb <= 0.0:
                continue
            kb = kt[b]
            vb = vt[b]
            Ak = A[b] @ kb
            denom = 1.0 + wb * float(torch.dot(kb, Ak).item())
            gain = (wb / denom) * Ak
            resid = vb - S[b] @ kb
            S[b] = S[b] + torch.outer(resid, gain)
            A[b] = A[b] - torch.outer(gain, Ak)
            A[b] = 0.5 * (A[b] + A[b].T)
    return S, A


def test_step0_stability_and_sparse_zero_write():
    torch.manual_seed(0)
    cfg = _small_cfg(num_slots=1)
    blk = MemTv23RLSMoHBlock(cfg)
    blk.eval()

    bsz, seq_len = 2, 10
    h = torch.randn(bsz, seq_len, cfg.hidden_size)
    k_nope = torch.randn(bsz, seq_len, 1, cfg.head_dim)
    v_nat = torch.randn(bsz, seq_len, 1, cfg.head_dim)
    q_nope = torch.randn(bsz, seq_len, cfg.num_q_heads, cfg.head_dim)
    attn_pre_o = torch.randn(bsz, seq_len, cfg.num_q_heads * cfg.head_dim)

    state0 = blk.init_state(bsz, h.device)
    out0, info0 = blk.read_and_mix(state0, h, q_nope, attn_pre_o)
    assert torch.allclose(out0, attn_pre_o, atol=1e-7)
    assert float(info0["lam_eff"].detach().abs().max()) == 0.0
    assert float(info0["hit_gamma"].detach().abs().max()) == 0.0

    # With Step 1b default init (write_bias_init=-2.0, beta_bias_init=1.0), w_soft ~ 0.087 >= 0.05
    # so Step 1 immediately activates memory writes and DoF > pop_dof_thr
    state1, aux = blk.commit(state0, h, k_nope, v_nat)
    assert float(aux["w_sparse"].detach().min()) > 0.05
    assert float(state1.dof.detach().min()) > cfg.pop_dof_thr

    # Explicit write_bias_init=-4.0 strictly zeros w_sparse == 0
    cfg_sparse0 = MemTv23Config(
        hidden_size=64,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=32,
        num_slots=1,
        q_rank=8,
        k_rank=8,
        v_rank=4,
        write_bias_init=-4.0,
        beta_bias_init=0.0,
        chunk_size=16,
        target_layers=(5, 11),
    )
    blk_s0 = MemTv23RLSMoHBlock(cfg_sparse0)
    blk_s0.eval()
    st_s0 = blk_s0.init_state(bsz, h.device)
    st_s1, aux_s0 = blk_s0.commit(st_s0, h, k_nope, v_nat)
    assert float(aux_s0["w_sparse"].detach().abs().max()) == 0.0
    assert torch.allclose(st_s1.S, st_s0.S, atol=1e-6)


def test_block_woodbury_matches_sequential_sherman_morrison():
    torch.manual_seed(42)
    cfg = _small_cfg(num_slots=1, chunk_size=12)
    blk = MemTv23RLSMoHBlock(cfg)

    bsz, seq_len, d = 2, 30, cfg.head_dim
    S0 = torch.zeros(bsz, d, d, dtype=torch.float32)
    A0 = (torch.eye(d, dtype=torch.float32) / cfg.rls_lambda).unsqueeze(0).expand(bsz, d, d).clone()
    K = F.normalize(torch.randn(bsz, seq_len, d), p=2, dim=-1)
    V = torch.randn(bsz, seq_len, d)
    # Mix of zero weights and positive weights
    w = torch.rand(bsz, seq_len) * 0.8
    w[:, ::3] = 0.0

    S_ref, A_ref = _sequential_sherman_morrison(S0, A0, K, V, w)

    # 1. Inference / Cholesky path
    S_chol, A_chol = S0.clone(), A0.clone()
    with torch.no_grad():
        for start in range(0, seq_len, cfg.chunk_size):
            end = min(start + cfg.chunk_size, seq_len)
            S_chol, A_chol = blk._block_woodbury_update(
                S_chol, A_chol, K[:, start:end], V[:, start:end], w[:, start:end]
            )
    assert torch.allclose(S_chol, S_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(A_chol, A_ref, atol=1e-4, rtol=1e-4)

    # 2. Training / sqrt-free solve path (requires_grad=True on w)
    w_req = w.clone().requires_grad_(True)
    S_trn, A_trn = S0.clone(), A0.clone()
    for start in range(0, seq_len, cfg.chunk_size):
        end = min(start + cfg.chunk_size, seq_len)
        S_trn, A_trn = blk._block_woodbury_update(
            S_trn, A_trn, K[:, start:end], V[:, start:end], w_req[:, start:end]
        )
    assert torch.allclose(S_trn, S_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(A_trn, A_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("n_facts", [10, 30])
def test_anisotropic_cone_rls_beats_pure_delta_rule(n_facts: int):
    """Simulate Gemma 4 anisotropic key cone (pairwise cos ~ 0.70) and verify RLS >> Delta."""
    torch.manual_seed(1234 + n_facts)
    d = 128
    cfg = MemTv23Config(
        hidden_size=64,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=d,
        num_slots=1,
        q_rank=8,
        k_rank=8,
        v_rank=4,
        rls_lambda=0.1,
        chunk_size=16,
    )
    blk = MemTv23RLSMoHBlock(cfg)
    blk.eval()

    # Construct anisotropic keys: k_i = normalize(mu + 0.65 * eps_i) -> pairwise cos ~ 0.70
    mu = F.normalize(torch.randn(1, d), p=2, dim=-1)
    eps = F.normalize(torch.randn(n_facts, d), p=2, dim=-1)
    K = F.normalize(mu + 0.65 * eps, p=2, dim=-1)  # [N, D]
    V = F.normalize(torch.randn(n_facts, d), p=2, dim=-1)  # [N, D] distinct values

    # Pure Delta Rule sequential commit (alpha=1.0, w=0.8)
    S_delta = torch.zeros(d, d)
    for i in range(n_facts):
        k, v = K[i], V[i]
        S_delta = S_delta + 0.8 * torch.outer(v - S_delta @ k, k)

    # Block-Woodbury RLS commit (w=0.8)
    S_rls = torch.zeros(1, d, d)
    A_rls = (torch.eye(d) / cfg.rls_lambda).unsqueeze(0)
    w = torch.full((1, n_facts), 0.8)
    with torch.no_grad():
        S_rls, A_rls = blk._block_woodbury_update(S_rls, A_rls, K.unsqueeze(0), V.unsqueeze(0), w)
    S_rls_mat = S_rls[0]

    # Measure Top-1 retrieval accuracy and mean cosine similarity against stored values
    pred_delta = (S_delta @ K.T).T  # [N, D]
    pred_rls = (S_rls_mat @ K.T).T  # [N, D]

    cos_delta = F.cosine_similarity(pred_delta, V, dim=-1).mean().item()
    cos_rls = F.cosine_similarity(pred_rls, V, dim=-1).mean().item()

    sim_delta = F.normalize(pred_delta, dim=-1) @ V.T
    sim_rls = F.normalize(pred_rls, dim=-1) @ V.T
    acc_delta = (sim_delta.argmax(dim=-1) == torch.arange(n_facts)).float().mean().item()
    acc_rls = (sim_rls.argmax(dim=-1) == torch.arange(n_facts)).float().mean().item()

    print(
        f"[Anisotropic Cone N={n_facts}] "
        f"RLS acc={acc_rls*100:.1f}% cos={cos_rls:.3f} | "
        f"Delta acc={acc_delta*100:.1f}% cos={cos_delta:.3f}"
    )
    assert acc_rls >= 0.99
    assert cos_rls > 0.85
    assert cos_rls > cos_delta + 0.20


def test_ste_dead_gate_fix_nonzero_finite_grad_at_step0():
    """Verify proj_eta receives finite non-zero gradients at Step 0 even when w_sparse == 0."""
    torch.manual_seed(7)
    cfg = MemTv23Config(
        hidden_size=64,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=32,
        num_slots=1,
        q_rank=8,
        k_rank=8,
        v_rank=4,
        write_bias_init=-4.0,
        beta_bias_init=0.0,
        chunk_size=16,
        target_layers=(5, 11),
    )
    blk = MemTv23RLSMoHBlock(cfg)
    blk.train()

    bsz, seq_len = 1, 8
    h = torch.randn(bsz, seq_len, cfg.hidden_size)
    k_nope = torch.randn(bsz, seq_len, 1, cfg.head_dim)
    v_nat = torch.randn(bsz, seq_len, 1, cfg.head_dim)

    state0 = blk.init_state(bsz, h.device)
    state1, aux = blk.commit(state0, h, k_nope, v_nat)

    # Forward write must be strictly zero at Step 0 (write_bias_init=-4.0)
    assert float(aux["w_sparse"].abs().max()) == 0.0
    assert float(state1.S.abs().max()) == 0.0

    # Backprop purely through state1.S (without even using eta_logits BCE!)
    target = torch.randn_like(state1.S)
    loss_s = F.mse_loss(state1.S, target)
    loss_s.backward()

    assert blk.proj_eta.weight.grad is not None
    assert blk.proj_eta.bias.grad is not None
    assert torch.isfinite(blk.proj_eta.weight.grad).all()
    assert torch.isfinite(blk.proj_eta.bias.grad).all()
    assert float(blk.proj_eta.weight.grad.abs().sum()) > 0.0
    assert float(blk.proj_eta.bias.grad.abs().sum()) > 0.0

    # Also verify Write-Gate BCE path on aux["eta_logits"]
    blk.zero_grad()
    _state2, aux2 = blk.commit(state0, h, k_nope, v_nat)
    target_mask = torch.zeros_like(aux2["eta_logits"])
    target_mask[:, 2:5, :] = 1.0
    loss_wg = F.binary_cross_entropy_with_logits(aux2["eta_logits"], target_mask)
    loss_wg.backward()
    assert torch.isfinite(blk.proj_eta.weight.grad).all()
    assert float(blk.proj_eta.bias.grad.abs().sum()) > 0.0


def test_cholesky_positive_definiteness_under_near_duplicate_keys():
    """64 nearly identical keys (cos >= 0.99999) must not trigger Cholesky errors or NaNs."""
    torch.manual_seed(99)
    cfg = _small_cfg(num_slots=1, chunk_size=16)
    blk = MemTv23RLSMoHBlock(cfg)
    blk.eval()

    d = cfg.head_dim
    base_k = F.normalize(torch.randn(1, 1, d), p=2, dim=-1)
    noise = torch.randn(1, 64, d) * 1e-3
    K = F.normalize(base_k + noise, p=2, dim=-1)
    # Confirm pairwise cosine >= 0.99999
    cos_min = float((K[0] @ K[0].T).min().item())
    assert cos_min >= 0.9999

    V = torch.randn(1, 64, d)
    w = torch.ones(1, 64)

    S = torch.zeros(1, d, d, dtype=torch.float32)
    A = (torch.eye(d, dtype=torch.float32) / cfg.rls_lambda).unsqueeze(0)
    with torch.no_grad():
        for start in range(0, 64, cfg.chunk_size):
            end = start + cfg.chunk_size
            S, A = blk._block_woodbury_update(S, A, K[:, start:end], V[:, start:end], w[:, start:end])

    assert torch.isfinite(S).all()
    assert torch.isfinite(A).all()
    eigvals = torch.linalg.eigvalsh(A[0])
    assert float(eigvals.min().item()) > 0.0


def test_multi_slot_g4_ortho_cross_head_readout_and_save_load(tmp_path):
    torch.manual_seed(2026)
    cfg = _small_cfg(num_slots=4, chunk_size=16)
    mgr = Gemma4MemTv23Manager(cfg)

    # 1. Check AsymmetricOrthoLoRA exact cross-slot orthogonality B[i] B[j]^T = 0
    blk = mgr.blocks["5"]
    B_k = blk.k_lora.B.detach()  # [4, r, D]
    for i in range(4):
        for j in range(i + 1, 4):
            dot = B_k[i] @ B_k[j].T
            assert float(dot.abs().max().item()) < 1e-5

    # 2. Check parameter_groups split
    groups = mgr.parameter_groups(main_lr=3e-4, fast_lr=1e-3)
    assert len(groups) == 2
    assert groups[0]["lr"] == 3e-4
    assert groups[1]["lr"] == 1e-3
    total_grouped = sum(p.numel() for g in groups for p in g["params"])
    total_all = sum(p.numel() for p in mgr.parameters())
    assert total_grouped == total_all

    # 3. Activate write gate and commit 4 turns into 4 slots in eval mode
    with torch.no_grad():
        blk.proj_eta.bias.fill_(3.0)
        blk.proj_beta.bias.fill_(2.0)
    mgr.eval()
    states = mgr.init_states(1, torch.device("cpu"))
    stored_slots = []
    for _ in range(4):
        h = torch.randn(1, 6, cfg.hidden_size)
        k_nope = torch.randn(1, 6, 1, cfg.head_dim)
        v_nat = torch.randn(1, 6, 1, cfg.head_dim)
        states[5], aux = blk.commit(states[5], h, k_nope, v_nat)
        stored_slots.append(int(aux["slot_idx"].item()))
    # Phase-1 seeding must fill all 4 distinct slots
    assert sorted(stored_slots) == [0, 1, 2, 3]
    assert (states[5].dof[0] > cfg.pop_dof_thr).all()

    # Cross-head readout across all 4 slots
    h_q = torch.randn(1, 3, cfg.hidden_size)
    q_nope = torch.randn(1, 3, cfg.num_q_heads, cfg.head_dim)
    attn_pre_o = torch.randn(1, 3, cfg.num_q_heads * cfg.head_dim)
    mixed, info = blk.read_and_mix(states[5], h_q, q_nope, attn_pre_o)
    assert mixed.shape == attn_pre_o.shape
    assert torch.isfinite(mixed).all()
    assert info["read_alpha"].shape == (1, 3, cfg.num_q_heads, 4)
    assert torch.allclose(info["read_alpha"].sum(dim=-1), torch.ones(1, 3, cfg.num_q_heads), atol=1e-5)

    # Save & load FP16 state round-trip
    out_path = tmp_path / "states_v23.pt"
    mgr.save_states(states, str(out_path))
    loaded = mgr.load_states(str(out_path), torch.device("cpu"))
    assert set(loaded.keys()) == set(states.keys())
    assert torch.allclose(loaded[5].S, states[5].S, atol=1e-2, rtol=1e-2)
    assert torch.allclose(loaded[5].A, states[5].A, atol=2e-2, rtol=1e-2)
    assert torch.allclose(loaded[5].dof, states[5].dof, atol=1e-5)


def test_diagnostics_and_default_gemma4_config_budget():
    # Verify Gemma 4 12B full config state size (G=1 -> 8 MiB, G=4 -> 32 MiB)
    cfg_g1 = MemTv23Config(num_slots=1)
    cfg_g4 = MemTv23Config(num_slots=4)
    assert cfg_g1.target_layers == GLOBAL_LAYERS
    assert cfg_g1.state_bytes_fp16 == 8 * 1024 * 1024
    assert cfg_g4.state_bytes_fp16 == 32 * 1024 * 1024

    # Diagnostics on rank-1 vs rank-4 orthogonal state
    d = 16
    u = torch.eye(d)
    s_rank1 = torch.outer(u[0], u[0]).view(1, 1, d, d)
    s_rank4 = sum(torch.outer(u[i], u[i]) for i in range(4)).view(1, 1, d, d)
    a_dummy = torch.eye(d).view(1, 1, d, d)

    diag1 = compute_matrix_diagnostics(MemTv23State(S=s_rank1, A=a_dummy, dof=torch.tensor([[1.0]])))
    diag4 = compute_matrix_diagnostics(MemTv23State(S=s_rank4, A=a_dummy, dof=torch.tensor([[4.0]])))
    assert abs(diag1["erank"] - 1.0) < 1e-2
    assert abs(diag1["sigma1_energy_ratio"] - 1.0) < 1e-3
    assert abs(diag4["erank"] - 4.0) < 1e-2
    assert abs(diag4["sigma1_energy_ratio"] - 0.25) < 1e-3

    # Write entropy: uniform 4 slots -> ln(4) ~ 1.3863, collapsed -> 0.0
    h_unif = compute_write_entropy(torch.tensor([10, 10, 10, 10]))
    h_coll = compute_write_entropy(torch.tensor([40, 0, 0, 0]))
    assert abs(h_unif - math.log(4)) < 1e-3
    assert h_coll == 0.0


def test_asymmetric_ortho_lora_rejects_overflow():
    with pytest.raises(ValueError):
        AsymmetricOrthoLoRA(hidden_size=32, head_dim=16, num_slots=4, rank=8)


def test_sparse_loss_does_not_crush_proj_beta():
    """Regression guard for Step 1 Run 1: loss_sparse must only touch eta, never proj_beta."""
    torch.manual_seed(11)
    cfg = _small_cfg(num_slots=1)
    blk = MemTv23RLSMoHBlock(cfg)
    blk.train()
    h = torch.randn(1, 8, cfg.hidden_size)
    k_nope = torch.randn(1, 8, 1, cfg.head_dim)
    v_nat = torch.randn(1, 8, 1, cfg.head_dim)
    st0 = blk.init_state(1, h.device)
    blk.commit(st0, h, k_nope, v_nat)
    aux_l = blk.compute_aux_losses(c_bal=0.0, c_z=0.0, c_sparse=1.0)
    aux_l["loss_aux_total"].backward()
    assert blk.proj_eta.bias.grad is not None
    assert float(blk.proj_eta.bias.grad.abs().sum()) > 0.0
    assert blk.proj_beta.bias.grad is None
    assert blk.proj_beta.weight.grad is None

