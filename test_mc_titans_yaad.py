"""CPU unit & E2E verification tests for MC-Titans-YAAD-G8 and KT-Nuance-v1."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from kt_nuance_dataset import (
    build_meta_calibration_dataset,
    build_test1_paraphrase_episodes,
    build_test2_afterglow_pairs,
    build_test3_flood_stream,
)
from mc_titans_yaad_block import (
    GLOBAL_LAYERS,
    Gemma4MCTitansManager,
    MCTitansConfig,
    MCTitansYAADBlock,
    compute_vividness,
    fast_mlp_forward,
    yaad_huber_loss,
)


def _small_cfg(use_capsules: bool = True, max_capsules: int = 8) -> MCTitansConfig:
    return MCTitansConfig(
        hidden_size=64,
        d_mem=32,
        mlp_hidden=32,
        adapter_hidden=32,
        use_capsules=use_capsules,
        max_capsules=max_capsules,
        target_layers=(5, 11),
    )


def test_step0_exact_identity():
    torch.manual_seed(0)
    cfg = _small_cfg()
    blk = MCTitansYAADBlock(cfg)
    blk.eval()
    st = blk.init_state()

    h = torch.randn(2, 6, cfg.hidden_size)
    delta_h, info = blk.forward_read(h, st)
    assert torch.allclose(delta_h, torch.zeros_like(h), atol=1e-7)
    assert info["gate_max"] == 0.0

    # Even after a write, zero-init w_out preserves exact identity at Step 0
    blk.commit_episode(st, h[:, :3], h[:, 3:], vividness=0.8, force_write=True)
    delta_after, _ = blk.forward_read(h, st)
    assert torch.allclose(delta_after, torch.zeros_like(h), atol=1e-7)


def test_qkv_non_collinearity_and_spherical_centering():
    torch.manual_seed(7)
    cfg = _small_cfg()
    blk = MCTitansYAADBlock(cfg)
    st = blk.init_state()

    # Inject a strong common directional bias (simulating Japanese syntax cone)
    common_dir = F.normalize(torch.randn(1, cfg.hidden_size), p=2, dim=-1) * 3.0
    h_cue = common_dir + 0.3 * torch.randn(16, cfg.hidden_size)
    h_exp = common_dir + 0.3 * torch.randn(16, cfg.hidden_size)

    k, v = blk.project_kv(h_cue, h_exp, st, update_ema=True)
    cos_kv = F.cosine_similarity(k, F.normalize(v, p=2, dim=-1), dim=-1).abs().mean()
    assert float(cos_kv.item()) < 0.45, f"Expected non-collinear K/V, got |cos|={cos_kv.item():.3f}"
    assert st.mu_k_initialized is True


def test_yaad_huber_outlier_gradient_clipping():
    torch.manual_seed(11)
    delta = 0.5
    pred = torch.zeros(1, 32, requires_grad=True)
    target_small = torch.ones(1, 32) * 0.02
    loss_small = yaad_huber_loss(pred, target_small, delta=delta)
    (grad_small,) = torch.autograd.grad(loss_small, pred)

    # Massive outlier error (norm >> delta)
    pred_out = torch.zeros(1, 32, requires_grad=True)
    target_outlier = torch.ones(1, 32) * 100.0
    loss_out = yaad_huber_loss(pred_out, target_outlier, delta=delta)
    (grad_out,) = torch.autograd.grad(loss_out, pred_out)

    norm_small = float(torch.linalg.vector_norm(grad_small).item())
    norm_out = float(torch.linalg.vector_norm(grad_out).item())
    assert norm_small < delta
    assert abs(norm_out - delta) < 1e-4, f"Expected bounded grad norm ~{delta}, got {norm_out}"


def test_omega_protection_against_20_noisy_writes():
    torch.manual_seed(21)
    cfg = MCTitansConfig(
        hidden_size=64,
        d_mem=32,
        mlp_hidden=32,
        adapter_hidden=32,
        use_capsules=False,
        eta_max=0.25,
        lambda_decay=0.08,
        target_layers=(5, 11),
    )
    blk = MCTitansYAADBlock(cfg)
    st = blk.init_state()

    h_vivid_cue = torch.randn(1, 4, cfg.hidden_size)
    h_vivid_exp = torch.randn(1, 4, cfg.hidden_size) * 1.5

    # Compute vivid key & target v_vivid
    k_vivid, v_vivid = blk.project_kv(h_vivid_cue.mean(dim=1), h_vivid_exp.mean(dim=1), st, update_ema=False)

    # Write vivid pattern 8 times so it forms a strong attractor and tags Omega
    for _ in range(8):
        blk.commit_episode(st, h_vivid_cue, h_vivid_exp, vividness=0.90, force_write=True)

    omega_norm = float(torch.linalg.vector_norm(st.omega.w3).item())
    assert omega_norm > 0.0, "Expected Omega trace to be tagged on high-V_e write"

    r_before = fast_mlp_forward(k_vivid, st.weights)
    cos_before = float(F.cosine_similarity(r_before, v_vivid, dim=-1).item())
    assert cos_before > 0.4, f"Expected strong vivid attractor before flood, got {cos_before:.3f}"

    # Flood with 20 low-vividness noisy writes
    for _ in range(20):
        noise_cue = torch.randn(1, 4, cfg.hidden_size)
        noise_exp = torch.randn(1, 4, cfg.hidden_size)
        blk.commit_episode(st, noise_cue, noise_exp, vividness=0.15, force_write=True)

    r_after = fast_mlp_forward(k_vivid, st.weights)
    cos_after = float(F.cosine_similarity(r_after, v_vivid, dim=-1).item())
    assert cos_after > 0.5 * cos_before, f"Vivid pattern collapsed: before={cos_before:.3f}, after={cos_after:.3f}"


def test_power_law_decay_and_spacing_effect_rehearsal():
    torch.manual_seed(33)
    cfg = _small_cfg(use_capsules=True, max_capsules=8)
    blk = MCTitansYAADBlock(cfg)
    with torch.no_grad():
        blk.w_out.weight.normal_(std=0.05)
        blk.read_gate_mlp[-1].bias.fill_(2.0)  # Open gate so rehearsal triggers deterministically
    st = blk.init_state()

    h_cue = torch.randn(1, 4, cfg.hidden_size)
    h_exp = torch.randn(1, 4, cfg.hidden_size)
    blk.commit_episode(st, h_cue, h_exp, vividness=0.60, t_now=0.0, force_write=True)
    assert len(st.capsules) == 1
    cap = st.capsules[0]

    # Power-law decay monotonicity
    act_0 = cap.activity(0.0, cfg.t0_days)
    act_2 = cap.activity(2.0, cfg.t0_days)
    act_8 = cap.activity(8.0, cfg.t0_days)
    assert act_0 > act_2 > act_8 > 0.0

    # Immediate repeat at t=0.0 should NOT boost strength (1 - freshness == 0)
    s_before = cap.strength
    blk.forward_read(h_cue, st, t_now=0.0, update_rehearsal=True)
    assert abs(cap.strength - s_before) < 1e-6
    assert cap.spaced_hits == 0

    # Spaced hit at t=2.0 should boost strength and reduce beta
    beta_before = cap.beta
    blk.forward_read(h_cue, st, t_now=2.0, update_rehearsal=True)
    assert cap.strength > s_before
    assert cap.beta < beta_before
    assert cap.spaced_hits == 1


def test_vividness_excludes_physiological_axes():
    cfg = _small_cfg()
    # 4 axes: [happy, frustration, lonely, sleepy_tone]
    axis_weights = torch.tensor([1.0, 1.0, 1.0, 0.0])
    alpha_ema = torch.zeros(4)

    # Pure sleepy_tone shift should stay low vividness
    alpha_sleepy = torch.tensor([0.0, 0.0, 0.0, 2.5])
    v_sleepy, a_sleepy, _ = compute_vividness(
        alpha_sleepy, alpha_ema, axis_weights=axis_weights, lm_surp=0.1, mem_surp=0.1, cfg=cfg
    )
    assert a_sleepy == 0.0
    assert v_sleepy < 0.35

    # Strong emotional shift + surprise should produce high vividness
    alpha_emo = torch.tensor([1.8, 0.0, 0.0, 0.0])
    v_emo, a_emo, u_emo = compute_vividness(
        alpha_emo, alpha_ema, axis_weights=axis_weights, lm_surp=1.5, mem_surp=1.5, cfg=cfg
    )
    assert a_emo > 0.8 and u_emo > 0.8
    assert v_emo >= 0.80


def test_z_normalized_gate_n_invariance():
    torch.manual_seed(44)
    cfg = _small_cfg(use_capsules=False)
    blk = MCTitansYAADBlock(cfg)
    st = blk.init_state()

    # Unrelated probe query
    h_unrel = torch.randn(1, 4, cfg.hidden_size)
    # Write N=1 episode
    blk.commit_episode(st, torch.randn(1, 4, cfg.hidden_size), torch.randn(1, 4, cfg.hidden_size), vividness=0.5, force_write=True)
    for _ in range(10):
        q_bg = blk.project_q(torch.randn(1, 4, cfg.hidden_size), st)
        blk.update_bg_stats(st, q_bg)
    _, info_n1 = blk.forward_read(h_unrel, st, update_rehearsal=False)

    # Write 39 more episodes (total N=40)
    for _ in range(39):
        blk.commit_episode(st, torch.randn(1, 4, cfg.hidden_size), torch.randn(1, 4, cfg.hidden_size), vividness=0.25, force_write=True)
    _, info_n40 = blk.forward_read(h_unrel, st, update_rehearsal=False)

    # Z-normalized gate for unrelated query should remain bounded and not blow up with N
    assert abs(float(info_n40["gate_max"]) - float(info_n1["gate_max"])) < 0.35


def test_kt_nuance_dataset_integrity():
    meta = build_meta_calibration_dataset(n_episodes=40)
    assert len(meta) == 40
    assert sum(1 for e in meta if e.is_hard_negative) == 20

    t1 = build_test1_paraphrase_episodes()
    assert len(t1) == 10
    for ep in t1:
        for kw in ep.forbidden_keywords:
            assert kw not in ep.query_text, f"Lexical overlap '{kw}' found in Test 1 query: {ep.query_text}"

    t2 = build_test2_afterglow_pairs()
    assert len(t2) == 12

    t3, unrel = build_test3_flood_stream()
    assert len(t3) == 40
    assert len(unrel) == 20
    assert sum(1 for e in t3 if e.kind == "vivid") == 4
    assert sum(1 for e in t3 if e.kind == "rehearsed") == 4
    assert sum(1 for e in t3 if e.kind == "mundane_early") == 8
    assert sum(1 for e in t3 if e.kind == "mundane_flood") == 24


def test_colab_kt_nuance_mock_e2e(tmp_path: Path):
    out_json = tmp_path / "kt_nuance_mock.json"
    repo_root = Path(__file__).resolve().parent
    cmd = [
        sys.executable,
        str(repo_root / "colab_kt_nuance_v1.py"),
        "--mock-backbone",
        "--calib-steps",
        "16",
        "--out-json",
        str(out_json),
    ]
    proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=True)
    assert "KT-Nuance-v1 Go / No-Go Summary" in proc.stdout
    assert out_json.exists()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "mock_backbone"
    levels = [lvl["level"] for lvl in data["levels"]]
    assert levels == [
        "B0: Base-NoMem",
        "B1: MemT-v2.3-RLS-MoH",
        "M1: Titans-YAAD-G8",
        "M2: MC-Titans-YAAD-G8",
    ]
    for lvl in data["levels"]:
        assert "verdict" in lvl
        assert set(lvl["verdict"].keys()) == {
            "axis1_anisotropy_paraphrase",
            "axis2_afterglow",
            "axis3_flood_retention",
            "axis4_n_invariant_gate",
        }
