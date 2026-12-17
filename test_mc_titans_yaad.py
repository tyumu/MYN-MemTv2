"""CPU unit & E2E verification tests for MC-Titans-YAAD-G8 and KT-Nuance-v1."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from colab_kt_nuance_v1 import run_gpu_pipeline
from kt_nuance_dataset import (
    build_meta_calibration_dataset,
    build_test1_paraphrase_episodes,
    build_test2_afterglow_pairs,
    build_test3_flood_stream,
)
from mc_titans_yaad_block import (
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

    # Even if w_out is trained (non-zero), weights == init_weights yields r_delta == 0 -> exact identity
    st_fresh = blk.init_state()
    with torch.no_grad():
        blk.w_out.weight.normal_(std=0.05)
    delta_trained_fresh, _ = blk.forward_read(h, st_fresh)
    assert torch.allclose(delta_trained_fresh, torch.zeros_like(h), atol=1e-7)


def test_commit_episode_single_write_convergence_and_nonzero_w1_w2_grad():
    torch.manual_seed(19)
    cfg = _small_cfg(use_capsules=True, max_capsules=12)
    blk = MCTitansYAADBlock(cfg)
    st = blk.init_state()

    h_cue = torch.randn(1, 4, cfg.hidden_size)
    h_exp = torch.randn(1, 4, cfg.hidden_size)
    k, v = blk.project_kv(h_cue.mean(dim=1), h_exp.mean(dim=1), st, update_ema=False)

    # Step 1 YAAD gradients on w1 and w2 must be strictly non-zero (no dead gradient from init_w3=0)
    grads, _, _ = blk._yaad_grads(st.weights, k, v, delta=cfg.delta_0, init_weights=st.init_weights)
    assert float(torch.linalg.vector_norm(grads.w1).item()) > 1e-4
    assert float(torch.linalg.vector_norm(grads.w2).item()) > 1e-4

    # Single commit_episode with inner_steps=5 should converge r_delta toward v
    blk.commit_episode(st, h_cue, h_exp, vividness=0.85, force_write=True)
    r_delta = fast_mlp_forward(k, st.weights, eps=cfg.eps) - fast_mlp_forward(k, st.init_weights, eps=cfg.eps)
    cos_live = float(F.cosine_similarity(r_delta, v, dim=-1).item())
    assert cos_live > 0.65, f"Expected single-write r_delta convergence to v, got cos={cos_live:.3f}"

    assert len(st.capsules) == 1
    cap = st.capsules[0]
    r_cap = fast_mlp_forward(k, cap.weights, eps=cfg.eps) - fast_mlp_forward(k, st.init_weights, eps=cfg.eps)
    cos_cap = float(F.cosine_similarity(r_cap, v, dim=-1).item())
    assert cos_cap > 0.65, f"Expected capsule r_delta convergence to v, got cos={cos_cap:.3f}"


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

    r_before = fast_mlp_forward(k_vivid, st.weights) - fast_mlp_forward(k_vivid, st.init_weights)
    cos_before = float(F.cosine_similarity(r_before, v_vivid, dim=-1).item())
    assert cos_before > 0.4, f"Expected strong vivid attractor before flood, got {cos_before:.3f}"

    # Flood with 20 low-vividness noisy writes
    for _ in range(20):
        noise_cue = torch.randn(1, 4, cfg.hidden_size)
        noise_exp = torch.randn(1, 4, cfg.hidden_size)
        blk.commit_episode(st, noise_cue, noise_exp, vividness=0.15, force_write=True)

    r_after = fast_mlp_forward(k_vivid, st.weights) - fast_mlp_forward(k_vivid, st.init_weights)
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
    meta = build_meta_calibration_dataset(n_episodes=200)
    assert len(meta) == 200
    unique_pos = {e.cue_text for e in meta if not e.is_hard_negative}
    unique_neg = {e.query_text for e in meta if e.is_hard_negative}
    assert len(unique_pos) >= 80, f"Expected >=80 unique positive meta episodes, got {len(unique_pos)}"
    assert len(unique_neg) >= 60, f"Expected >=60 unique hard negative meta episodes, got {len(unique_neg)}"

    t1 = build_test1_paraphrase_episodes()
    assert len(t1) == 10
    all_forbidden = {kw for ep in t1 for kw in ep.forbidden_keywords}
    for ep in t1:
        for kw in ep.forbidden_keywords:
            assert kw not in ep.query_text, f"Lexical overlap '{kw}' found in Test 1 query: {ep.query_text}"

    for m_ep in meta:
        for kw in all_forbidden:
            assert kw not in m_ep.cue_text, f"Test 1 keyword '{kw}' leaked into meta cue: {m_ep.cue_text}"
            assert kw not in m_ep.query_text, f"Test 1 keyword '{kw}' leaked into meta query: {m_ep.query_text}"

    t2 = build_test2_afterglow_pairs()
    assert len(t2) == 12

    t3, unrel = build_test3_flood_stream()
    assert len(t3) == 40
    assert len(unrel) == 20
    assert sum(1 for e in t3 if e.kind == "vivid") == 4
    assert sum(1 for e in t3 if e.kind == "rehearsed") == 4
    assert sum(1 for e in t3 if e.kind == "mundane_early") == 8
    assert sum(1 for e in t3 if e.kind == "mundane_flood") == 24
    # All 4 rehearsed episodes must appear before turn #11 so they receive first rehearsal prior to eviction
    assert all(e.index <= 11 for e in t3 if e.kind == "rehearsed")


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


def test_run_gpu_pipeline_cpu_dummy_e2e(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Pre-flight gate: run the actual run_gpu_pipeline() on CPU with a tiny 48-layer Gemma-4 dummy."""
    hidden_size = 64
    head_dim = 16
    num_q_heads = 4
    num_kv_heads = 1
    vocab_size = 128

    class _DummyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(hidden_size, num_q_heads * head_dim, bias=False)
            self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
            self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_size, bias=False)
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
            self.v_norm = nn.Identity()

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, _ = hidden_states.shape
            _ = self.q_proj(hidden_states)
            _ = self.k_proj(hidden_states)
            _ = self.v_proj(hidden_states)
            attn_pre_o = torch.zeros(bsz, seq_len, num_q_heads * head_dim, dtype=hidden_states.dtype)
            return self.o_proj(attn_pre_o)

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(hidden_size)
            self.self_attn = _DummyAttn()

        def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor]:
            h_norm = self.input_layernorm(hidden_states)
            attn_out = self.self_attn(hidden_states=h_norm)
            return (hidden_states + attn_out,)

    class _DummyGemma4Model(nn.Module):
        def __init__(self):
            super().__init__()
            per_layer = [
                types.SimpleNamespace(
                    num_attention_heads=num_q_heads,
                    num_key_value_heads=num_kv_heads,
                    head_dim=head_dim,
                    global_head_dim=head_dim,
                )
                for _ in range(48)
            ]
            text_cfg = types.SimpleNamespace(
                hidden_size=hidden_size,
                per_layer_config=per_layer,
            )
            self.config = types.SimpleNamespace(text_config=text_cfg, use_cache=False)
            self.embed = nn.Embedding(vocab_size, hidden_size)
            layers = nn.ModuleList([_DummyLayer() for _ in range(48)])
            self.model = types.SimpleNamespace(language_model=types.SimpleNamespace(layers=layers))
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=True)
            with torch.no_grad():
                self.lm_head.bias.zero_()
                self.lm_head.bias[5] = 4.0  # Emit 1 content token, then rep_penalty (4.0/1.08=3.70) triggers EOS=1 (3.85)
                self.lm_head.bias[1] = 3.85

        def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, use_cache: bool = False):
            h = self.embed(input_ids)
            for layer in self.model.language_model.layers:
                h = layer(h)[0]
            logits = self.lm_head(h)
            loss = None
            if labels is not None:
                shift_logits = logits[:, :-1, :].contiguous().view(-1, vocab_size)
                shift_labels = labels[:, 1:].contiguous().view(-1)
                loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
            return types.SimpleNamespace(logits=logits, loss=loss)

    class _DummyTokenizer:
        eos_token_id = 1

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 2 if tok == "<turn|>" else -1

        def apply_chat_template(
            self, msgs: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False, **kwargs
        ) -> str:
            parts = [f"{m['role']}: {m['content']}" for m in msgs]
            if add_generation_prompt:
                parts.append("assistant:")
            return "\n".join(parts)

        def __call__(
            self,
            text: str,
            add_special_tokens: bool = False,
            return_offsets_mapping: bool = False,
            return_tensors: str | None = None,
        ):
            s = text if text else " "
            # Character-level tokens capped to <= 24 for fast CPU E2E
            step = max(1, len(s) // 16)
            ids = [((ord(s[i]) % (vocab_size - 4)) + 4) for i in range(0, len(s), step)]
            offsets = [(i, min(len(s), i + step)) for i in range(0, len(s), step)]
            if return_tensors == "pt":
                return {"input_ids": torch.tensor([ids], dtype=torch.long)}
            out: dict[str, object] = {"input_ids": ids}
            if return_offsets_mapping:
                out["offset_mapping"] = offsets
            return out

        def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(f"w{t}" for t in token_ids[:8])

    dummy_transformers = types.ModuleType("transformers")
    dummy_transformers.__version__ = "4.99.0-dummy"
    dummy_transformers.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=lambda *a, **kw: _DummyGemma4Model()
    )
    dummy_transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda *a, **kw: _DummyTokenizer()
    )
    dummy_transformers.BitsAndBytesConfig = lambda *a, **kw: types.SimpleNamespace(**kw)
    monkeypatch.setitem(sys.modules, "transformers", dummy_transformers)

    args = argparse.Namespace(
        mock_backbone=False,
        model_id="dummy/gemma-4-12B-it",
        calib_steps=4,
        seed=20261216,
        out_json=str(tmp_path / "cpu_gpu_pipeline.json"),
        steering_npz="",
    )
    payload = run_gpu_pipeline(args)
    assert payload["mode"] == "gpu"
    assert len(payload["levels"]) == 4
    for lvl in payload["levels"]:
        assert "both_axes_strict_pct" in lvl["test2"]
        assert "verdict" in lvl


def test_test3_rehearsal_survival_over_mundane():
    torch.manual_seed(55)
    cfg = MCTitansConfig(
        hidden_size=64,
        d_mem=32,
        mlp_hidden=32,
        adapter_hidden=32,
        use_capsules=True,
        max_capsules=12,
        tau_cache=0.20,
        soup_sim_thr=0.95,
        target_layers=(5,),
    )
    blk = MCTitansYAADBlock(cfg)
    with torch.no_grad():
        blk.read_gate_mlp[-1].bias.fill_(2.0)
    st = blk.init_state()

    t3_eps, _ = build_test3_flood_stream()
    ep_vecs = {ep.episode_id: F.normalize(torch.randn(1, 4, cfg.hidden_size), p=2, dim=-1) for ep in t3_eps}

    for ep in t3_eps:
        blk.commit_episode(
            st,
            ep_vecs[ep.episode_id],
            ep_vecs[ep.episode_id],
            vividness=ep.vividness,
            t_now=ep.t_write,
            force_write=True,
        )
        if ep.index in (11, 26):
            t_reh = ep.t_write + 0.6
            for reh_ep in [e for e in t3_eps if e.kind == "rehearsed" and e.index <= ep.index]:
                blk.forward_read(ep_vecs[reh_ep.episode_id], st, t_now=t_reh, update_rehearsal=True)

    assert len(st.capsules) <= 12
    assert any(c.spaced_hits >= 1 for c in st.capsules), "Expected rehearsed capsules to gain spaced_hits"
    assert sum(1 for c in st.capsules if c.vividness >= 0.80) == 4, "Expected all 4 vivid capsules to survive"


def test_v1_1_calibrated_priors_norm_cap_and_split_affective_subspace():
    torch.manual_seed(77)
    cfg = _small_cfg(use_capsules=True, max_capsules=8)
    blk = MCTitansYAADBlock(cfg)
    with torch.no_grad():
        blk.w_out.weight.copy_(torch.eye(cfg.d_mem) * 20.0)

    # 1. Construct orthonormal basis_v with first 4 rows spanning known affective directions
    raw_basis = torch.randn(cfg.hidden_size, cfg.d_mem)
    q_ortho, _ = torch.linalg.qr(raw_basis, mode="reduced")
    basis_v = q_ortho.t().contiguous()  # [d_mem, hidden_size]
    happy_vec = basis_v[0]  # unit norm in hidden_size
    frust_vec = basis_v[1]  # orthogonal unit norm in hidden_size

    mu_k = torch.randn(cfg.d_mem) * 0.2
    mu_q = torch.randn(cfg.d_mem) * 0.2
    z_scale = torch.ones(cfg.d_mem) * 1.5
    blk.set_calibrated_priors(
        mu_k=mu_k,
        mu_q=mu_q,
        mu_bg=0.05,
        sigma_bg=0.14,
        basis_v=basis_v,
        max_res_norm=5.5,
        aff_dim=4,
        z_aff_mean=torch.zeros(cfg.d_mem),
        z_aff_scale=z_scale,
    )

    # 2. decode_to_residual must strictly enforce ||delta_h||_2 <= max_res_norm even for large inputs
    huge_r = torch.randn(3, 5, cfg.d_mem) * 50.0
    dec_h = blk.decode_to_residual(huge_r)
    max_obs_norm = float(torch.linalg.vector_norm(dec_h, dim=-1).max().item())
    assert max_obs_norm <= 5.5 + 1e-4, f"Expected norm <= 5.5, got {max_obs_norm}"

    # 3. Split-band encode_v must preserve small affective shift (+2.0) even atop huge (+200.0) neutral text vector
    huge_neutral_text = basis_v[10] * 200.0
    v_plus = blk.encode_v((huge_neutral_text + 2.0 * happy_vec).unsqueeze(0))
    v_minus = blk.encode_v((huge_neutral_text + 2.0 * frust_vec).unsqueeze(0))
    aff_diff = float(torch.linalg.vector_norm(v_plus[:, :4] - v_minus[:, :4]).item())
    assert aff_diff > 0.35, f"Expected strong affective separation despite 200-norm text, got {aff_diff:.4f}"

    # 4. N=1 cold-start with calibrated priors must keep unrelated query gate closed (< 0.20)
    st = blk.init_state()
    assert st.mu_k_initialized is True
    assert st.bg_count == 1
    blk.commit_episode(
        st,
        torch.randn(1, 4, cfg.hidden_size),
        torch.randn(1, 4, cfg.hidden_size),
        vividness=0.75,
        force_write=True,
    )
    _, info_unrel = blk.forward_read(torch.randn(1, 4, cfg.hidden_size), st, update_rehearsal=False)
    assert float(info_unrel["gate_max"]) < 0.20, f"Expected N=1 cold-start gate < 0.20, got {info_unrel['gate_max']}"


def test_v1_2_hybrid_svd_whitening_cone_removal_and_spaced_rehearsal_gain():
    torch.manual_seed(99)
    cfg = _small_cfg(use_capsules=True, max_capsules=8)
    blk = MCTitansYAADBlock(cfg)
    blk.eval()

    # 1. Simulate a 50x anisotropic syntax cone + affective axis that must be stripped from Q/K
    syntax_cone = F.normalize(torch.randn(1, cfg.hidden_size), p=2, dim=-1) * 50.0
    steer_axis = F.normalize(torch.randn(1, cfg.hidden_size), p=2, dim=-1)
    true_topics = F.normalize(torch.randn(10, cfg.hidden_size), p=2, dim=-1) * 1.2

    h_cues = syntax_cone + true_topics + 0.10 * torch.randn(10, cfg.hidden_size)
    h_queries = syntax_cone + true_topics + 0.10 * torch.randn(10, cfg.hidden_size)
    qb = F.normalize(torch.randn(10, cfg.d_mem), p=2, dim=-1)

    # Fit SVD whitening orthogonal to steer_axis
    all_h = torch.cat([h_cues, h_queries], dim=0)
    h_mean = all_h.mean(dim=0)
    h_cent = all_h - h_mean
    h_cent = h_cent - (h_cent @ steer_axis.T) @ steer_axis
    _, s_h, vh_h = torch.linalg.svd(h_cent, full_matrices=False)
    w_h = vh_h[: blk.d_half, :] * ((s_h[: blk.d_half] + 0.1) ** (-0.65)).unsqueeze(1)
    blk.set_hybrid_qk_whitening(
        h_mean=h_mean,
        h_basis=w_h,
        mqa_q_mean=qb.mean(dim=0),
        mqa_k_mean=qb.mean(dim=0),
        mqa_proj=torch.eye(cfg.d_mem)[: blk.d_rem, :],
    )

    st = blk.init_state()
    k_steered, _ = blk.project_kv(h_cues + 8.0 * steer_axis, h_cues, st, update_ema=True, k_base_cue=qb)
    k_clean, _ = blk.project_kv(h_cues, h_cues, st, update_ema=False, k_base_cue=qb)
    # Emotional steering on h_cue must not perturb K
    assert torch.allclose(k_steered, k_clean, atol=1e-4)

    q_vecs = blk.project_q(h_queries, st, q_base=qb)
    sim = q_vecs @ k_clean.T
    top1 = sum(1 for i in range(10) if int(torch.argmax(sim[i]).item()) == i)
    assert top1 == 10, f"Expected 10/10 whitened Top-1 match despite 50x cone, got {top1}/10"

    # 2. Verify two Test-3-scale spaced rehearsals (dt=0.7 and dt=1.5) boost vividness=0.30 capsule above 0.60
    with torch.no_grad():
        blk.read_gate_mlp[-1].bias.fill_(3.0)
    st_reh = blk.init_state()
    blk.commit_episode(st_reh, h_cues[:1], h_cues[:1], vividness=0.30, t_now=0.0, force_write=True, k_base_cue=qb[:1])
    blk.forward_read(h_queries[:1], st_reh, t_now=0.7, update_rehearsal=True, q_base=qb[:1])
    blk.forward_read(h_queries[:1], st_reh, t_now=2.2, update_rehearsal=True, q_base=qb[:1])
    assert st_reh.capsules[0].strength > 0.60, f"Expected strong spaced boost >0.60, got {st_reh.capsules[0].strength}"


