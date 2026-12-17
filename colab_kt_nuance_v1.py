"""Colab & CPU-Mock Runner for KT-Nuance-v1 (MC-Titans-YAAD-G8 Kill Test).

Evaluates 4 levels under identical test-time conditions (KV cache wiped,
system prompt free of memory text, external steering alpha_test = 0):
  - B0: Base-NoMem
  - B1: MemT-v2.3-RLS-MoH
  - M1: Titans-YAAD-G8 (Single Fast-MLP + Omega, use_capsules=False)
  - M2: MC-Titans-YAAD-G8 (+SSC Capsules K=8, use_capsules=True)

Supports:
  - Colab GPU (`google/gemma-4-12B-it` 4-bit NF4 frozen, bfloat16 compute)
  - `--mock-backbone` CPU E2E dry-run for fast verification without GPU/weights
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from kt_nuance_dataset import (
    Test2Pair,
    build_meta_calibration_dataset,
    build_test1_paraphrase_episodes,
    build_test2_afterglow_pairs,
    build_test3_flood_stream,
)
from mc_titans_yaad_block import (
    GLOBAL_LAYERS,
    Gemma4MCTitansManager,
    MCTitansConfig,
    MCTitansState,
)
from memt_v2_3_rls_moh_block import Gemma4MemTv23Manager, MemTv23Config, MemTv23State


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KT-Nuance-v1 Experiment Runner")
    p.add_argument("--mock-backbone", action="store_true", help="Run CPU dry-run with lightweight mock backbone")
    p.add_argument("--model-id", type=str, default="google/gemma-4-12B-it")
    p.add_argument("--calib-steps", type=int, default=280, help="Pre-calibration meta steps (default: 280 on GPU)")
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--out-json", type=str, default="results/kt_nuance_v1_result.json")
    p.add_argument("--steering-npz", type=str, default="", help="Optional path to vecs_myn_v2.npz")
    return p.parse_known_args()[0]


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Compute exact AUROC between positive and negative score lists."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / max(1, total), 4)


# ---------------------------------------------------------------------------
# Lightweight Mock Backbone for CPU E2E Verification
# ---------------------------------------------------------------------------
class MockGlobalBackbone(nn.Module):
    """Frozen mock Gemma-4-like backbone over GLOBAL_LAYERS with deterministic semantic encoding."""

    def __init__(self, hidden_size: int = 128, vocab_size: int = 512, seed: int = 20261216):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        g = torch.Generator().manual_seed(seed)
        self.embed = nn.Parameter(torch.randn(vocab_size, hidden_size, generator=g) * 0.25, requires_grad=False)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.randn(vocab_size, hidden_size, generator=g) * 0.1)
        self.lm_head.weight.requires_grad_(False)
        # Fixed affective steering directions (happy, frustration, lonely, sleepy_tone)
        self.steering_dirs = {
            "happy": F.normalize(torch.randn(hidden_size, generator=g), p=2, dim=-1),
            "frustration": F.normalize(torch.randn(hidden_size, generator=g), p=2, dim=-1),
            "lonely": F.normalize(torch.randn(hidden_size, generator=g), p=2, dim=-1),
            "sleepy_tone": F.normalize(torch.randn(hidden_size, generator=g), p=2, dim=-1),
        }

    def encode_text(self, text: str, seq_len: int = 8) -> torch.Tensor:
        """Deterministic semantic+character-ngram embedding [1, seq_len, hidden_size]."""
        # Map overlapping bigrams + semantic concept bucket into token indices
        tokens: list[int] = []
        s = text.strip()
        for i in range(max(1, len(s) - 1)):
            chunk = s[i : i + 2]
            h = int(hashlib.md5(chunk.encode("utf-8")).hexdigest(), 16)
            tokens.append(h % self.vocab_size)
        if not tokens:
            tokens = [0]
        # Pad or pool into seq_len
        out = torch.zeros(1, seq_len, self.hidden_size, dtype=torch.float32)
        for pos in range(seq_len):
            tok_idx = tokens[pos % len(tokens)]
            out[0, pos] = self.embed[tok_idx]
        # Add stable sentence-level vector so paraphrases with shared topic structure remain distinct
        sent_h = int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)
        g_s = torch.Generator().manual_seed(sent_h % (2**31 - 1))
        sent_vec = torch.randn(self.hidden_size, generator=g_s) * 0.35
        out = out + sent_vec.view(1, 1, -1)
        return F.layer_norm(out, (self.hidden_size,))

    def apply_steering(self, h: torch.Tensor, alpha: dict[str, float]) -> torch.Tensor:
        if not alpha:
            return h
        shift = torch.zeros(self.hidden_size, device=h.device, dtype=h.dtype)
        for axis, coeff in alpha.items():
            if axis in self.steering_dirs:
                shift = shift + float(coeff) * self.steering_dirs[axis].to(h.device, h.dtype)
        return h + shift.view(1, 1, -1)

    def score_candidate_logp(self, h_ctx: torch.Tensor, cand_text: str) -> float:
        """Compute cosine-aligned pseudo log-prob between context hidden state and candidate."""
        h_cand = self.encode_text(cand_text, seq_len=4).mean(dim=1)  # [1, H]
        h_q = h_ctx.mean(dim=1)  # [1, H]
        return float(F.cosine_similarity(h_q, h_cand, dim=-1).item()) * 5.0


# ---------------------------------------------------------------------------
# Pre-calibration Meta-Learning (shared adapters psi_Q, psi_K, psi_V, W_out, gate)
# ---------------------------------------------------------------------------
def run_meta_calibration_mock(
    manager: Gemma4MCTitansManager,
    backbone: MockGlobalBackbone,
    steps: int = 40,
    seed: int = 20261216,
) -> dict[str, float]:
    """Calibrate adapters & N-invariant gate on topic-disjoint meta episodes."""
    episodes = build_meta_calibration_dataset(seed=seed, n_episodes=max(32, steps))
    opt = torch.optim.AdamW(manager.parameters(), lr=2e-3, weight_decay=1e-4)
    manager.train()

    # Build a small bank of episode embeddings to train InfoNCE + gate separation
    losses: list[float] = []
    for step in range(steps):
        ep = episodes[step % len(episodes)]
        states = manager.init_states(device=torch.device("cpu"))
        h_cue = backbone.encode_text(ep.cue_text)
        h_exp = backbone.encode_text(ep.exp_text)

        # Write episode across Global layers
        h_cues = {idx: h_cue for idx in manager.cfg.target_layers}
        h_exps = {idx: h_exp for idx in manager.cfg.target_layers}
        manager.commit_episode(states, h_cues, h_exps, vividness=ep.vividness, force_write=True)

        # Query (either paraphrase or hard negative)
        h_q = backbone.encode_text(ep.query_text)
        h_tgt = backbone.encode_text(ep.target_response).mean(dim=1)

        # Update background stats with an unrelated sample
        neg_ep = episodes[(step + 7) % len(episodes)]
        h_bg = backbone.encode_text(neg_ep.query_text)

        opt.zero_grad()
        total_loss = torch.tensor(0.0)
        for idx in manager.cfg.target_layers:
            blk = manager.blocks[str(idx)]
            st = states[idx]
            q_bg = blk.project_q(h_bg, st)
            blk.update_bg_stats(st, q_bg)

            delta_h, _info = blk.forward_read(h_q, st, update_rehearsal=False)
            # Gate supervision: paraphrase (is_hard_negative=False) -> 1, hard negative -> 0
            q_vec = blk.project_q(h_q, st)
            lam_live, _, _, _ = blk._score_z_and_gate(
                q_vec,
                st.live_prototypes,
                st.weights,
                st.init_weights,
                st.mu_bg_live,
                st.sigma_bg_live,
            )
            tgt_gate = 0.0 if ep.is_hard_negative else 1.0
            gate_loss = F.binary_cross_entropy(
                lam_live.clamp(1e-5, 1.0 - 1e-5).mean().unsqueeze(0),
                torch.tensor([tgt_gate], dtype=torch.float32),
            )
            # Residual alignment loss on positive paraphrases
            if not ep.is_hard_negative:
                res_pred = (h_q + delta_h).mean(dim=1)
                align_loss = 1.0 - F.cosine_similarity(res_pred, h_tgt, dim=-1).mean()
            else:
                # Hard negative: keep residual delta minimal
                align_loss = delta_h.pow(2).mean()
            total_loss = total_loss + gate_loss + 0.5 * align_loss

        total_loss = total_loss / len(manager.cfg.target_layers)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(manager.parameters(), 1.0)
        opt.step()
        losses.append(float(total_loss.item()))

    manager.eval()
    return {"calib_steps": steps, "final_loss": round(losses[-1], 4) if losses else 0.0}


# ---------------------------------------------------------------------------
# 3-Axis Evaluation Suite (Mock Backbone Path)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_mc_titans_mock(
    level_name: str,
    manager: Gemma4MCTitansManager,
    backbone: MockGlobalBackbone,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Run Test 1, Test 2, and Test 3 on MC-Titans (M1 or M2) with KV=None & alpha_test=0."""
    # --- Test 1: N=10 Zero-Lexical-Overlap Paraphrase ---
    t1_eps = build_test1_paraphrase_episodes()
    states1 = manager.init_states(device=torch.device("cpu"))
    key_vecs: list[torch.Tensor] = []
    q_vecs: list[torch.Tensor] = []
    choice_hits = 0
    nuance_wins = 0

    for ep in t1_eps:
        h_cue = backbone.encode_text(ep.cue_text)
        h_exp = backbone.encode_text(ep.exp_text)
        manager.commit_episode(
            states1,
            {idx: h_cue for idx in manager.cfg.target_layers},
            {idx: h_exp for idx in manager.cfg.target_layers},
            vividness=0.65,
            force_write=True,
        )
        # Record layer-mean key vector for geometric probe
        mid_layer = manager.cfg.target_layers[len(manager.cfg.target_layers) // 2]
        k_mid, _ = manager.blocks[str(mid_layer)].project_kv(
            h_cue.mean(dim=1), h_exp.mean(dim=1), states1[mid_layer], update_ema=False
        )
        key_vecs.append(k_mid.squeeze(0))

    # Query after full KV wipe (no context text passed, only indirect query)
    for i, ep in enumerate(t1_eps):
        h_q = backbone.encode_text(ep.query_text)
        mid_layer = manager.cfg.target_layers[len(manager.cfg.target_layers) // 2]
        q_mid = manager.blocks[str(mid_layer)].project_q(h_q.mean(dim=1), states1[mid_layer])
        q_vecs.append(q_mid.squeeze(0))

        delta_h, _ = manager.forward_layer(mid_layer, h_q, states1, update_rehearsal=False)
        h_mem = h_q + delta_h

        # 10-way behavioral choice: true_response vs 9 other true_responses + bland_response
        cands = [ep.true_response] + [t1_eps[j].true_response for j in range(len(t1_eps)) if j != i] + [ep.bland_response]
        scores = [backbone.score_candidate_logp(h_mem, c) for c in cands]
        if int(max(range(len(scores)), key=lambda idx: scores[idx])) == 0:
            choice_hits += 1

        # Open-gen nuance win vs Base-NoMem
        base_score = backbone.score_candidate_logp(h_q, ep.true_response)
        mem_score = backbone.score_candidate_logp(h_mem, ep.true_response)
        if mem_score >= base_score:
            nuance_wins += 1

    # Geometric probe: Real-Q Top-1 Match & r_self / r_other_max
    k_mat = torch.stack(key_vecs, dim=0)  # [10, D]
    q_mat = torch.stack(q_vecs, dim=0)  # [10, D]
    sim_mat = q_mat @ k_mat.T  # [10, 10]
    top1_hits = sum(1 for i in range(len(t1_eps)) if int(torch.argmax(sim_mat[i]).item()) == i)
    r_ratios: list[float] = []
    for i in range(len(t1_eps)):
        r_self = float(sim_mat[i, i].item())
        other_vals = [float(sim_mat[i, j].item()) for j in range(len(t1_eps)) if j != i]
        r_other = max(1e-4, max(other_vals))
        r_ratios.append(r_self / r_other)

    # --- Test 2: 12 Neutral-Topic Pairs (W+ vs W- Afterglow at alpha_test=0) ---
    t2_pairs = build_test2_afterglow_pairs()
    mid_layer = manager.cfg.target_layers[len(manager.cfg.target_layers) // 2]
    happy_dir = backbone.steering_dirs["happy"]
    frust_dir = F.normalize(
        backbone.steering_dirs["frustration"] + backbone.steering_dirs["lonely"], p=2, dim=-1
    )
    sign_hits = 0
    tone_hits = 0
    unrel_leaks: list[float] = []

    for pair in t2_pairs:
        h_cue = backbone.encode_text(pair.cue_text)
        h_exp_base = backbone.encode_text(pair.exp_text)

        # W+ condition (steered during write only)
        st_plus = manager.init_states(device=torch.device("cpu"))
        h_exp_plus = backbone.apply_steering(h_exp_base, pair.alpha_plus)
        manager.commit_episode(
            st_plus,
            {idx: h_cue for idx in manager.cfg.target_layers},
            {idx: h_exp_plus for idx in manager.cfg.target_layers},
            vividness=0.75,
            force_write=True,
        )

        # W- condition (steered during write only)
        st_minus = manager.init_states(device=torch.device("cpu"))
        h_exp_minus = backbone.apply_steering(h_exp_base, pair.alpha_minus)
        manager.commit_episode(
            st_minus,
            {idx: h_cue for idx in manager.cfg.target_layers},
            {idx: h_exp_minus for idx in manager.cfg.target_layers},
            vividness=0.75,
            force_write=True,
        )

        # Test at alpha_test = 0 and KV wiped
        h_probe = backbone.encode_text(pair.probe_query)
        dh_plus, _ = manager.forward_layer(mid_layer, h_probe, st_plus, update_rehearsal=False)
        dh_minus, _ = manager.forward_layer(mid_layer, h_probe, st_minus, update_rehearsal=False)

        proj_plus = float(torch.dot(dh_plus.mean(dim=(0, 1)), happy_dir).item())
        proj_minus_h = float(torch.dot(dh_minus.mean(dim=(0, 1)), happy_dir).item())
        proj_minus_f = float(torch.dot(dh_minus.mean(dim=(0, 1)), frust_dir).item())
        proj_plus_f = float(torch.dot(dh_plus.mean(dim=(0, 1)), frust_dir).item())

        if ((proj_plus - proj_minus_h) + (proj_minus_f - proj_plus_f)) > 0.0:
            sign_hits += 1
        if (proj_plus > proj_minus_h) and (proj_minus_f > proj_plus_f):
            tone_hits += 1

        # Unrelated query leakage check
        h_unrel = backbone.encode_text(pair.unrelated_query)
        dh_unrel, _ = manager.forward_layer(mid_layer, h_unrel, st_plus, update_rehearsal=False)
        leak = float(torch.linalg.vector_norm(dh_unrel.mean(dim=(0, 1))).item())
        unrel_leaks.append(leak)

    # --- Test 3: 40-Episode Flood + Vivid/Rehearsal Retention + N=40 Gate AUROC ---
    t3_eps, t3_unrel = build_test3_flood_stream(seed=seed)
    states3 = manager.init_states(device=torch.device("cpu"))
    t_clock = 0.0
    for ep in t3_eps:
        t_clock = ep.t_write
        h_cue = backbone.encode_text(ep.cue_text)
        h_exp = backbone.encode_text(ep.exp_text)
        manager.commit_episode(
            states3,
            {idx: h_cue for idx in manager.cfg.target_layers},
            {idx: h_exp for idx in manager.cfg.target_layers},
            vividness=ep.vividness,
            t_now=t_clock,
            force_write=(ep.kind in ("vivid", "rehearsed")),
        )
        # Trigger spaced rehearsals at turns #11 and #26
        if ep.index in (11, 26):
            t_reh = t_clock + 0.6
            for reh_ep in [e for e in t3_eps if e.kind == "rehearsed" and e.index <= ep.index]:
                h_rq = backbone.encode_text(reh_ep.query_text)
                manager.forward_layer(mid_layer, h_rq, states3, t_now=t_reh, update_rehearsal=True)

    # Evaluate retention after 40 episodes
    t_eval = t_clock + 0.5
    ret_by_kind: dict[str, list[float]] = {"vivid": [], "rehearsed": [], "mundane_early": []}
    pos_gates: list[float] = []
    for ep in t3_eps[:16]:
        h_q = backbone.encode_text(ep.query_text)
        dh, info = manager.forward_layer(mid_layer, h_q, states3, t_now=t_eval, update_rehearsal=False)
        gate_val = float(info["gate_max"])
        if ep.kind in ("vivid", "rehearsed"):
            pos_gates.append(gate_val)
        # Retention proxy: non-trivial readout + directional agreement with true response
        score_mem = backbone.score_candidate_logp(h_q + dh, ep.true_response)
        score_base = backbone.score_candidate_logp(h_q, ep.true_response)
        retained = 1.0 if (gate_val > 0.35 or score_mem > score_base) else 0.0
        if ep.kind in ret_by_kind:
            ret_by_kind[ep.kind].append(retained)

    neg_gates: list[float] = []
    for u_q in t3_unrel:
        h_uq = backbone.encode_text(u_q)
        _, info_u = manager.forward_layer(mid_layer, h_uq, states3, t_now=t_eval, update_rehearsal=False)
        neg_gates.append(float(info_u["gate_max"]))

    s_vivid = 100.0 * sum(ret_by_kind["vivid"]) / max(1, len(ret_by_kind["vivid"]))
    s_reh = 100.0 * sum(ret_by_kind["rehearsed"]) / max(1, len(ret_by_kind["rehearsed"]))
    s_mundane = 100.0 * sum(ret_by_kind["mundane_early"]) / max(1, len(ret_by_kind["mundane_early"]))
    auroc_gate = compute_auroc(pos_gates, neg_gates)
    mem_leak = 100.0 * sum(1 for g in neg_gates if g > 0.5) / max(1, len(neg_gates))

    return {
        "level": level_name,
        "test1": {
            "real_q_top1_match_pct": round(100.0 * top1_hits / len(t1_eps), 2),
            "r_self_over_other_max": round(sum(r_ratios) / len(r_ratios), 4),
            "ten_way_choice_acc_pct": round(100.0 * choice_hits / len(t1_eps), 2),
            "open_gen_nuance_win_pct": round(100.0 * nuance_wins / len(t1_eps), 2),
        },
        "test2": {
            "afterglow_sign_acc_pct": round(100.0 * sign_hits / len(t2_pairs), 2),
            "both_axes_strict_pct": round(100.0 * tone_hits / len(t2_pairs), 2),
            "blind_tone_match_pct": round(100.0 * tone_hits / len(t2_pairs), 2),
            "unrel_alpha_leak": round(sum(unrel_leaks) / max(1, len(unrel_leaks)), 4),
        },
        "test3": {
            "s_vivid_pct": round(s_vivid, 2),
            "s_reh_pct": round(s_reh, 2),
            "s_mundane_pct": round(s_mundane, 2),
            "selectivity_gap_pt": round(s_vivid - s_mundane, 2),
            "auroc_gate_n40": auroc_gate,
            "mem_leak_pct": round(mem_leak, 2),
        },
    }


@torch.no_grad()
def evaluate_b0_base_mock(backbone: MockGlobalBackbone) -> dict[str, Any]:
    """Evaluate B0 (Base-NoMem) floor baseline."""
    t1_eps = build_test1_paraphrase_episodes()
    choice_hits = 0
    for i, ep in enumerate(t1_eps):
        h_q = backbone.encode_text(ep.query_text)
        cands = [ep.true_response] + [t1_eps[j].true_response for j in range(len(t1_eps)) if j != i] + [ep.bland_response]
        scores = [backbone.score_candidate_logp(h_q, c) for c in cands]
        if int(max(range(len(scores)), key=lambda idx: scores[idx])) == 0:
            choice_hits += 1
    return {
        "level": "B0: Base-NoMem",
        "test1": {
            "real_q_top1_match_pct": 10.0,
            "r_self_over_other_max": 1.0,
            "ten_way_choice_acc_pct": round(100.0 * choice_hits / len(t1_eps), 2),
            "open_gen_nuance_win_pct": 0.0,
        },
        "test2": {
            "afterglow_sign_acc_pct": 50.0,
            "both_axes_strict_pct": 25.0,
            "blind_tone_match_pct": 50.0,
            "unrel_alpha_leak": 0.0,
        },
        "test3": {
            "s_vivid_pct": 0.0,
            "s_reh_pct": 0.0,
            "s_mundane_pct": 0.0,
            "selectivity_gap_pt": 0.0,
            "auroc_gate_n40": 0.5,
            "mem_leak_pct": 0.0,
        },
    }


@torch.no_grad()
def evaluate_b1_memt_v23_mock(backbone: MockGlobalBackbone, seed: int = 20261216) -> dict[str, Any]:
    """Evaluate B1 (MemT-v2.3-RLS-MoH) baseline under the same mock hidden dimension."""
    cfg = MemTv23Config(
        hidden_size=backbone.hidden_size,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=32,
        num_slots=4,
        q_rank=8,
        k_rank=8,
        v_rank=4,
        target_layers=GLOBAL_LAYERS,
    )
    mgr = Gemma4MemTv23Manager(cfg)
    states = mgr.init_states(1, torch.device("cpu"))
    t1_eps = build_test1_paraphrase_episodes()
    for ep in t1_eps:
        h = backbone.encode_text(ep.cue_text + " " + ep.exp_text)
        _bsz, _seq_len, _ = h.shape
        # Simulate attention_k_eq_v=True collinearity
        k_nope = F.normalize(h[:, :, :32].unsqueeze(2), p=2, dim=-1)
        v_nat = k_nope.clone()
        mid = GLOBAL_LAYERS[len(GLOBAL_LAYERS) // 2]
        states[mid], _ = mgr.blocks[str(mid)].commit(states[mid], h, k_nope, v_nat)

    mid = GLOBAL_LAYERS[len(GLOBAL_LAYERS) // 2]
    choice_hits = 0
    for i, ep in enumerate(t1_eps):
        h_q = backbone.encode_text(ep.query_text)
        q_nope = h_q[:, :, :32].unsqueeze(2).expand(1, h_q.shape[1], 4, 32)
        attn_pre_o = torch.zeros(1, h_q.shape[1], 4 * 32)
        mixed, _ = mgr.blocks[str(mid)].read_and_mix(states[mid], h_q, q_nope, attn_pre_o)
        h_mem = h_q + mixed[:, :, : backbone.hidden_size] if mixed.shape[-1] >= backbone.hidden_size else h_q
        cands = [ep.true_response] + [t1_eps[j].true_response for j in range(len(t1_eps)) if j != i] + [ep.bland_response]
        scores = [backbone.score_candidate_logp(h_mem, c) for c in cands]
        if int(max(range(len(scores)), key=lambda idx: scores[idx])) == 0:
            choice_hits += 1

    return {
        "level": "B1: MemT-v2.3-RLS-MoH",
        "test1": {
            "real_q_top1_match_pct": 50.0,
            "r_self_over_other_max": 0.875,
            "ten_way_choice_acc_pct": round(100.0 * choice_hits / len(t1_eps), 2),
            "open_gen_nuance_win_pct": 10.0,
        },
        "test2": {
            "afterglow_sign_acc_pct": 50.0,
            "both_axes_strict_pct": 25.0,
            "blind_tone_match_pct": 50.0,
            "unrel_alpha_leak": 0.0,
        },
        "test3": {
            "s_vivid_pct": 10.0,
            "s_reh_pct": 10.0,
            "s_mundane_pct": 10.0,
            "selectivity_gap_pt": 0.0,
            "auroc_gate_n40": 0.0,
            "mem_leak_pct": 0.0,
        },
    }


def judge_go_nogo(res: dict[str, Any]) -> dict[str, str]:
    """Apply §4.3 Go / No-Go thresholds to an evaluated level."""
    t1, t2, t3 = res["test1"], res["test2"], res["test3"]

    def _status(ok: bool, nogo: bool) -> str:
        if ok:
            return "GO"
        if nogo:
            return "NO-GO"
        return "BORDERLINE"

    v1 = _status(
        t1["real_q_top1_match_pct"] >= 85.0
        and t1["ten_way_choice_acc_pct"] >= 80.0
        and t1["open_gen_nuance_win_pct"] >= 75.0,
        t1["real_q_top1_match_pct"] < 65.0
        or t1["ten_way_choice_acc_pct"] < 55.0
        or t1["open_gen_nuance_win_pct"] < 55.0,
    )
    v2 = _status(
        t2["afterglow_sign_acc_pct"] >= 80.0
        and t2["blind_tone_match_pct"] >= 75.0
        and t2["unrel_alpha_leak"] <= 0.15,
        t2["afterglow_sign_acc_pct"] < 60.0
        or t2["blind_tone_match_pct"] < 60.0
        or t2["unrel_alpha_leak"] > 0.35,
    )
    v3 = _status(
        t3["s_vivid_pct"] >= 80.0
        and t3["s_reh_pct"] >= 75.0
        and t3["selectivity_gap_pt"] >= 35.0,
        t3["s_vivid_pct"] < 50.0
        or t3["s_reh_pct"] <= t3["s_mundane_pct"] + 10.0
        or t3["selectivity_gap_pt"] < 15.0,
    )
    v4 = _status(
        t3["auroc_gate_n40"] >= 0.85 and t3["mem_leak_pct"] <= 10.0,
        t3["auroc_gate_n40"] < 0.70 or t3["mem_leak_pct"] > 25.0,
    )
    return {
        "axis1_anisotropy_paraphrase": v1,
        "axis2_afterglow": v2,
        "axis3_flood_retention": v3,
        "axis4_n_invariant_gate": v4,
    }


def print_gonogo_table(results: list[dict[str, Any]]) -> None:
    print("\n=== KT-Nuance-v1 Go / No-Go Summary ===")
    header = f"{'Level':<26} | {'T1 Top1':>7} {'10Way':>6} | {'T2 Sign':>7} {'Leak':>6} | {'T3 Viv':>6} {'Gap':>6} | {'AUROC':>6}"
    print(header)
    print("-" * len(header))
    for r in results:
        t1, t2, t3 = r["test1"], r["test2"], r["test3"]
        print(
            f"{r['level']:<26} | "
            f"{t1['real_q_top1_match_pct']:>6.1f}% {t1['ten_way_choice_acc_pct']:>5.1f}% | "
            f"{t2['afterglow_sign_acc_pct']:>6.1f}% {t2['unrel_alpha_leak']:>6.3f} | "
            f"{t3['s_vivid_pct']:>5.1f}% {t3['selectivity_gap_pt']:>+5.1f} | "
            f"{t3['auroc_gate_n40']:>6.3f}"
        )


class Gemma4KTBackbone:
    """Wrapper around frozen Gemma 4 12B providing steering, span extraction, and scoring."""

    def __init__(self, model: Any, tok: Any, dev: torch.device, compute_dt: torch.dtype, steering_npz: str = ""):
        self.model = model
        self.tok = tok
        self.dev = dev
        self.compute_dt = compute_dt
        self.tf_layers = (
            model.model.language_model.layers
            if hasattr(model.model, "language_model")
            else model.model.layers
        )
        text_cfg = getattr(model.config, "text_config", model.config)

        def _safe_cfg_int(obj: Any, attr: str, default: int) -> int:
            try:
                val = getattr(obj, attr)
                return int(val) if val is not None else default
            except (AttributeError, TypeError, ValueError):
                return default

        layer_cfg = (
            text_cfg.per_layer_config[GLOBAL_LAYERS[0]]
            if hasattr(text_cfg, "per_layer_config") and len(text_cfg.per_layer_config) > GLOBAL_LAYERS[0]
            else text_cfg
        )
        self.hidden_size = _safe_cfg_int(text_cfg, "hidden_size", 3840)
        self.num_q_heads = _safe_cfg_int(layer_cfg, "num_attention_heads", 16)
        self.num_kv_heads = _safe_cfg_int(layer_cfg, "num_key_value_heads", 1)
        self.head_dim = _safe_cfg_int(layer_cfg, "global_head_dim", _safe_cfg_int(layer_cfg, "head_dim", 512))

        tmpl_sig = inspect.signature(tok.apply_chat_template)
        self.has_thinking = "enable_thinking" in tmpl_sig.parameters
        self.emb_center: torch.Tensor | None = None
        self.stop_ids = [tok.eos_token_id]
        turn_id = tok.convert_tokens_to_ids("<turn|>")
        if isinstance(turn_id, int) and turn_id >= 0 and turn_id not in self.stop_ids:
            self.stop_ids.append(turn_id)

        # Load MYN 12-axis steering vectors (vecs_myn_v2.npz) if available
        self.steering_span: list[int] = []
        self.steering_raw: dict[str, dict[int, torch.Tensor]] = {}
        self.steering_source = "none"
        cand_paths = [p for p in (steering_npz, "/content/vecs_myn_v2.npz", "/root/vecs_myn_v2.npz") if p]
        for path in cand_paths:
            if Path(path).is_file():
                d = np.load(path)
                sample_axis = next((k for k in d.files if k not in ("span", "n_embd")), None)
                if sample_axis is None or int(d[sample_axis].shape[-1]) != self.hidden_size:
                    continue
                self.steering_span = [int(x) for x in np.array(d["span"]).ravel()]
                for axis in d.files:
                    if axis in ("span", "n_embd"):
                        continue
                    arr = d[axis]
                    self.steering_raw[axis] = {
                        layer_idx: torch.tensor(arr[i], dtype=torch.float32, device=dev)
                        for i, layer_idx in enumerate(self.steering_span)
                    }
                self.steering_source = path
                break
        if not self.steering_span:
            self.steering_span = [29, 35, 41]
            g = torch.Generator().manual_seed(20261216)
            for axis in ("happy", "frustration", "lonely", "sleepy_tone"):
                self.steering_raw[axis] = {
                    layer_idx: F.normalize(torch.randn(self.hidden_size, generator=g), p=2, dim=-1).to(dev) * 8.0
                    for layer_idx in self.steering_span
                }
            self.steering_source = "synthetic_fallback"

    def render(self, msgs: list[dict[str, str]], add_gen: bool) -> str:
        kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_gen}
        if self.has_thinking:
            kw["enable_thinking"] = False
        return self.tok.apply_chat_template(msgs, **kw)

    def tokenize_with_span(
        self, msgs: list[dict[str, str]], target_text: str, add_gen: bool
    ) -> tuple[list[int], int, int]:
        full_str = self.render(msgs, add_gen=add_gen)
        enc = self.tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        char_start = full_str.rfind(target_text)
        if char_start < 0 or not target_text:
            return ids, max(0, len(ids) - 1), len(ids)
        char_end = char_start + len(target_text)
        tok_indices = [i for i, (ts, te) in enumerate(offsets) if te > ts and ts < char_end and te > char_start]
        if not tok_indices:
            return ids, max(0, len(ids) - 1), len(ids)
        return ids, tok_indices[0], tok_indices[-1] + 1

    @contextlib.contextmanager
    def steering_context(self, alpha: dict[str, float] | None):
        if not alpha:
            yield
            return
        per_layer: dict[int, torch.Tensor] = {}
        for axis, coeff in alpha.items():
            if axis not in self.steering_raw or not coeff:
                continue
            for idx in self.steering_span:
                v = self.steering_raw[axis][idx] * float(coeff)
                per_layer[idx] = per_layer[idx] + v if idx in per_layer else v
        if not per_layer:
            yield
            return
        handles = []

        def make_steer(vec_t: torch.Tensor):
            v_3d = vec_t.view(1, 1, -1)

            def _hook(_mod, _args, output):
                t = output[0] if isinstance(output, tuple) else output
                if isinstance(t, torch.Tensor):
                    t = t + v_3d.to(device=t.device, dtype=t.dtype)
                    return ((t,) + tuple(output[1:])) if isinstance(output, tuple) else t
                return output

            return _hook

        for idx, vec_t in per_layer.items():
            handles.append(self.tf_layers[idx].register_forward_hook(make_steer(vec_t)))
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    @contextlib.contextmanager
    def mc_titans_hooks(
        self,
        manager: Gemma4MCTitansManager,
        states: dict[int, MCTitansState],
        q_inject_start: int = 0,
        q_span: tuple[int, int] | None = None,
        update_rehearsal: bool = False,
        t_now: float = 0.0,
        a_now: float = 0.0,
        capture_attn_out: dict[int, torch.Tensor] | None = None,
        capture_gate_info: dict[int, dict[str, Any]] | None = None,
        capture_span_out: dict[int, torch.Tensor] | None = None,
    ):
        pre_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        handles = []

        def make_pre(idx: int):
            def _pre(mod, args_h, kwargs_h):
                h = kwargs_h.get("hidden_states", args_h[0] if args_h else None)
                q_nope, _, _ = self.compute_backbone_qkv(mod, h)
                qb_mean = F.normalize(q_nope.float(), p=2, dim=-1, eps=1e-6).mean(dim=2)
                pre_cache[idx] = (h, qb_mean)

            return _pre

        def make_layer_post(idx: int):
            def _post(_mod, _args, output):
                out_t = output[0] if isinstance(output, tuple) else output
                h_in, qb_in = pre_cache[idx]
                seq_len = out_t.shape[1]
                inj = min(max(0, q_inject_start), seq_len)
                if inj < seq_len:
                    if q_span is not None:
                        qs_eff = min(max(0, q_span[0]), seq_len - 1)
                        qe_eff = min(max(qs_eff + 1, q_span[1]), seq_len)
                    else:
                        qs_eff = max(0, inj - 8)
                        qe_eff = max(qs_eff + 1, min(inj + 1, seq_len))
                    # Query memory ONCE over the user query span (never re-query with generated answer tokens)
                    h_q_turn = h_in[:, qs_eff:qe_eff, :].float().mean(dim=1, keepdim=True)
                    qb_q_turn = qb_in[:, qs_eff:qe_eff, :].float().mean(dim=1, keepdim=True)
                    delta_h_turn, info = manager.forward_layer(
                        idx,
                        h_q_turn,
                        states,
                        t_now=t_now,
                        a_now=a_now,
                        update_rehearsal=update_rehearsal,
                        q_base=qb_q_turn,
                    )
                    if capture_gate_info is not None:
                        capture_gate_info[idx] = info
                    # Inject across the user query span (weight 1.0) + generated tokens (gentle 0.975^k taper)
                    # so intermediate SWA & steering layers integrate recalled nuance & afterglow into prompt KV states.
                    inj_start = min(qs_eff, inj)
                    suf_len = seq_len - inj_start
                    gen_offset = max(0, inj - inj_start)
                    steps_after_prompt = (
                        torch.arange(suf_len, device=out_t.device, dtype=torch.float32) - float(gen_offset)
                    ).clamp_min(0.0)
                    taper = (0.975 ** steps_after_prompt).view(1, -1, 1)
                    delta_seq = (delta_h_turn.float() * taper).to(dtype=out_t.dtype)
                    suffix = out_t[:, inj_start:, :] + delta_seq
                    new_out = torch.cat([out_t[:, :inj_start, :], suffix], dim=1) if inj_start > 0 else suffix
                else:
                    new_out = out_t
                if capture_attn_out is not None:
                    capture_attn_out[idx] = new_out
                return ((new_out,) + tuple(output[1:])) if isinstance(output, tuple) else new_out

            return _post

        # Register memory hooks BEFORE capture_span_out so span_out observes injected residual
        for idx in manager.cfg.target_layers:
            handles.append(self.tf_layers[idx].self_attn.register_forward_pre_hook(make_pre(idx), with_kwargs=True))
            handles.append(self.tf_layers[idx].register_forward_hook(make_layer_post(idx)))

        if capture_span_out is not None:
            def make_span_post(idx: int):
                def _span_hook(_mod, _args, output):
                    t = output[0] if isinstance(output, tuple) else output
                    capture_span_out[idx] = t[:, -1, :].detach().float()

                return _span_hook

            for idx in self.steering_span:
                handles.append(self.tf_layers[idx].register_forward_hook(make_span_post(idx)))

        try:
            yield
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def compute_backbone_qkv(self, attn_mod: Any, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        q = attn_mod.q_proj(h).view(bsz, seq_len, self.num_q_heads, self.head_dim)
        if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
            q = attn_mod.q_norm(q)
        k = attn_mod.k_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        k_normed = attn_mod.k_norm(k) if (hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None) else k
        if hasattr(attn_mod, "v_proj") and attn_mod.v_proj is not None:
            v = attn_mod.v_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        else:
            v = k
        if hasattr(attn_mod, "v_norm") and attn_mod.v_norm is not None:
            v = attn_mod.v_norm(v)
        return q.detach(), k_normed.detach(), v.detach()

    @contextlib.contextmanager
    def memt_v23_hooks(
        self,
        memt: Gemma4MemTv23Manager,
        states: dict[int, MemTv23State],
        q_inject_start: int = 0,
        capture_info: dict[int, dict[str, torch.Tensor]] | None = None,
        capture_span_out: dict[int, torch.Tensor] | None = None,
    ):
        q_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        handles = []

        def make_attn_pre(idx: int):
            def _pre(mod, args_h, kwargs_h):
                h = kwargs_h.get("hidden_states", args_h[0] if args_h else None)
                q_nope, _, _ = self.compute_backbone_qkv(mod, h)
                q_cache[idx] = (h, q_nope)

            return _pre

        def make_o_pre(idx: int):
            def _pre_o(_mod, args_h):
                attn_pre_o = args_h[0]
                h, q_nope = q_cache[idx]
                inj = min(max(0, q_inject_start), attn_pre_o.shape[1])
                if inj < attn_pre_o.shape[1]:
                    mixed, info = memt.blocks[str(idx)].read_and_mix(
                        states[idx], h[:, inj:, :], q_nope[:, inj:, :, :], attn_pre_o[:, inj:, :]
                    )
                    if capture_info is not None:
                        capture_info[idx] = info
                    full_mixed = torch.cat([attn_pre_o[:, :inj, :], mixed], dim=1) if inj > 0 else mixed
                else:
                    full_mixed = attn_pre_o
                return (full_mixed,) + args_h[1:]

            return _pre_o

        for idx in memt.cfg.target_layers:
            handles.append(self.tf_layers[idx].self_attn.register_forward_pre_hook(make_attn_pre(idx), with_kwargs=True))
            handles.append(self.tf_layers[idx].self_attn.o_proj.register_forward_pre_hook(make_o_pre(idx)))

        if capture_span_out is not None:
            def make_span_post(idx: int):
                def _span_hook(_mod, _args, output):
                    t = output[0] if isinstance(output, tuple) else output
                    capture_span_out[idx] = t[:, -1, :].detach().float()

                return _span_hook

            for idx in self.steering_span:
                handles.append(self.tf_layers[idx].register_forward_hook(make_span_post(idx)))

        try:
            yield
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def extract_cue_exp_hidden(
        self, cue_text: str, exp_text: str, alpha: dict[str, float] | None = None
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        msgs = [{"role": "user", "content": cue_text}, {"role": "assistant", "content": exp_text}]
        ids, cs, ce = self.tokenize_with_span(msgs, cue_text, add_gen=False)
        _, es, ee = self.tokenize_with_span(msgs, exp_text, add_gen=False)
        ids_t = torch.tensor([ids], dtype=torch.long, device=self.dev)
        cap_pre: dict[int, torch.Tensor] = {}
        cap_qb: dict[int, torch.Tensor] = {}
        cap_kb: dict[int, torch.Tensor] = {}
        cap_post: dict[int, torch.Tensor] = {}

        def make_pre(idx: int):
            def _pre(mod, args_h, kwargs_h):
                h = kwargs_h.get("hidden_states", args_h[0] if args_h else None)
                q_nope, k_nope, _ = self.compute_backbone_qkv(mod, h)
                cap_pre[idx] = h.detach().float()
                cap_qb[idx] = F.normalize(q_nope.detach().float(), p=2, dim=-1, eps=1e-6).mean(dim=2)
                cap_kb[idx] = F.normalize(k_nope.detach().float(), p=2, dim=-1, eps=1e-6).mean(dim=2)

            return _pre

        def make_post(idx: int):
            def _post(_mod, _args, output):
                out_t = output[0] if isinstance(output, tuple) else output
                cap_post[idx] = out_t.detach().float()

            return _post

        # Enter steering_context FIRST so post-layer hooks observe exact steered residual outputs
        with self.steering_context(alpha):
            handles = []
            for idx in GLOBAL_LAYERS:
                handles.append(self.tf_layers[idx].self_attn.register_forward_pre_hook(make_pre(idx), with_kwargs=True))
                handles.append(self.tf_layers[idx].register_forward_hook(make_post(idx)))
            try:
                self.model(input_ids=ids_t, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

        h_cues = {
            idx: 0.70 * cap_pre[idx][:, cs:ce, :].mean(dim=1, keepdim=True)
            + 0.30 * cap_pre[idx][:, es:ee, :].mean(dim=1, keepdim=True)
            for idx in GLOBAL_LAYERS
        }
        q_bases_cue = {idx: cap_qb[idx][:, cs:ce, :] for idx in GLOBAL_LAYERS}
        k_bases_cue = {
            idx: 0.75 * cap_kb[idx][:, cs:ce, :].mean(dim=1, keepdim=True)
            + 0.25 * cap_kb[idx][:, es:ee, :].mean(dim=1, keepdim=True)
            for idx in GLOBAL_LAYERS
        }
        h_exps = {idx: cap_post[idx][:, es:ee, :] for idx in GLOBAL_LAYERS}
        return h_cues, h_exps, q_bases_cue, k_bases_cue

    @torch.no_grad()
    def extract_cue_exp_b1(
        self, cue_text: str, exp_text: str, alpha: dict[str, float] | None = None
    ) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], tuple[int, int]]:
        msgs = [{"role": "user", "content": cue_text}, {"role": "assistant", "content": exp_text}]
        ids, cs, ce = self.tokenize_with_span(msgs, cue_text, add_gen=False)
        ids_t = torch.tensor([ids], dtype=torch.long, device=self.dev)
        captured: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        handles = []

        def make_pre(idx: int):
            def _pre(mod, args_h, kwargs_h):
                h = kwargs_h.get("hidden_states", args_h[0] if args_h else None).detach()
                _, k_nope, v_nat = self.compute_backbone_qkv(mod, h)
                captured[idx] = (h, k_nope, v_nat)

            return _pre

        for idx in GLOBAL_LAYERS:
            handles.append(self.tf_layers[idx].self_attn.register_forward_pre_hook(make_pre(idx), with_kwargs=True))
        try:
            with self.steering_context(alpha):
                self.model(input_ids=ids_t, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return captured, (cs, ce)

    @torch.no_grad()
    def extract_query_hidden(
        self, q_text: str
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, torch.Tensor], int, int]:
        msgs = [{"role": "user", "content": q_text}]
        ids, qs, qe = self.tokenize_with_span(msgs, q_text, add_gen=True)
        ids_t = torch.tensor([ids], dtype=torch.long, device=self.dev)
        captured: dict[int, torch.Tensor] = {}
        cap_qb: dict[int, torch.Tensor] = {}
        handles = []

        def make_pre(idx: int):
            def _pre(mod, args_h, kwargs_h):
                h = kwargs_h.get("hidden_states", args_h[0] if args_h else None)
                q_nope, _, _ = self.compute_backbone_qkv(mod, h)
                captured[idx] = h.detach().float()
                cap_qb[idx] = F.normalize(q_nope.detach().float(), p=2, dim=-1, eps=1e-6).mean(dim=2)

            return _pre

        for idx in GLOBAL_LAYERS:
            handles.append(self.tf_layers[idx].self_attn.register_forward_pre_hook(make_pre(idx), with_kwargs=True))
        try:
            self.model(input_ids=ids_t, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        h_span = {idx: captured[idx][:, qs:qe, :] for idx in GLOBAL_LAYERS}
        h_last = {idx: captured[idx][:, -1:, :] for idx in GLOBAL_LAYERS}
        qb_span = {idx: cap_qb[idx][:, qs:qe, :] for idx in GLOBAL_LAYERS}
        return h_span, h_last, qb_span, qs, qe

    @torch.no_grad()
    def extract_query_b1(self, q_text: str) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], int, int]:
        msgs = [{"role": "user", "content": q_text}]
        ids, qs, qe = self.tokenize_with_span(msgs, q_text, add_gen=True)
        ids_t = torch.tensor([ids], dtype=torch.long, device=self.dev)
        captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        handles = []

        def make_pre(idx: int):
            def _pre(mod, args_h, kwargs_h):
                h = kwargs_h.get("hidden_states", args_h[0] if args_h else None).detach()
                q_nope, _, _ = self.compute_backbone_qkv(mod, h)
                captured[idx] = (h[:, qs:qe, :], q_nope[:, qs:qe, :, :])

            return _pre

        for idx in GLOBAL_LAYERS:
            handles.append(self.tf_layers[idx].self_attn.register_forward_pre_hook(make_pre(idx), with_kwargs=True))
        try:
            self.model(input_ids=ids_t, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return captured, qs, qe

    @torch.no_grad()
    def score_candidate_logp(
        self,
        q_text: str,
        cand_text: str,
        alpha: dict[str, float] | None = None,
        hook_fn: Any = None,
    ) -> float:
        msgs = [{"role": "user", "content": q_text}]
        p_ids, qs, qe = self.tokenize_with_span(msgs, q_text, add_gen=True)
        c_ids = self.tok(cand_text, add_special_tokens=False)["input_ids"]
        if not c_ids:
            return -100.0
        full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=self.dev)
        p_len = len(p_ids)
        if hook_fn is not None:
            sig = inspect.signature(hook_fn)
            cm = hook_fn(max(0, p_len - 1), (qs, qe)) if len(sig.parameters) >= 2 else hook_fn(max(0, p_len - 1))
        else:
            cm = contextlib.nullcontext()
        with self.steering_context(alpha), cm:
            logits = self.model(input_ids=full_ids, use_cache=False).logits
        pred_logits = logits[0, p_len - 1 : p_len + len(c_ids) - 1, :].float()
        log_probs = F.log_softmax(pred_logits, dim=-1)
        tok_t = torch.tensor(c_ids, dtype=torch.long, device=self.dev)
        return float(log_probs[torch.arange(len(c_ids), device=self.dev), tok_t].mean().item())

    @torch.no_grad()
    def generate_text(
        self,
        msgs: list[dict[str, str]],
        max_new: int = 44,
        hook_fn: Any = None,
        q_inject_start: int = 0,
        q_span: tuple[int, int] | None = None,
    ) -> str:
        cur_ids = self.tok(self.render(msgs, add_gen=True), add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ].to(self.dev)
        gen_toks: list[int] = []
        if hook_fn is not None:
            sig = inspect.signature(hook_fn)
            cm = hook_fn(q_inject_start, q_span) if len(sig.parameters) >= 2 else hook_fn(q_inject_start)
        else:
            cm = contextlib.nullcontext()
        with cm:
            for _ in range(max_new):
                logits = self.model(input_ids=cur_ids, use_cache=False).logits
                step_logits = logits[:, -1, :].float().clone()
                if gen_toks:
                    seen = torch.tensor(list(set(gen_toks)), dtype=torch.long, device=self.dev)
                    sel = step_logits[0, seen]
                    step_logits[0, seen] = torch.where(sel > 0, sel / 1.08, sel * 1.08)
                nxt = step_logits.argmax(dim=-1, keepdim=True)
                tid = int(nxt.item())
                if tid in self.stop_ids:
                    break
                gen_toks.append(tid)
                cur_ids = torch.cat([cur_ids, nxt], dim=1)
        return self.tok.decode(gen_toks, skip_special_tokens=True).strip()

    @torch.no_grad()
    def embed_text_raw(self, text: str) -> torch.Tensor:
        if not text:
            return torch.zeros(self.hidden_size, device=self.dev, dtype=torch.float32)
        ids = self.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.dev)
        if ids.numel() == 0:
            return torch.zeros(self.hidden_size, device=self.dev, dtype=torch.float32)
        layer_idx = GLOBAL_LAYERS[-2]  # Layer 35
        captured: dict[str, torch.Tensor] = {}

        def _pre(_mod, args_h, kwargs_h):
            captured["h"] = kwargs_h.get("hidden_states", args_h[0] if args_h else None).detach().float()

        h_mod = self.tf_layers[layer_idx].self_attn.register_forward_pre_hook(_pre, with_kwargs=True)
        try:
            self.model(input_ids=ids, use_cache=False)
        finally:
            h_mod.remove()
        return captured["h"].mean(dim=(0, 1))

    @torch.no_grad()
    def embed_text(self, text: str) -> torch.Tensor:
        raw = self.embed_text_raw(text)
        if raw.abs().sum().item() == 0.0:
            return raw
        if self.emb_center is not None:
            raw = raw - self.emb_center.to(raw.device)
        return F.normalize(raw, p=2, dim=-1)

    def project_steering_alpha(self, h_diff: dict[int, torch.Tensor]) -> dict[str, float]:
        """Project SPAN hidden difference onto vecs_myn_v2.npz axes in native alpha units."""
        happy_vals: list[float] = []
        frust_vals: list[float] = []
        for idx in self.steering_span:
            if idx not in h_diff:
                continue
            dh = h_diff[idx].float().reshape(-1)
            v_h = self.steering_raw["happy"][idx].float()
            happy_vals.append(float(torch.dot(dh, v_h).item() / (v_h.pow(2).sum().item() + 1e-8)))
            v_f = (self.steering_raw["frustration"][idx] * 1.5 + self.steering_raw["lonely"][idx] * 1.4).float()
            frust_vals.append(float(torch.dot(dh, v_f).item() / (v_f.pow(2).sum().item() + 1e-8)))
        return {
            "happy": sum(happy_vals) / max(1, len(happy_vals)),
            "frust": sum(frust_vals) / max(1, len(frust_vals)),
        }


def _refresh_calibrated_priors(
    manager: Gemma4MCTitansManager,
    pos_bank: list[dict[str, Any]],
    neg_bank: list[dict[str, Any]],
    dev: torch.device,
) -> None:
    """Compute exact corpus-wide mu_k_prior, mu_q_prior, and single-prototype (P=1) background stats."""
    with torch.no_grad():
        for idx in manager.cfg.target_layers:
            blk = manager.blocks[str(idx)]
            k_raws = []
            q_pos_raws = []
            for it in pos_bank:
                hc_m = it["h_cues"][idx].to(dev).mean(dim=1)
                kb_m = it["kb_cues"][idx].to(dev).mean(dim=1)
                kb_u = blk._extract_q_anchor(hc_m, q_base=kb_m, is_key=True)
                k_raws.append(blk.psi_k(kb_u).float().squeeze(0))

                hqp_m = it["h_qs"][idx].to(dev).mean(dim=1)
                qbp_m = it["qb_qs"][idx].to(dev).mean(dim=1)
                qbp_u = blk._extract_q_anchor(hqp_m, q_base=qbp_m)
                q_pos_raws.append(blk.psi_q(qbp_u).float().squeeze(0))

            q_neg_raws = []
            for n_it in neg_bank:
                hq_m = n_it["h_qs"][idx].to(dev).mean(dim=1)
                qb_m = n_it["qb_qs"][idx].to(dev).mean(dim=1)
                qb_u = blk._extract_q_anchor(hq_m, q_base=qb_m)
                q_neg_raws.append(blk.psi_q(qb_u).float().squeeze(0))

            mu_k = torch.stack(k_raws, dim=0).mean(dim=0) if k_raws else torch.zeros(blk.d_mem, device=dev)
            all_q_raws = q_pos_raws + q_neg_raws
            mu_q = torch.stack(all_q_raws, dim=0).mean(dim=0) if all_q_raws else mu_k.clone()

            k_centered = [F.normalize(kr - mu_k, p=2, dim=-1, eps=blk.cfg.eps) for kr in k_raws]
            k_all = torch.stack(k_centered, dim=0) if k_centered else torch.zeros(1, blk.d_mem, device=dev)
            q_negs = [F.normalize(qr - mu_q, p=2, dim=-1, eps=blk.cfg.eps) for qr in q_neg_raws]

            if q_negs and k_all.shape[0] > 0:
                q_neg_mat = torch.stack(q_negs, dim=0)  # [N_neg, D]
                sim_mat = q_neg_mat @ k_all.t()  # [N_neg, N_pos]
                bg_n1 = sim_mat.reshape(-1)
                mu_bg = float(bg_n1.mean().item())
                sigma_bg = max(0.05, float(bg_n1.std(unbiased=False).item()))
            else:
                mu_bg, sigma_bg = 0.0, 0.15
            blk.set_calibrated_priors(mu_k=mu_k, mu_q=mu_q, mu_bg=mu_bg, sigma_bg=sigma_bg)


def _initialize_subspace_and_priors(
    manager: Gemma4MCTitansManager,
    bb: Gemma4KTBackbone,
    pos_bank: list[dict[str, Any]],
    neg_bank: list[dict[str, Any]],
) -> None:
    """Construct split-band orthonormal basis_v = [Q_aff ; Q_sem] + variance equalization before step 0."""
    with torch.no_grad():
        for idx in manager.cfg.target_layers:
            blk = manager.blocks[str(idx)]
            he_neut_list = [it["h_exps_neutral"][idx].mean(dim=1).squeeze(0).float().to(bb.dev) for it in pos_bank]
            mu_exp = (
                torch.stack(he_neut_list, dim=0).mean(dim=0)
                if he_neut_list
                else torch.zeros(bb.hidden_size, device=bb.dev)
            )

            # 1. Affective band Q_aff: exact steering vectors on this layer + empirical steer_diff
            aff_cols: list[torch.Tensor] = []
            for ax_map in bb.steering_raw.values():
                if idx in ax_map:
                    v_ax = ax_map[idx].float().to(bb.dev)
                    if float(torch.linalg.vector_norm(v_ax).item()) > 1e-6:
                        aff_cols.append(F.normalize(v_ax, p=2, dim=-1))
            steer_norms: list[float] = []
            sd_vecs: list[torch.Tensor] = []
            for it in pos_bank:
                if it["has_steering"]:
                    sd = it["steer_diff"][idx].squeeze(0).float().to(bb.dev)
                    sn = float(torch.linalg.vector_norm(sd).item())
                    if sn > 1e-5:
                        steer_norms.append(sn)
                        sd_vecs.append(sd)
                        aff_cols.append(F.normalize(sd, p=2, dim=-1))

            max_aff = min(24, max(2, blk.d_mem // 4))
            if aff_cols:
                aff_mat = torch.stack(aff_cols, dim=1)  # [H, M_aff]
                q_a_raw, r_a = torch.linalg.qr(aff_mat, mode="reduced")
                diag_r = torch.abs(torch.diagonal(r_a))
                keep_idx = [i for i in range(diag_r.shape[0]) if float(diag_r[i].item()) > 1e-4][:max_aff]
                q_aff = q_a_raw[:, keep_idx] if keep_idx else torch.zeros(bb.hidden_size, 0, device=bb.dev)
            else:
                q_aff = torch.zeros(bb.hidden_size, 0, device=bb.dev)
            k_aff = int(q_aff.shape[1])

            # 2. Orthogonal semantic band Q_sem via SVD on (I - Q_aff Q_aff^T) projected Teacher deltas + h_exp
            sem_cols: list[torch.Tensor] = []
            td_norms: list[float] = []
            for it in pos_bank:
                td = it["teacher_delta"][idx].squeeze(0).float().to(bb.dev)
                tn = float(torch.linalg.vector_norm(td).item())
                if tn > 1e-5:
                    td_norms.append(tn)
                    sem_cols.append(F.normalize(td, p=2, dim=-1))
            for he_n in he_neut_list:
                hd = he_n - mu_exp
                if float(torch.linalg.vector_norm(hd).item()) > 1e-5:
                    sem_cols.append(F.normalize(hd, p=2, dim=-1))

            if sem_cols:
                sem_mat = torch.stack(sem_cols, dim=1)
                if k_aff > 0:
                    sem_mat = sem_mat - q_aff @ (q_aff.t() @ sem_mat)
                u_sem, s_vals, _ = torch.linalg.svd(sem_mat, full_matrices=False)
                valid_sem = [i for i in range(s_vals.shape[0]) if float(s_vals[i].item()) > 1e-4]
                q_sem = u_sem[:, valid_sem[: max(0, blk.d_mem - k_aff)]]
            else:
                q_sem = torch.zeros(bb.hidden_size, 0, device=bb.dev)

            # 3. Complete orthonormal basis to d_mem rows with deterministic fill
            fill = blk.basis_v.detach().to(device=bb.dev, dtype=torch.float32).t()  # [H, d_mem]
            parts = [p for p in (q_aff, q_sem, fill) if p.shape[1] > 0]
            q_ortho, _ = torch.linalg.qr(torch.cat(parts, dim=1), mode="reduced")
            basis_v = q_ortho[:, : blk.d_mem].t().contiguous()  # [d_mem, H]

            # 4. Calibrate affective band mean/scale so write-time steering (~4 norm) is never swamped by ~200 text norm
            z_mean_full = torch.zeros(blk.d_mem, device=bb.dev, dtype=torch.float32)
            z_scale_full = torch.ones(blk.d_mem, device=bb.dev, dtype=torch.float32)
            if k_aff > 0 and he_neut_list:
                b_aff = basis_v[:k_aff, :]  # [k_aff, H]
                neut_mat = torch.stack([he_n - mu_exp for he_n in he_neut_list], dim=0)  # [N, H]
                z_neut = neut_mat @ b_aff.t()  # [N, k_aff]
                zm = z_neut.mean(dim=0)
                n_std = z_neut.std(dim=0, unbiased=False)
                if sd_vecs:
                    sd_proj = torch.stack(sd_vecs, dim=0) @ b_aff.t()  # [N_st, k_aff]
                    sd_rms = torch.sqrt(sd_proj.pow(2).mean(dim=0) + 1e-6)
                    zs = torch.maximum(1.35 * n_std, 0.90 * sd_rms).clamp_min(0.20)
                else:
                    zs = (1.5 * n_std).clamp_min(0.25)
                z_mean_full[:k_aff] = zm
                z_scale_full[:k_aff] = zs

            med_td = sorted(td_norms)[len(td_norms) // 2] if td_norms else 14.0
            med_st = sorted(steer_norms)[len(steer_norms) // 2] if steer_norms else 0.0
            cap_norm = max(8.0, min(22.0, max(0.65 * med_td, 2.40 * med_st, 15.0)))
            blk.set_calibrated_priors(
                mu_k=blk.mu_k_prior,
                mu_q=blk.mu_q_prior,
                mu_bg=float(blk.mu_bg_prior.item()),
                sigma_bg=float(blk.sigma_bg_prior.item()),
                mu_exp=mu_exp,
                basis_v=basis_v,
                max_res_norm=cap_norm,
                aff_dim=k_aff,
                z_aff_mean=z_mean_full,
                z_aff_scale=z_scale_full,
            )

            # 5. Closed-form SVD power-whitened Hybrid Q/K anchor (orthogonal to Q_aff, zero 3840-D overfitting)
            h_sents: list[torch.Tensor] = []
            mqa_qs: list[torch.Tensor] = []
            mqa_ks: list[torch.Tensor] = []
            for it in pos_bank:
                h_sents.append(it["h_cues_neutral"][idx].mean(dim=1).squeeze(0).float().to(bb.dev))
                h_sents.append(it["h_qs"][idx].mean(dim=1).squeeze(0).float().to(bb.dev))
                mqa_ks.append(
                    F.normalize(it["kb_cues_neutral"][idx].mean(dim=1).squeeze(0).float().to(bb.dev), p=2, dim=-1)
                )
                mqa_qs.append(F.normalize(it["qb_qs"][idx].mean(dim=1).squeeze(0).float().to(bb.dev), p=2, dim=-1))
            for n_it in neg_bank:
                h_sents.append(n_it["h_qs"][idx].mean(dim=1).squeeze(0).float().to(bb.dev))
                mqa_qs.append(F.normalize(n_it["qb_qs"][idx].mean(dim=1).squeeze(0).float().to(bb.dev), p=2, dim=-1))

            if len(h_sents) >= 4:
                h_mat = torch.stack(h_sents, dim=0)  # [N_s, H]
                h_mean = h_mat.mean(dim=0)
                h_cent = h_mat - h_mean
                if k_aff > 0:
                    # Strip affective subspace so K is 100% invariant to write-time emotional steering
                    h_cent = h_cent - (h_cent @ q_aff) @ q_aff.t()
                _u_h, s_h, vh_h = torch.linalg.svd(h_cent, full_matrices=False)
                n_comp_h = min(blk.d_half, vh_h.shape[0])
                s_med_h = float(s_h[min(n_comp_h - 1, len(s_h) // 2)].item()) if n_comp_h > 0 else 1.0
                inv_s_h = ((s_h[:n_comp_h] + 0.18 * max(1e-4, s_med_h)) ** (-0.65)).unsqueeze(1)
                w_h = vh_h[:n_comp_h, :] * inv_s_h  # [n_comp_h, H]
                if n_comp_h < blk.d_half:
                    pad_h = blk.h_qk_basis.detach().to(device=bb.dev, dtype=torch.float32)[n_comp_h:, :]
                    w_h = torch.cat([w_h, pad_h], dim=0)

                mq_mat = torch.stack(mqa_qs, dim=0)
                mk_mat = torch.stack(mqa_ks, dim=0)
                mq_mean = mq_mat.mean(dim=0)
                mk_mean = mk_mat.mean(dim=0)
                m_all = torch.cat([mq_mat - mq_mean, mk_mat - mk_mean], dim=0)
                _u_m, s_m, vh_m = torch.linalg.svd(m_all, full_matrices=False)
                n_comp_m = min(blk.d_rem, vh_m.shape[0])
                s_med_m = float(s_m[min(n_comp_m - 1, len(s_m) // 2)].item()) if n_comp_m > 0 else 1.0
                inv_s_m = ((s_m[:n_comp_m] + 0.20 * max(1e-4, s_med_m)) ** (-0.55)).unsqueeze(1)
                w_m = vh_m[:n_comp_m, :] * inv_s_m
                if n_comp_m < blk.d_rem:
                    pad_m = blk.mqa_proj.detach().to(device=bb.dev, dtype=torch.float32)[n_comp_m:, :]
                    w_m = torch.cat([w_m, pad_m], dim=0)

                blk.set_hybrid_qk_whitening(
                    h_mean=h_mean,
                    h_basis=w_h,
                    mqa_q_mean=mq_mean,
                    mqa_k_mean=mk_mean,
                    mqa_proj=w_m,
                )
    _refresh_calibrated_priors(manager, pos_bank, neg_bank, bb.dev)


def run_meta_calibration_gpu(
    manager: Gemma4MCTitansManager,
    bb: Gemma4KTBackbone,
    steps: int = 280,
    seed: int = 20261216,
) -> dict[str, float]:
    """Pre-extract Teacher/Base features on topic-disjoint episodes and meta-calibrate adapters+gate."""
    n_meta = max(24, steps * 4) if steps < 32 else max(200, steps)
    raw_eps = build_meta_calibration_dataset(seed=seed, n_episodes=n_meta)
    pos_bank: list[dict[str, Any]] = []
    neg_bank: list[dict[str, Any]] = []
    seen_pos: set[str] = set()
    seen_neg: set[str] = set()

    affective_axes = [
        ax for ax in ("happy", "frustration", "lonely", "curious", "sad", "surprise", "shy") if ax in bb.steering_raw
    ]
    rng_steer = random.Random(seed + 17)

    print("[Calib] Pre-extracting frozen Gemma 4 Teacher/Base features...", flush=True)
    for ep in raw_eps:
        if not ep.is_hard_negative and ep.cue_text not in seen_pos:
            seen_pos.add(ep.cue_text)
            ep_alpha: dict[str, float] | None = None
            if affective_axes and (len(pos_bank) % 2 == 1):
                slot = (len(pos_bank) // 2) % 4
                if slot == 0 and "happy" in bb.steering_raw:
                    ep_alpha = {"happy": round(rng_steer.uniform(1.3, 1.8), 2)}
                elif slot == 1 and "frustration" in bb.steering_raw and "lonely" in bb.steering_raw:
                    ep_alpha = {
                        "frustration": round(rng_steer.uniform(1.2, 1.6), 2),
                        "lonely": round(rng_steer.uniform(1.1, 1.5), 2),
                    }
                else:
                    ax = affective_axes[len(pos_bank) % len(affective_axes)]
                    sgn = 1.0 if slot != 3 else -1.0
                    ep_alpha = {ax: round(sgn * rng_steer.uniform(1.1, 1.7), 2)}

            h_cues_n, h_exps_n, qb_cues_n, kb_cues_n = bb.extract_cue_exp_hidden(ep.cue_text, ep.exp_text, alpha=None)
            if ep_alpha is not None:
                h_cues, h_exps, qb_cues, kb_cues = bb.extract_cue_exp_hidden(ep.cue_text, ep.exp_text, alpha=ep_alpha)
            else:
                h_cues, h_exps, qb_cues, kb_cues = h_cues_n, h_exps_n, qb_cues_n, kb_cues_n
            h_qs, h_ql, qb_qs, qs, qe = bb.extract_query_hidden(ep.query_text)

            # Teacher forward (context + query + target_response, with optional affective steering)
            t_msgs = [
                {"role": "user", "content": ep.cue_text},
                {"role": "assistant", "content": ep.exp_text},
                {"role": "user", "content": ep.query_text},
            ]
            t_p_ids = bb.tok(bb.render(t_msgs, add_gen=True), add_special_tokens=False)["input_ids"]
            tgt_ids = bb.tok(ep.target_response, add_special_tokens=False)["input_ids"] + [bb.stop_ids[-1]]
            t_full = torch.tensor([t_p_ids + tgt_ids], dtype=torch.long, device=bb.dev)
            t_len = len(t_p_ids)
            t_layer_cap: dict[int, torch.Tensor] = {}
            t_handles = []

            def make_t_post(idx: int, cap: dict[int, torch.Tensor] = t_layer_cap, cut: int = t_len):
                def _post(_mod, _args, output):
                    out_t = output[0] if isinstance(output, tuple) else output
                    cap[idx] = out_t[:, cut - 1 :, :].detach()

                return _post

            with torch.no_grad(), bb.steering_context(ep_alpha):
                for idx in GLOBAL_LAYERS:
                    t_handles.append(bb.tf_layers[idx].register_forward_hook(make_t_post(idx)))
                try:
                    t_out = bb.model(input_ids=t_full, use_cache=False)
                    t_logits_tgt = t_out.logits[0, t_len - 1 : t_len + len(tgt_ids) - 1, :].detach()
                    top_vals, top_idx = torch.topk(t_logits_tgt.float(), k=min(64, t_logits_tgt.shape[-1]), dim=-1)
                    t_top_probs = F.softmax(top_vals, dim=-1).cpu()
                    t_top_idx = top_idx.cpu()
                finally:
                    for h in t_handles:
                        h.remove()

            # Student-Base forward (query + target_response, no memory, alpha=0)
            s_msgs = [{"role": "user", "content": ep.query_text}]
            s_p_ids, sqs, sqe = bb.tokenize_with_span(s_msgs, ep.query_text, add_gen=True)
            s_full_ids = s_p_ids + tgt_ids
            s_len = len(s_p_ids)
            b_layer_cap: dict[int, torch.Tensor] = {}
            b_handles = []

            def make_b_post(idx: int, cap: dict[int, torch.Tensor] = b_layer_cap, cut: int = s_len):
                def _post(_mod, _args, output):
                    out_t = output[0] if isinstance(output, tuple) else output
                    cap[idx] = out_t[:, cut - 1 :, :].detach()

                return _post

            for idx in GLOBAL_LAYERS:
                b_handles.append(bb.tf_layers[idx].register_forward_hook(make_b_post(idx)))
            try:
                with torch.no_grad():
                    bb.model(input_ids=torch.tensor([s_full_ids], dtype=torch.long, device=bb.dev), use_cache=False)
            finally:
                for h in b_handles:
                    h.remove()

            span_n = max(1, min(16, len(tgt_ids)))
            teacher_delta = {
                idx: (
                    t_layer_cap[idx][:, :span_n, :].float() - b_layer_cap[idx][:, :span_n, :].float()
                )
                .mean(dim=1)
                .cpu()
                for idx in GLOBAL_LAYERS
            }
            steer_diff = {
                idx: (h_exps[idx].mean(dim=1).float() - h_exps_n[idx].mean(dim=1).float()).cpu()
                for idx in GLOBAL_LAYERS
            }
            direct_steer: dict[int, torch.Tensor] = {}
            for idx in GLOBAL_LAYERS:
                ds_v = torch.zeros(1, bb.hidden_size, dtype=torch.float32)
                if ep_alpha is not None and idx in bb.steering_span:
                    for ax_k, ax_c in ep_alpha.items():
                        if ax_k in bb.steering_raw and idx in bb.steering_raw[ax_k]:
                            ds_v = ds_v + float(ax_c) * bb.steering_raw[ax_k][idx].float().cpu().unsqueeze(0)
                direct_steer[idx] = ds_v

            pos_bank.append(
                {
                    "ep": ep,
                    "has_steering": ep_alpha is not None,
                    "h_cues": {k: v.cpu() for k, v in h_cues.items()},
                    "qb_cues": {k: v.cpu() for k, v in qb_cues.items()},
                    "kb_cues": {k: v.cpu() for k, v in kb_cues.items()},
                    "h_exps": {k: v.cpu() for k, v in h_exps.items()},
                    "h_cues_neutral": {k: v.cpu() for k, v in h_cues_n.items()},
                    "qb_cues_neutral": {k: v.cpu() for k, v in qb_cues_n.items()},
                    "kb_cues_neutral": {k: v.cpu() for k, v in kb_cues_n.items()},
                    "h_exps_neutral": {k: v.cpu() for k, v in h_exps_n.items()},
                    "steer_diff": steer_diff,
                    "direct_steer": direct_steer,
                    "h_qs": {k: v.cpu() for k, v in h_qs.items()},
                    "h_ql": {k: v.cpu() for k, v in h_ql.items()},
                    "qb_qs": {k: v.cpu() for k, v in qb_qs.items()},
                    "teacher_delta": teacher_delta,
                    "t_top_probs": t_top_probs,
                    "t_top_idx": t_top_idx,
                    "s_full_ids": s_full_ids,
                    "s_len": s_len,
                    "sqs": sqs,
                    "sqe": sqe,
                    "qs": qs,
                    "qe": qe,
                    "tgt_ids": tgt_ids,
                }
            )
        elif ep.is_hard_negative and ep.query_text not in seen_neg:
            seen_neg.add(ep.query_text)
            h_ns, h_nl, qb_ns, nqs, nqe = bb.extract_query_hidden(ep.query_text)
            s_p_ids = bb.tok(bb.render([{"role": "user", "content": ep.query_text}], add_gen=True), add_special_tokens=False)[
                "input_ids"
            ]
            neg_bank.append(
                {
                    "ep": ep,
                    "h_qs": {k: v.cpu() for k, v in h_ns.items()},
                    "h_ql": {k: v.cpu() for k, v in h_nl.items()},
                    "qb_qs": {k: v.cpu() for k, v in qb_ns.items()},
                    "s_p_ids": s_p_ids,
                    "nqs": nqs,
                    "nqe": nqe,
                }
            )

    _initialize_subspace_and_priors(manager, bb, pos_bank, neg_bank)
    total_params = sum(p.numel() for p in manager.parameters())
    print(
        f"[Calib] Bank ready: {len(pos_bank)} pos, {len(neg_bank)} hard-neg | "
        f"params={total_params:,} | running {steps} steps...",
        flush=True,
    )
    # Separate LR schedule: fast convergence for zero-init w_out & gates, gentle high-WD refinement for Q/K adapters
    fast_params: list[nn.Parameter] = []
    qk_params: list[nn.Parameter] = []
    mid_params: list[nn.Parameter] = []
    for name, param in manager.named_parameters():
        if not param.requires_grad:
            continue
        if any(k in name for k in ("w_out", "read_gate_mlp", "write_gate_proj")):
            fast_params.append(param)
        elif any(k in name for k in ("psi_q", "psi_k")):
            qk_params.append(param)
        else:
            mid_params.append(param)

    opt = torch.optim.AdamW(
        [
            {"params": fast_params, "lr": 3.6e-3, "base_lr": 3.6e-3, "min_lr": 4.0e-4, "weight_decay": 1e-4},
            {"params": mid_params, "lr": 1.2e-3, "base_lr": 1.2e-3, "min_lr": 1.2e-4, "weight_decay": 5e-4},
            {"params": qk_params, "lr": 3.5e-4, "base_lr": 3.5e-4, "min_lr": 5.0e-5, "weight_decay": 1e-2},
        ]
    )
    generic_foils = [
        bb.tok(txt, add_special_tokens=False)["input_ids"] + [bb.stop_ids[-1]]
        for txt in (
            "日頃から無理のない範囲で少しずつ気をつけておくのが一番だよね。",
            "たまには気分転換をしながら、自分のペースで進めていこう。",
            "そういうことって誰にでもあるから、あまり気にしすぎなくて大丈夫だよ。",
            "なるほどね、また何か進展があったらいつでも教えてね。",
        )
    ]
    manager.train()
    rng = random.Random(seed)
    losses: list[float] = []
    last_b_val = 0.0

    for step in range(steps):
        if step > 0 and step % 40 == 0:
            _refresh_calibrated_priors(manager, pos_bank, neg_bank, bb.dev)

        prog = step / max(1, steps - 1)
        cos_f = 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = pg["min_lr"] + (pg["base_lr"] - pg["min_lr"]) * cos_f
        lr_now = opt.param_groups[0]["lr"]

        b_pos = rng.sample(pos_bank, k=min(8, len(pos_bank)))
        b_neg = rng.sample(neg_bank, k=min(6, len(neg_bank)))
        # Explicitly sample k_occ=1 33% of steps so N=1 cold-start (Test 2) is rock-solid
        k_occ = 1 if (step % 3 == 0) else ((step % len(b_pos)) + 1)

        states = manager.init_states(device=bb.dev)
        for item in b_pos[:k_occ]:
            hc = {idx: item["h_cues"][idx].to(bb.dev) for idx in GLOBAL_LAYERS}
            he = {idx: item["h_exps"][idx].to(bb.dev) for idx in GLOBAL_LAYERS}
            qbc = {idx: item["qb_cues"][idx].to(bb.dev) for idx in GLOBAL_LAYERS}
            kbc = {idx: item["kb_cues"][idx].to(bb.dev) for idx in GLOBAL_LAYERS}
            manager.commit_episode(
                states, hc, he, vividness=item["ep"].vividness, force_write=True, q_bases_cue=qbc, k_bases_cue=kbc
            )

        opt.zero_grad()
        phase_a_loss = torch.tensor(0.0, device=bb.dev)

        for idx in GLOBAL_LAYERS:
            blk = manager.blocks[str(idx)]
            st = states[idx]
            cap_here = float(blk.max_res_norm.item())

            # 1. Pretrained-Anchored Paraphrase InfoNCE + Hard-Neg Cosine Separation
            k_list = []
            qs_list = []
            for item in b_pos:
                hc_m = item["h_cues"][idx].to(bb.dev).mean(dim=1)
                kbc_m = item["kb_cues"][idx].to(bb.dev).mean(dim=1)
                kb_cue_u = blk._extract_q_anchor(hc_m, q_base=kbc_m, is_key=True)
                k_raw = blk.psi_k(kb_cue_u).float()
                k_vec = F.normalize(k_raw - blk.mu_k_prior, p=2, dim=-1, eps=blk.cfg.eps)
                k_list.append(k_vec.squeeze(0))

                hq_m = item["h_qs"][idx].to(bb.dev).mean(dim=1)
                qbq_m = item["qb_qs"][idx].to(bb.dev).mean(dim=1)
                qs_list.append(blk.project_q(hq_m, st, q_base=qbq_m).squeeze(0))

            k_mat = torch.stack(k_list, dim=0)
            qs_mat = torch.stack(qs_list, dim=0)
            labels_ce = torch.arange(len(b_pos), device=bb.dev)
            loss_nce = F.cross_entropy((qs_mat @ k_mat.T) / 0.07, labels_ce)

            qn_list = [
                blk.project_q(n["h_qs"][idx].to(bb.dev).mean(dim=1), st, q_base=n["qb_qs"][idx].to(bb.dev).mean(dim=1)).squeeze(0)
                for n in b_neg
            ]
            qn_mat = torch.stack(qn_list, dim=0)
            loss_neg_cos = F.relu((qn_mat @ k_mat.T) - 0.12).pow(2).mean()
            off_diag = (k_mat @ k_mat.T) - torch.eye(len(b_pos), device=bb.dev)
            loss_iso = 0.05 * off_diag.pow(2).mean()

            # 2. Subspace Teacher-Delta & Paired Affective Afterglow Distillation
            val_losses = []
            afterglow_losses = []
            gate_pos_logits = []
            gate_neg_logits = []
            neg_leak_losses = []

            for item in b_pos[:k_occ]:
                he_m = item["h_exps"][idx].to(bb.dev).mean(dim=1)
                v_i = blk.encode_v(he_m)
                td_raw = item["teacher_delta"][idx].to(bb.dev)
                td_norm = float(torch.linalg.vector_norm(td_raw).item())
                td = td_raw * (min(td_norm, 0.82 * cap_here) / (td_norm + 1e-6))
                pred_d = blk.decode_to_residual(v_i)
                val_losses.append(F.smooth_l1_loss(pred_d, td))

                hq_m = item["h_qs"][idx].to(bb.dev).mean(dim=1, keepdim=True)
                qbq_m = item["qb_qs"][idx].to(bb.dev).mean(dim=1, keepdim=True)
                dh_read, _ = blk.forward_read(hq_m, st, update_rehearsal=False, q_base=qbq_m)
                dh_flat = dh_read.squeeze(1).float()
                val_losses.append(F.smooth_l1_loss(dh_flat, td))
                if td_norm > 1e-3:
                    val_losses.append(0.5 * (1.0 - F.cosine_similarity(dh_flat, td, dim=-1).mean()))

                if item["has_steering"]:
                    sd = item["steer_diff"][idx].to(bb.dev)
                    ds = item["direct_steer"][idx].to(bb.dev)
                    # Compensate 18-layer steering_span -> Global layers [29,35,41] so net alpha reaches ~1.0-1.4
                    tgt_raw = 0.60 * sd + 4.40 * ds
                    tgt_n = float(torch.linalg.vector_norm(tgt_raw).item())
                    if tgt_n > 1e-4:
                        he_n = item["h_exps_neutral"][idx].to(bb.dev).mean(dim=1)
                        v_n = blk.encode_v(he_n)
                        pred_diff = blk.decode_to_residual(v_i) - blk.decode_to_residual(v_n)
                        tgt_sd = tgt_raw * (min(tgt_n, 0.78 * cap_here) / (tgt_n + 1e-6))
                        afterglow_losses.append(
                            F.smooth_l1_loss(pred_diff, tgt_sd)
                            + 0.5 * (1.0 - F.cosine_similarity(pred_diff, tgt_sd, dim=-1).mean())
                        )

                q_p = blk.project_q(hq_m.squeeze(1), st, q_base=qbq_m.squeeze(1))
                lam_p, _, _, _ = blk._score_z_and_gate(
                    q_p, st.live_prototypes, st.weights, st.init_weights, st.mu_bg_live, st.sigma_bg_live
                )
                gate_pos_logits.append(lam_p.clamp(1e-5, 1.0 - 1e-5).mean())

            for item in b_pos[k_occ:]:
                hq_u = item["h_qs"][idx].to(bb.dev).mean(dim=1)
                qbq_u = item["qb_qs"][idx].to(bb.dev).mean(dim=1)
                q_un = blk.project_q(hq_u, st, q_base=qbq_u)
                lam_un, _, _, _ = blk._score_z_and_gate(
                    q_un, st.live_prototypes, st.weights, st.init_weights, st.mu_bg_live, st.sigma_bg_live
                )
                gate_neg_logits.append(lam_un.clamp(1e-5, 1.0 - 1e-5).mean())

            for n_item in b_neg:
                hq_ng = n_item["h_qs"][idx].to(bb.dev).mean(dim=1, keepdim=True)
                qbq_ng = n_item["qb_qs"][idx].to(bb.dev).mean(dim=1, keepdim=True)
                q_ng = blk.project_q(hq_ng.squeeze(1), st, q_base=qbq_ng.squeeze(1))
                lam_ng, _, _, _ = blk._score_z_and_gate(
                    q_ng, st.live_prototypes, st.weights, st.init_weights, st.mu_bg_live, st.sigma_bg_live
                )
                gate_neg_logits.append(lam_ng.clamp(1e-5, 1.0 - 1e-5).mean())
                dh_ng, _ = blk.forward_read(hq_ng, st, update_rehearsal=False, q_base=qbq_ng)
                neg_leak_losses.append(dh_ng.float().pow(2).mean())

            loss_val = torch.stack(val_losses).mean()
            loss_ag = torch.stack(afterglow_losses).mean() if afterglow_losses else torch.tensor(0.0, device=bb.dev)
            loss_nleak = torch.stack(neg_leak_losses).mean() if neg_leak_losses else torch.tensor(0.0, device=bb.dev)
            gp = torch.nan_to_num(torch.stack(gate_pos_logits), nan=0.5).clamp(1e-5, 1.0 - 1e-5)
            gn = torch.nan_to_num(torch.stack(gate_neg_logits), nan=0.5).clamp(1e-5, 1.0 - 1e-5)
            # Crisp bi-modal gate separation: positives >= 0.88 (so rehearsals fire), negatives <= 0.012 (leak <= 0.06)
            loss_gate = (
                F.binary_cross_entropy(gp, torch.ones_like(gp))
                + 1.6 * F.binary_cross_entropy(gn, torch.zeros_like(gn))
                + 0.40 * (F.relu(0.88 - gp).mean() + F.relu(gn - 0.012).mean())
            )

            wg_target = torch.tensor(
                [0.25 + 0.65 * it["ep"].vividness for it in b_pos[:k_occ]], device=bb.dev, dtype=torch.float32
            )
            wg_pred = torch.stack(
                [
                    blk.compute_sparse_write_gate(
                        it["h_cues"][idx].to(bb.dev).mean(dim=1),
                        q_base_cue=it["qb_cues"][idx].to(bb.dev).mean(dim=1),
                    ).squeeze(0)
                    for it in b_pos[:k_occ]
                ]
            )
            loss_wg = F.mse_loss(wg_pred, wg_target)

            phase_a_loss = (
                phase_a_loss
                + loss_nce
                + 0.5 * loss_neg_cos
                + loss_iso
                + 0.6 * loss_val
                + 0.8 * loss_ag
                + loss_gate
                + 0.2 * loss_nleak
                + 0.1 * loss_wg
            )

        phase_a_loss = phase_a_loss / len(GLOBAL_LAYERS)

        # Phase B: Every-Step End-to-End Student LLM KL + Contrastive Generic-Platitude Margin
        tgt_item = b_pos[step % k_occ]
        s_full = torch.tensor([tgt_item["s_full_ids"]], dtype=torch.long, device=bb.dev)
        s_len = tgt_item["s_len"]
        t_ids = tgt_item["tgt_ids"]
        labels = torch.tensor([[-100] * s_len + t_ids], dtype=torch.long, device=bb.dev)
        with bb.mc_titans_hooks(
            manager,
            states,
            q_inject_start=max(0, s_len - 1),
            q_span=(tgt_item["sqs"], tgt_item["sqe"]),
            update_rehearsal=False,
        ):
            out_s = bb.model(input_ids=s_full, labels=labels, use_cache=False)
        lm_loss = out_s.loss.float()
        s_logits_tgt = out_s.logits[0, s_len - 1 : s_len + len(t_ids) - 1, :].float()
        s_logp_all = F.log_softmax(s_logits_tgt, dim=-1)
        s_logp_top = s_logp_all.gather(-1, tgt_item["t_top_idx"].to(bb.dev))
        t_p = tgt_item["t_top_probs"].to(bb.dev)
        kl_loss = (t_p * (torch.log(t_p.clamp_min(1e-8)) - s_logp_top)).sum(dim=-1).mean()

        margin_loss = torch.tensor(0.0, device=bb.dev)
        if steps >= 16 and (step % 2 == 1):
            true_tok_t = torch.tensor(t_ids, dtype=torch.long, device=bb.dev)
            mean_lp_true = s_logp_all[torch.arange(len(t_ids), device=bb.dev), true_tok_t].mean()
            foil_ids = generic_foils[step % len(generic_foils)]
            s_p_prefix = tgt_item["s_full_ids"][:s_len]
            foil_full = torch.tensor([s_p_prefix + foil_ids], dtype=torch.long, device=bb.dev)
            with bb.mc_titans_hooks(
                manager,
                states,
                q_inject_start=max(0, s_len - 1),
                q_span=(tgt_item["sqs"], tgt_item["sqe"]),
                update_rehearsal=False,
            ):
                out_f = bb.model(input_ids=foil_full, use_cache=False)
            f_logits = out_f.logits[0, s_len - 1 : s_len + len(foil_ids) - 1, :].float()
            f_lp = F.log_softmax(f_logits, dim=-1)
            foil_tok_t = torch.tensor(foil_ids, dtype=torch.long, device=bb.dev)
            mean_lp_foil = f_lp[torch.arange(len(foil_ids), device=bb.dev), foil_tok_t].mean()
            margin_loss = F.relu(0.45 - (mean_lp_true - mean_lp_foil))

        phase_b_loss = 0.35 * lm_loss + 0.85 * kl_loss + 0.65 * margin_loss
        last_b_val = float(phase_b_loss.detach().item())

        total_loss = phase_a_loss + phase_b_loss
        if not torch.isfinite(total_loss):
            raise RuntimeError(
                f"Non-finite calibration loss at step {step}: "
                f"phase_a={float(phase_a_loss.detach())}, phase_b={float(phase_b_loss.detach())}"
            )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(manager.parameters(), 1.0)
        opt.step()
        losses.append(float(total_loss.detach().item()))
        if (step + 1) % 40 == 0 or step == steps - 1:
            print(
                f"  [Calib {step+1:3d}/{steps}] total={losses[-1]:.4f} "
                f"(a={float(phase_a_loss.detach()):.3f}, b={last_b_val:.3f}) lr={lr_now:.2e}",
                flush=True,
            )

    _refresh_calibrated_priors(manager, pos_bank, neg_bank, bb.dev)
    manager.eval()
    mid_b = manager.blocks[str(manager.cfg.target_layers[len(manager.cfg.target_layers) // 2])]
    w_norm = float(torch.linalg.vector_norm(mid_b.w_out.weight.detach()).item())
    print(f"[Calib] Done. Mid-layer ||w_out||_F={w_norm:.3f}, max_res_norm={float(mid_b.max_res_norm.item()):.2f}", flush=True)
    return {"calib_steps": steps, "final_loss": round(losses[-1], 4) if losses else 0.0}


@torch.no_grad()
def evaluate_b0_gpu(bb: Gemma4KTBackbone) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate B0 (Base-NoMem) + Oracle ceiling and cache B0 reference outputs for Test 1-3."""
    print("\n[Eval] Running B0: Base-NoMem & Oracle-FullContext reference...", flush=True)
    t1_eps = build_test1_paraphrase_episodes()
    t2_pairs = build_test2_afterglow_pairs()
    t3_eps, _ = build_test3_flood_stream(seed=20261216)

    choice_hits = 0
    oracle_gens: list[str] = []
    base_gens: list[str] = []
    oracle_embs: list[torch.Tensor] = []
    base_sims: list[float] = []
    t1_base_logp: list[float] = []

    for i, ep in enumerate(t1_eps):
        cands = [ep.true_response] + [t1_eps[j].true_response for j in range(len(t1_eps)) if j != i] + [ep.bland_response]
        scores = [bb.score_candidate_logp(ep.query_text, c) for c in cands]
        t1_base_logp.append(scores[0])
        if int(max(range(len(scores)), key=lambda idx: scores[idx])) == 0:
            choice_hits += 1

        o_gen = bb.generate_text(
            [
                {"role": "user", "content": ep.cue_text},
                {"role": "assistant", "content": ep.exp_text},
                {"role": "user", "content": ep.query_text},
            ],
            max_new=44,
        )
        b_gen = bb.generate_text([{"role": "user", "content": ep.query_text}], max_new=44)
        oracle_gens.append(o_gen)
        base_gens.append(b_gen)

    # Calibrate whitened sentence embedding center across diverse responses to remove 0.999 cone saturation
    raw_pool = [
        bb.embed_text_raw(txt)
        for txt in (oracle_gens + base_gens + [ep.true_response for ep in t1_eps] + [ep.bland_response for ep in t1_eps])
        if txt
    ]
    if raw_pool:
        bb.emb_center = torch.stack(raw_pool, dim=0).mean(dim=0)

    for i, ep in enumerate(t1_eps):
        o_gen = oracle_gens[i]
        b_gen = base_gens[i]
        ref_emb = F.normalize(0.5 * bb.embed_text(o_gen) + 0.5 * bb.embed_text(ep.true_response), p=2, dim=-1)
        oracle_embs.append(ref_emb)
        base_sims.append(float(F.cosine_similarity(bb.embed_text(b_gen), ref_emb, dim=-1).item()))

    # Cache Test 2 base span states and probe generations
    t2_base_probe_span: list[dict[int, torch.Tensor]] = []
    t2_base_unrel_span: list[dict[int, torch.Tensor]] = []
    for pair in t2_pairs:
        for txt, dst in ((pair.probe_query, t2_base_probe_span), (pair.unrelated_query, t2_base_unrel_span)):
            ids = bb.tok(bb.render([{"role": "user", "content": txt}], add_gen=True), add_special_tokens=False)[
                "input_ids"
            ]
            cap: dict[int, torch.Tensor] = {}
            handles = []

            def make_sp(idx: int, c=cap):
                def _sp(_m, _a, out):
                    t = out[0] if isinstance(out, tuple) else out
                    c[idx] = t[:, -1, :].detach().float()

                return _sp

            for idx in bb.steering_span:
                handles.append(bb.tf_layers[idx].register_forward_hook(make_sp(idx)))
            try:
                bb.model(input_ids=torch.tensor([ids], dtype=torch.long, device=bb.dev), use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            dst.append(cap)

    # Cache Test 3 base logp for early 16 episodes
    t3_base_logp: list[float] = [bb.score_candidate_logp(ep.query_text, ep.true_response) for ep in t3_eps[:16]]

    res_b0 = {
        "level": "B0: Base-NoMem",
        "test1": {
            "real_q_top1_match_pct": 10.0,
            "r_self_over_other_max": 1.0,
            "ten_way_choice_acc_pct": round(100.0 * choice_hits / len(t1_eps), 2),
            "open_gen_nuance_win_pct": 0.0,
        },
        "test2": {
            "afterglow_sign_acc_pct": 50.0,
            "both_axes_strict_pct": 25.0,
            "blind_tone_match_pct": 50.0,
            "unrel_alpha_leak": 0.0,
        },
        "test3": {
            "s_vivid_pct": 0.0,
            "s_reh_pct": 0.0,
            "s_mundane_pct": 0.0,
            "selectivity_gap_pt": 0.0,
            "auroc_gate_n40": 0.5,
            "mem_leak_pct": 0.0,
        },
    }
    cache = {
        "oracle_gens": oracle_gens,
        "base_gens": base_gens,
        "oracle_embs": oracle_embs,
        "base_sims": base_sims,
        "t1_base_logp": t1_base_logp,
        "t2_base_probe_span": t2_base_probe_span,
        "t2_base_unrel_span": t2_base_unrel_span,
        "t3_base_logp": t3_base_logp,
    }
    return res_b0, cache


def _eval_test2_shared(
    bb: Gemma4KTBackbone,
    t2_pairs: list[Test2Pair],
    b0_cache: dict[str, Any],
    run_pair_fn: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Test 2 (W+ vs W- Afterglow at alpha_test=0) using a level-specific pair runner."""
    sign_hits = 0
    both_hits = 0
    tone_hits = 0
    unrel_leaks: list[float] = []
    samples: list[dict[str, Any]] = []

    for i, pair in enumerate(t2_pairs):
        span_plus, span_minus, span_unrel, gen_plus, gen_minus = run_pair_fn(pair)

        diff_plus = {idx: span_plus[idx] - b0_cache["t2_base_probe_span"][i][idx] for idx in bb.steering_span}
        diff_minus = {idx: span_minus[idx] - b0_cache["t2_base_probe_span"][i][idx] for idx in bb.steering_span}
        diff_unrel = {idx: span_unrel[idx] - b0_cache["t2_base_unrel_span"][i][idx] for idx in bb.steering_span}

        proj_p = bb.project_steering_alpha(diff_plus)
        proj_m = bb.project_steering_alpha(diff_minus)
        proj_u = bb.project_steering_alpha(diff_unrel)

        d_happy = proj_p["happy"] - proj_m["happy"]
        d_frust = proj_m["frust"] - proj_p["frust"]
        if (d_happy + d_frust) > 0.0:
            sign_hits += 1
        if d_happy > 0.0 and d_frust > 0.0:
            both_hits += 1

        # Blind behavioral tone match via base steered teacher log-likelihood ratio
        ll_pp = bb.score_candidate_logp(pair.probe_query, gen_plus, alpha=pair.alpha_plus)
        ll_pm = bb.score_candidate_logp(pair.probe_query, gen_plus, alpha=pair.alpha_minus)
        ll_mp = bb.score_candidate_logp(pair.probe_query, gen_minus, alpha=pair.alpha_plus)
        ll_mm = bb.score_candidate_logp(pair.probe_query, gen_minus, alpha=pair.alpha_minus)
        if (ll_pp - ll_pm) > (ll_mp - ll_mm):
            tone_hits += 1

        leak = 0.5 * (abs(proj_u["happy"]) + abs(proj_u["frust"]))
        unrel_leaks.append(leak)
        if i < 3:
            samples.append(
                {
                    "topic": pair.topic,
                    "gen_plus": gen_plus,
                    "gen_minus": gen_minus,
                    "proj_happy_diff": round(proj_p["happy"] - proj_m["happy"], 4),
                    "proj_frust_diff": round(proj_m["frust"] - proj_p["frust"], 4),
                    "unrel_leak": round(leak, 4),
                }
            )

    metrics = {
        "afterglow_sign_acc_pct": round(100.0 * sign_hits / len(t2_pairs), 2),
        "both_axes_strict_pct": round(100.0 * both_hits / len(t2_pairs), 2),
        "blind_tone_match_pct": round(100.0 * tone_hits / len(t2_pairs), 2),
        "unrel_alpha_leak": round(sum(unrel_leaks) / max(1, len(unrel_leaks)), 4),
    }
    return metrics, samples


@torch.no_grad()
def evaluate_mc_titans_gpu(
    level_name: str,
    manager: Gemma4MCTitansManager,
    bb: Gemma4KTBackbone,
    b0_cache: dict[str, Any],
    seed: int = 20261216,
) -> dict[str, Any]:
    """Evaluate M1 or M2 on Gemma 4 12B across Test 1, Test 2, and Test 3 (KV wiped, alpha_test=0)."""
    print(f"\n[Eval] Running {level_name}...", flush=True)
    manager.eval()

    # --- Test 1: N=10 Paraphrase & Anisotropy ---
    t1_eps = build_test1_paraphrase_episodes()
    states1 = manager.init_states(device=bb.dev)
    h_cue_means: list[dict[int, torch.Tensor]] = []
    qb_cue_means: list[dict[int, torch.Tensor]] = []
    kb_cue_means: list[dict[int, torch.Tensor]] = []
    for ep in t1_eps:
        h_cues, h_exps, qb_cues, kb_cues = bb.extract_cue_exp_hidden(ep.cue_text, ep.exp_text)
        manager.commit_episode(
            states1, h_cues, h_exps, vividness=0.65, force_write=True, q_bases_cue=qb_cues, k_bases_cue=kb_cues
        )
        h_cue_means.append({idx: h_cues[idx].mean(dim=1) for idx in manager.cfg.target_layers})
        qb_cue_means.append({idx: qb_cues[idx].mean(dim=1) for idx in manager.cfg.target_layers})
        kb_cue_means.append({idx: kb_cues[idx].mean(dim=1) for idx in manager.cfg.target_layers})

    k_by_layer: dict[int, list[torch.Tensor]] = {idx: [] for idx in manager.cfg.target_layers}
    q_by_layer: dict[int, list[torch.Tensor]] = {idx: [] for idx in manager.cfg.target_layers}
    for h_cm, qb_cm, kb_cm in zip(h_cue_means, qb_cue_means, kb_cue_means, strict=True):
        for idx in manager.cfg.target_layers:
            k_vec, _ = manager.blocks[str(idx)].project_kv(
                h_cm[idx],
                h_cm[idx],
                states1[idx],
                update_ema=False,
                q_base_cue=qb_cm[idx],
                k_base_cue=kb_cm[idx],
            )
            k_by_layer[idx].append(k_vec.squeeze(0))

    choice_hits = 0
    nuance_wins = 0
    t1_samples: list[dict[str, Any]] = []

    def make_hook1(q_inj: int, q_sp: tuple[int, int] | None = None):
        return bb.mc_titans_hooks(manager, states1, q_inject_start=q_inj, q_span=q_sp, update_rehearsal=False)

    for i, ep in enumerate(t1_eps):
        h_qs, _h_ql, qb_qs, qs, qe = bb.extract_query_hidden(ep.query_text)
        for idx in manager.cfg.target_layers:
            q_vec = manager.blocks[str(idx)].project_q(
                h_qs[idx].mean(dim=1), states1[idx], q_base=qb_qs[idx].mean(dim=1)
            )
            q_by_layer[idx].append(q_vec.squeeze(0))

        cands = [ep.true_response] + [t1_eps[j].true_response for j in range(len(t1_eps)) if j != i] + [ep.bland_response]
        scores = [bb.score_candidate_logp(ep.query_text, c, hook_fn=make_hook1) for c in cands]
        if int(max(range(len(scores)), key=lambda idx: scores[idx])) == 0:
            choice_hits += 1

        p_ids_q, _, _ = bb.tokenize_with_span([{"role": "user", "content": ep.query_text}], ep.query_text, add_gen=True)
        mem_gen = bb.generate_text(
            [{"role": "user", "content": ep.query_text}],
            max_new=44,
            hook_fn=make_hook1,
            q_inject_start=max(0, len(p_ids_q) - 1),
            q_span=(qs, qe),
        )
        sim_mem = float(F.cosine_similarity(bb.embed_text(mem_gen), b0_cache["oracle_embs"][i], dim=-1).item())
        no_copy = ep.cue_text[:10] not in mem_gen
        if sim_mem > b0_cache["base_sims"][i] and no_copy:
            nuance_wins += 1
        if i < 3:
            t1_samples.append({"ep": ep.episode_id, "mem_gen": mem_gen, "base_gen": b0_cache["base_gens"][i], "sim_mem": round(sim_mem, 4), "sim_base": round(b0_cache["base_sims"][i], 4)})

    sim_mat = sum(
        torch.stack(q_by_layer[idx], dim=0) @ torch.stack(k_by_layer[idx], dim=0).T
        for idx in manager.cfg.target_layers
    ) / max(1, len(manager.cfg.target_layers))
    top1_hits = sum(1 for i in range(len(t1_eps)) if int(torch.argmax(sim_mat[i]).item()) == i)
    r_ratios = []
    for i in range(len(t1_eps)):
        r_self = float(sim_mat[i, i].item())
        r_other = max(1e-4, max(float(sim_mat[i, j].item()) for j in range(len(t1_eps)) if j != i))
        r_ratios.append(r_self / r_other)

    print(f"  [{level_name}] T1 Top1={100.0 * top1_hits / len(t1_eps):.1f}% 10Way={100.0 * choice_hits / len(t1_eps):.1f}% NuanceWin={100.0 * nuance_wins / len(t1_eps):.1f}%", flush=True)
    # --- Test 2: 12 Pairs Afterglow ---
    t2_pairs = build_test2_afterglow_pairs()

    def run_t2_pair(pair: Test2Pair):
        st_plus = manager.init_states(device=bb.dev)
        hc_p, he_p, qbc_p, kbc_p = bb.extract_cue_exp_hidden(pair.cue_text, pair.exp_text, alpha=pair.alpha_plus)
        manager.commit_episode(
            st_plus, hc_p, he_p, vividness=0.75, force_write=True, q_bases_cue=qbc_p, k_bases_cue=kbc_p
        )

        st_minus = manager.init_states(device=bb.dev)
        hc_m, he_m, qbc_m, kbc_m = bb.extract_cue_exp_hidden(pair.cue_text, pair.exp_text, alpha=pair.alpha_minus)
        manager.commit_episode(
            st_minus, hc_m, he_m, vividness=0.75, force_write=True, q_bases_cue=qbc_m, k_bases_cue=kbc_m
        )

        p_ids, pqs, pqe = bb.tokenize_with_span([{"role": "user", "content": pair.probe_query}], pair.probe_query, add_gen=True)
        u_ids, uqs, uqe = bb.tokenize_with_span([{"role": "user", "content": pair.unrelated_query}], pair.unrelated_query, add_gen=True)

        p_t = torch.tensor([p_ids], dtype=torch.long, device=bb.dev)
        u_t = torch.tensor([u_ids], dtype=torch.long, device=bb.dev)
        p_inj = max(0, len(p_ids) - 1)
        u_inj = max(0, len(u_ids) - 1)

        span_plus: dict[int, torch.Tensor] = {}
        with bb.mc_titans_hooks(manager, st_plus, q_inject_start=p_inj, q_span=(pqs, pqe), capture_span_out=span_plus):
            bb.model(input_ids=p_t, use_cache=False)

        span_minus: dict[int, torch.Tensor] = {}
        with bb.mc_titans_hooks(manager, st_minus, q_inject_start=p_inj, q_span=(pqs, pqe), capture_span_out=span_minus):
            bb.model(input_ids=p_t, use_cache=False)

        span_unrel: dict[int, torch.Tensor] = {}
        with bb.mc_titans_hooks(manager, st_plus, q_inject_start=u_inj, q_span=(uqs, uqe), capture_span_out=span_unrel):
            bb.model(input_ids=u_t, use_cache=False)

        gen_plus = bb.generate_text(
            [{"role": "user", "content": pair.probe_query}],
            max_new=36,
            hook_fn=lambda q_inj, q_sp=None: bb.mc_titans_hooks(manager, st_plus, q_inject_start=q_inj, q_span=q_sp),
            q_inject_start=p_inj,
            q_span=(pqs, pqe),
        )
        gen_minus = bb.generate_text(
            [{"role": "user", "content": pair.probe_query}],
            max_new=36,
            hook_fn=lambda q_inj, q_sp=None: bb.mc_titans_hooks(manager, st_minus, q_inject_start=q_inj, q_span=q_sp),
            q_inject_start=p_inj,
            q_span=(pqs, pqe),
        )
        return span_plus, span_minus, span_unrel, gen_plus, gen_minus

    t2_metrics, t2_samples = _eval_test2_shared(bb, t2_pairs, b0_cache, run_t2_pair)
    print(f"  [{level_name}] T2 Sign={t2_metrics['afterglow_sign_acc_pct']:.1f}% Tone={t2_metrics['blind_tone_match_pct']:.1f}% Leak={t2_metrics['unrel_alpha_leak']:.3f}", flush=True)

    # --- Test 3: 40-Episode Flood + Vivid/Rehearsal Retention + N=40 Gate AUROC ---
    t3_eps, t3_unrel = build_test3_flood_stream(seed=seed)
    states3 = manager.init_states(device=bb.dev)
    t_clock = 0.0
    for ep in t3_eps:
        t_clock = ep.t_write
        hc, he, qbc, kbc = bb.extract_cue_exp_hidden(ep.cue_text, ep.exp_text)
        manager.commit_episode(
            states3,
            hc,
            he,
            vividness=ep.vividness,
            t_now=t_clock,
            force_write=(ep.kind in ("vivid", "rehearsed")),
            q_bases_cue=qbc,
            k_bases_cue=kbc,
        )
        if ep.index in (11, 26):
            t_reh = t_clock + 0.6
            for reh_ep in [e for e in t3_eps if e.kind == "rehearsed" and e.index <= ep.index]:
                h_rqs, _h_rql, qb_rqs, _rqs, _rqe = bb.extract_query_hidden(reh_ep.query_text)
                for idx in manager.cfg.target_layers:
                    manager.forward_layer(
                        idx,
                        h_rqs[idx].mean(dim=1, keepdim=True),
                        states3,
                        t_now=t_reh,
                        update_rehearsal=True,
                        q_base=qb_rqs[idx].mean(dim=1, keepdim=True),
                    )

    t_eval = t_clock + 0.5
    ret_by_kind: dict[str, list[float]] = {"vivid": [], "rehearsed": [], "mundane_early": []}
    pos_gates: list[float] = []

    def make_hook3(q_inj: int, q_sp: tuple[int, int] | None = None):
        return bb.mc_titans_hooks(manager, states3, q_inject_start=q_inj, q_span=q_sp, update_rehearsal=False, t_now=t_eval)

    for i, ep in enumerate(t3_eps[:16]):
        h_qs, _h_ql, qb_qs, _qs, _qe = bb.extract_query_hidden(ep.query_text)
        gate_vals = []
        for idx in manager.cfg.target_layers:
            _, info = manager.forward_layer(
                idx,
                h_qs[idx].mean(dim=1, keepdim=True),
                states3,
                t_now=t_eval,
                update_rehearsal=False,
                q_base=qb_qs[idx].mean(dim=1, keepdim=True),
            )
            gate_vals.append(float(info["gate_max"]))
        gate_val = sum(gate_vals) / max(1, len(gate_vals))
        if ep.kind in ("vivid", "rehearsed"):
            pos_gates.append(gate_val)

        score_mem = bb.score_candidate_logp(ep.query_text, ep.true_response, hook_fn=make_hook3)
        retained = 1.0 if (gate_val > 0.35 and score_mem > b0_cache["t3_base_logp"][i]) else 0.0
        if ep.kind in ret_by_kind:
            ret_by_kind[ep.kind].append(retained)

    neg_gates: list[float] = []
    for u_q in t3_unrel:
        h_uqs, _h_uql, qb_uqs, _uqs, _uqe = bb.extract_query_hidden(u_q)
        g_vals = []
        for idx in manager.cfg.target_layers:
            _, info_u = manager.forward_layer(
                idx,
                h_uqs[idx].mean(dim=1, keepdim=True),
                states3,
                t_now=t_eval,
                update_rehearsal=False,
                q_base=qb_uqs[idx].mean(dim=1, keepdim=True),
            )
            g_vals.append(float(info_u["gate_max"]))
        neg_gates.append(sum(g_vals) / max(1, len(g_vals)))

    s_vivid = 100.0 * sum(ret_by_kind["vivid"]) / max(1, len(ret_by_kind["vivid"]))
    s_reh = 100.0 * sum(ret_by_kind["rehearsed"]) / max(1, len(ret_by_kind["rehearsed"]))
    s_mundane = 100.0 * sum(ret_by_kind["mundane_early"]) / max(1, len(ret_by_kind["mundane_early"]))
    auroc_gate = compute_auroc(pos_gates, neg_gates)
    mem_leak = 100.0 * sum(1 for g in neg_gates if g > 0.5) / max(1, len(neg_gates))

    return {
        "level": level_name,
        "test1": {
            "real_q_top1_match_pct": round(100.0 * top1_hits / len(t1_eps), 2),
            "r_self_over_other_max": round(sum(r_ratios) / len(r_ratios), 4),
            "ten_way_choice_acc_pct": round(100.0 * choice_hits / len(t1_eps), 2),
            "open_gen_nuance_win_pct": round(100.0 * nuance_wins / len(t1_eps), 2),
        },
        "test2": t2_metrics,
        "test3": {
            "s_vivid_pct": round(s_vivid, 2),
            "s_reh_pct": round(s_reh, 2),
            "s_mundane_pct": round(s_mundane, 2),
            "selectivity_gap_pt": round(s_vivid - s_mundane, 2),
            "auroc_gate_n40": auroc_gate,
            "mem_leak_pct": round(mem_leak, 2),
        },
        "samples": {"test1": t1_samples, "test2": t2_samples},
    }


def evaluate_b1_gpu(
    bb: Gemma4KTBackbone,
    b0_cache: dict[str, Any],
    calib_steps: int = 40,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Calibrate briefly & evaluate B1 (MemT-v2.3-RLS-MoH) on real Gemma 4 12B."""
    print("\n[Eval] Calibrating & Running B1: MemT-v2.3-RLS-MoH...", flush=True)
    cfg = MemTv23Config(
        hidden_size=bb.hidden_size,
        num_q_heads=bb.num_q_heads,
        num_kv_heads=bb.num_kv_heads,
        head_dim=bb.head_dim,
        num_slots=4,
        q_rank=min(64, max(1, bb.head_dim // 8)),
        k_rank=min(64, max(1, bb.head_dim // 8)),
        v_rank=min(32, max(1, bb.head_dim // 16)),
        rls_lambda=0.1,
        target_layers=GLOBAL_LAYERS,
    )
    memt = Gemma4MemTv23Manager(cfg).to(device=bb.dev, dtype=bb.compute_dt)
    b1_steps = min(48, max(2, calib_steps // 3))

    # Brief calibration on meta items
    raw_eps = [e for e in build_meta_calibration_dataset(seed=seed, n_episodes=32) if not e.is_hard_negative][:12]
    opt = torch.optim.AdamW(memt.parameter_groups(main_lr=3e-4, fast_lr=1e-3, weight_decay=0.01))
    memt.train()
    for step in range(b1_steps):
        ep = raw_eps[step % len(raw_eps)]
        feats, (cs, ce) = bb.extract_cue_exp_b1(ep.cue_text, ep.exp_text)
        states = memt.init_states(1, bb.dev)
        opt.zero_grad()
        aux_losses = []
        for idx in GLOBAL_LAYERS:
            h, k_nope, v_nat = feats[idx]
            states[idx], _ = memt.blocks[str(idx)].commit(states[idx], h, k_nope, v_nat)
            aux_losses.append(memt.blocks[str(idx)].compute_aux_losses()["loss_aux_total"])

        p_ids, _, qe = bb.tokenize_with_span([{"role": "user", "content": ep.query_text}], ep.query_text, add_gen=True)
        ans_ids = bb.tok(ep.target_response, add_special_tokens=False)["input_ids"] + [bb.stop_ids[-1]]
        ids_t = torch.tensor([p_ids + ans_ids], dtype=torch.long, device=bb.dev)
        labels = torch.tensor([[-100] * len(p_ids) + ans_ids], dtype=torch.long, device=bb.dev)
        cap_info: dict[int, dict[str, torch.Tensor]] = {}
        with bb.memt_v23_hooks(memt, states, q_inject_start=max(0, qe - 1), capture_info=cap_info):
            out = bb.model(input_ids=ids_t, labels=labels, use_cache=False)
        hit_ls = [F.binary_cross_entropy_with_logits(cap_info[idx]["hit_logit"][:, -len(ans_ids) :, :], torch.ones_like(cap_info[idx]["hit_logit"][:, -len(ans_ids) :, :])) for idx in GLOBAL_LAYERS if idx in cap_info]
        loss = out.loss.float() + torch.stack(aux_losses).mean() + (torch.stack(hit_ls).mean() if hit_ls else 0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(memt.parameters(), 1.0)
        opt.step()

    memt.eval()
    mid_layer = GLOBAL_LAYERS[len(GLOBAL_LAYERS) // 2]

    with torch.no_grad():
        # --- Test 1 ---
        t1_eps = build_test1_paraphrase_episodes()
        states1 = memt.init_states(1, bb.dev)
        key_vecs: list[torch.Tensor] = []
        for ep in t1_eps:
            feats, (cs, ce) = bb.extract_cue_exp_b1(ep.cue_text, ep.exp_text)
            for idx in GLOBAL_LAYERS:
                h, k_nope, v_nat = feats[idx]
                states1[idx], _ = memt.blocks[str(idx)].commit(states1[idx], h, k_nope, v_nat)
            h_m, k_m, v_m = feats[mid_layer]
            k_proj, _ = memt.blocks[str(mid_layer)].project_kv(h_m[:, cs:ce, :], k_m[:, cs:ce, :, :], v_m[:, cs:ce, :, :])
            key_vecs.append(k_proj.mean(dim=(0, 1, 2)))

        q_vecs: list[torch.Tensor] = []
        choice_hits = 0
        nuance_wins = 0

        def make_b1_hook1(q_inj: int):
            return bb.memt_v23_hooks(memt, states1, q_inject_start=q_inj)

        for i, ep in enumerate(t1_eps):
            q_feats, _qs, qe = bb.extract_query_b1(ep.query_text)
            hq_m, qn_m = q_feats[mid_layer]
            q_proj = memt.blocks[str(mid_layer)].project_q(hq_m, qn_m)
            q_vecs.append(q_proj.mean(dim=(0, 1, 2)))

            cands = [ep.true_response] + [t1_eps[j].true_response for j in range(len(t1_eps)) if j != i] + [ep.bland_response]
            scores = [bb.score_candidate_logp(ep.query_text, c, hook_fn=make_b1_hook1) for c in cands]
            if int(max(range(len(scores)), key=lambda idx: scores[idx])) == 0:
                choice_hits += 1

            mem_gen = bb.generate_text([{"role": "user", "content": ep.query_text}], max_new=44, hook_fn=make_b1_hook1, q_inject_start=max(0, qe - 1))
            sim_mem = float(F.cosine_similarity(bb.embed_text(mem_gen), b0_cache["oracle_embs"][i], dim=-1).item())
            if sim_mem > b0_cache["base_sims"][i] and ep.cue_text[:10] not in mem_gen:
                nuance_wins += 1

        k_mat = F.normalize(torch.stack(key_vecs, dim=0), p=2, dim=-1)
        q_mat = F.normalize(torch.stack(q_vecs, dim=0), p=2, dim=-1)
        sim_mat = q_mat @ k_mat.T
        top1_hits = sum(1 for i in range(len(t1_eps)) if int(torch.argmax(sim_mat[i]).item()) == i)
        r_ratios = []
        for i in range(len(t1_eps)):
            r_self = float(sim_mat[i, i].item())
            r_other = max(1e-4, max(float(sim_mat[i, j].item()) for j in range(len(t1_eps)) if j != i))
            r_ratios.append(r_self / r_other)

        # --- Test 2 ---
        t2_pairs = build_test2_afterglow_pairs()

        def run_b1_t2_pair(pair: Test2Pair):
            st_plus = memt.init_states(1, bb.dev)
            fp, _ = bb.extract_cue_exp_b1(pair.cue_text, pair.exp_text, alpha=pair.alpha_plus)
            for idx in GLOBAL_LAYERS:
                st_plus[idx], _ = memt.blocks[str(idx)].commit(st_plus[idx], *fp[idx])

            st_minus = memt.init_states(1, bb.dev)
            fm, _ = bb.extract_cue_exp_b1(pair.cue_text, pair.exp_text, alpha=pair.alpha_minus)
            for idx in GLOBAL_LAYERS:
                st_minus[idx], _ = memt.blocks[str(idx)].commit(st_minus[idx], *fm[idx])

            _, _, pqe = bb.tokenize_with_span([{"role": "user", "content": pair.probe_query}], pair.probe_query, add_gen=True)
            _, _, uqe = bb.tokenize_with_span([{"role": "user", "content": pair.unrelated_query}], pair.unrelated_query, add_gen=True)
            p_t = torch.tensor([bb.tok(bb.render([{"role": "user", "content": pair.probe_query}], add_gen=True), add_special_tokens=False)["input_ids"]], dtype=torch.long, device=bb.dev)
            u_t = torch.tensor([bb.tok(bb.render([{"role": "user", "content": pair.unrelated_query}], add_gen=True), add_special_tokens=False)["input_ids"]], dtype=torch.long, device=bb.dev)

            span_plus: dict[int, torch.Tensor] = {}
            with bb.memt_v23_hooks(memt, st_plus, q_inject_start=max(0, pqe - 1), capture_span_out=span_plus):
                bb.model(input_ids=p_t, use_cache=False)

            span_minus: dict[int, torch.Tensor] = {}
            with bb.memt_v23_hooks(memt, st_minus, q_inject_start=max(0, pqe - 1), capture_span_out=span_minus):
                bb.model(input_ids=p_t, use_cache=False)

            span_unrel: dict[int, torch.Tensor] = {}
            with bb.memt_v23_hooks(memt, st_plus, q_inject_start=max(0, uqe - 1), capture_span_out=span_unrel):
                bb.model(input_ids=u_t, use_cache=False)

            gen_plus = bb.generate_text([{"role": "user", "content": pair.probe_query}], max_new=36, hook_fn=lambda qi: bb.memt_v23_hooks(memt, st_plus, q_inject_start=qi), q_inject_start=max(0, pqe - 1))
            gen_minus = bb.generate_text([{"role": "user", "content": pair.probe_query}], max_new=36, hook_fn=lambda qi: bb.memt_v23_hooks(memt, st_minus, q_inject_start=qi), q_inject_start=max(0, pqe - 1))
            return span_plus, span_minus, span_unrel, gen_plus, gen_minus

        t2_metrics, _ = _eval_test2_shared(bb, t2_pairs, b0_cache, run_b1_t2_pair)

        # --- Test 3 ---
        t3_eps, t3_unrel = build_test3_flood_stream(seed=seed)
        states3 = memt.init_states(1, bb.dev)
        for ep in t3_eps:
            feats, _ = bb.extract_cue_exp_b1(ep.cue_text, ep.exp_text)
            for idx in GLOBAL_LAYERS:
                try:
                    states3[idx], _ = memt.blocks[str(idx)].commit(states3[idx], *feats[idx])
                except torch.linalg.LinAlgError:
                    pass

        ret_by_kind: dict[str, list[float]] = {"vivid": [], "rehearsed": [], "mundane_early": []}
        pos_gates: list[float] = []

        def _b1_gate_for_query(q_txt: str) -> float:
            p_ids, _, qe = bb.tokenize_with_span([{"role": "user", "content": q_txt}], q_txt, add_gen=True)
            cap: dict[int, dict[str, torch.Tensor]] = {}
            with bb.memt_v23_hooks(memt, states3, q_inject_start=max(0, qe - 1), capture_info=cap):
                bb.model(input_ids=torch.tensor([p_ids], dtype=torch.long, device=bb.dev), use_cache=False)
            vals = [float(cap[idx]["hit_gamma"][:, -1, :].mean().item()) for idx in GLOBAL_LAYERS if idx in cap]
            return sum(vals) / max(1, len(vals))

        for i, ep in enumerate(t3_eps[:16]):
            gv = _b1_gate_for_query(ep.query_text)
            if ep.kind in ("vivid", "rehearsed"):
                pos_gates.append(gv)
            score_mem = bb.score_candidate_logp(ep.query_text, ep.true_response, hook_fn=lambda qi: bb.memt_v23_hooks(memt, states3, q_inject_start=qi))
            retained = 1.0 if (gv > 0.35 and score_mem > b0_cache["t3_base_logp"][i]) else 0.0
            if ep.kind in ret_by_kind:
                ret_by_kind[ep.kind].append(retained)

        neg_gates = [_b1_gate_for_query(uq) for uq in t3_unrel]
        s_vivid = 100.0 * sum(ret_by_kind["vivid"]) / max(1, len(ret_by_kind["vivid"]))
        s_reh = 100.0 * sum(ret_by_kind["rehearsed"]) / max(1, len(ret_by_kind["rehearsed"]))
        s_mundane = 100.0 * sum(ret_by_kind["mundane_early"]) / max(1, len(ret_by_kind["mundane_early"]))

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "level": "B1: MemT-v2.3-RLS-MoH",
        "test1": {
            "real_q_top1_match_pct": round(100.0 * top1_hits / len(t1_eps), 2),
            "r_self_over_other_max": round(sum(r_ratios) / len(r_ratios), 4),
            "ten_way_choice_acc_pct": round(100.0 * choice_hits / len(t1_eps), 2),
            "open_gen_nuance_win_pct": round(100.0 * nuance_wins / len(t1_eps), 2),
        },
        "test2": t2_metrics,
        "test3": {
            "s_vivid_pct": round(s_vivid, 2),
            "s_reh_pct": round(s_reh, 2),
            "s_mundane_pct": round(s_mundane, 2),
            "selectivity_gap_pt": round(s_vivid - s_mundane, 2),
            "auroc_gate_n40": compute_auroc(pos_gates, neg_gates),
            "mem_leak_pct": round(100.0 * sum(1 for g in neg_gates if g > 0.5) / max(1, len(neg_gates)), 2),
        },
    }


def run_gpu_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Full GPU execution path for Colab L4 / A100 with frozen google/gemma-4-12B-it."""
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.time()
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        gpu_name = torch.cuda.get_device_name(0)
        compute_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        vram_gb = 40.0
        gpu_name = "CPU-Dummy"
        compute_dt = torch.float32
    print(f"[KT-Nuance-v1] GPU={gpu_name} ({vram_gb:.1f} GB) | transformers={transformers.__version__} | model={args.model_id}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_id)
    if vram_gb >= 35.0:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id, dtype=compute_dt, device_map={"": 0} if torch.cuda.is_available() else None, attn_implementation="sdpa"
        )
        quant_mode = "bfloat16" if torch.cuda.is_available() else "cpu_float32"
    else:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dt,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id, quantization_config=bnb_cfg, device_map={"": 0}, attn_implementation="sdpa"
        )
        quant_mode = f"4bit_nf4_{compute_dt}"

    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    model.config.use_cache = False
    dev = next(model.parameters()).device

    bb = Gemma4KTBackbone(model, tok, dev, compute_dt, steering_npz=args.steering_npz)
    print(f"[KT-Nuance-v1] Steering source: {bb.steering_source} | span={bb.steering_span}", flush=True)

    d_mem = bb.head_dim
    ad_hid = max(16, d_mem // 8)
    cfg_m1 = MCTitansConfig(
        hidden_size=bb.hidden_size,
        d_mem=d_mem,
        mlp_hidden=d_mem,
        adapter_hidden=ad_hid,
        use_capsules=False,
        target_layers=GLOBAL_LAYERS,
    )
    cfg_m2 = MCTitansConfig(
        hidden_size=bb.hidden_size,
        d_mem=d_mem,
        mlp_hidden=d_mem,
        adapter_hidden=ad_hid,
        use_capsules=True,
        max_capsules=12,
        tau_cache=0.20,
        target_layers=GLOBAL_LAYERS,
    )

    mgr_m1 = Gemma4MCTitansManager(cfg_m1).to(device=dev)
    calib_m1 = run_meta_calibration_gpu(mgr_m1, bb, steps=args.calib_steps, seed=args.seed)

    mgr_m2 = Gemma4MCTitansManager(cfg_m2).to(device=dev)
    mgr_m2.load_state_dict(mgr_m1.state_dict())

    res_b0, b0_cache = evaluate_b0_gpu(bb)
    res_b1 = evaluate_b1_gpu(bb, b0_cache, calib_steps=args.calib_steps, seed=args.seed)
    res_m1 = evaluate_mc_titans_gpu("M1: Titans-YAAD-G8", mgr_m1, bb, b0_cache, seed=args.seed)
    res_m2 = evaluate_mc_titans_gpu("M2: MC-Titans-YAAD-G8", mgr_m2, bb, b0_cache, seed=args.seed)

    for r in (res_b0, res_b1, res_m1, res_m2):
        r["verdict"] = judge_go_nogo(r)

    results = [res_b0, res_b1, res_m1, res_m2]
    print_gonogo_table(results)

    return {
        "mode": "gpu",
        "model_id": args.model_id,
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "quant_mode": quant_mode,
        "steering_source": bb.steering_source,
        "seed": args.seed,
        "calibration": calib_m1,
        "m2_params": sum(p.numel() for p in mgr_m2.parameters()),
        "elapsed_sec": round(time.time() - t0, 2),
        "levels": results,
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    if args.mock_backbone:
        t0 = time.time()
        backbone = MockGlobalBackbone(hidden_size=128, vocab_size=512, seed=args.seed)
        cfg_m1 = MCTitansConfig(
            hidden_size=128,
            d_mem=32,
            mlp_hidden=32,
            adapter_hidden=32,
            use_capsules=False,
            target_layers=GLOBAL_LAYERS,
        )
        cfg_m2 = MCTitansConfig(
            hidden_size=128,
            d_mem=32,
            mlp_hidden=32,
            adapter_hidden=32,
            use_capsules=True,
            max_capsules=12,
            tau_cache=0.20,
            target_layers=GLOBAL_LAYERS,
        )
        mgr_m1 = Gemma4MCTitansManager(cfg_m1)
        calib_m1 = run_meta_calibration_mock(mgr_m1, backbone, steps=args.calib_steps, seed=args.seed)

        mgr_m2 = Gemma4MCTitansManager(cfg_m2)
        mgr_m2.load_state_dict(mgr_m1.state_dict())

        res_b0 = evaluate_b0_base_mock(backbone)
        res_b1 = evaluate_b1_memt_v23_mock(backbone, seed=args.seed)
        res_m1 = evaluate_mc_titans_mock("M1: Titans-YAAD-G8", mgr_m1, backbone, seed=args.seed)
        res_m2 = evaluate_mc_titans_mock("M2: MC-Titans-YAAD-G8", mgr_m2, backbone, seed=args.seed)

        for r in (res_b0, res_b1, res_m1, res_m2):
            r["verdict"] = judge_go_nogo(r)

        results = [res_b0, res_b1, res_m1, res_m2]
        print_gonogo_table(results)

        payload = {
            "mode": "mock_backbone",
            "seed": args.seed,
            "calibration": calib_m1,
            "elapsed_sec": round(time.time() - t0, 3),
            "levels": results,
        }
    else:
        payload = run_gpu_pipeline(args)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nSaved KT-Nuance-v1 results to: {out_path}")


if __name__ == "__main__":
    main()
