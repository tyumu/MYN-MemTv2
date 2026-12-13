"""MYN MemTv2.2 Block for Gemma 4 12B Global 8 Full-Attention layers.

Targets the two exact root causes exposed by Kill Test 2 (MemTv2.1):
  1. Eliminates passive per-token global decay (`alpha = 1.0`, pure Delta-Rule):
     Previously `sigmoid(3.0) = 0.9526` per token decayed Fact #0 by `0.9526^200 = 0.00006`
     after just 10 facts. Pure Delta-Rule `S <- S + w_eff * (v - S k) k^T` preserves
     orthogonal facts indefinitely while still overwriting same-key facts cleanly.
  2. Breaks backbone Q/K anisotropy:
     Adds learnable de-centering biases (`k_center`, `q_center`) before L2-normalization
     and exposes normalized keys/queries for explicit key-orthogonalization (`L_ortho`)
     and query-key contrastive separation (`L_qk_sep`) during training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

GLOBAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)


@dataclass(frozen=True)
class MemTv22Config:
    hidden_size: int = 3840
    num_q_heads: int = 16
    num_kv_heads: int = 1
    head_dim: int = 512
    q_rank: int = 64
    k_rank: int = 64
    v_rank: int = 32
    target_layers: tuple[int, ...] = GLOBAL_LAYERS
    eps: float = 1e-12
    non_empty_eps: float = 1e-4

    @property
    def state_bytes_fp16(self) -> int:
        return len(self.target_layers) * self.num_kv_heads * self.head_dim * self.head_dim * 2


class Gemma4MemTv22Block(nn.Module):
    """Pure Delta-Rule MemTv2.2 block with de-centered Q/K and scale-invariant hit_gamma."""

    def __init__(self, cfg: MemTv22Config = MemTv22Config()):
        super().__init__()
        self.cfg = cfg
        h, q, g, d = cfg.hidden_size, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim

        # Low-rank deltas on top of pretrained backbone Q/K/V
        self.lora_q_A = nn.Linear(h, cfg.q_rank, bias=False)
        self.lora_q_B = nn.Linear(cfg.q_rank, q * d, bias=False)
        self.lora_k_A = nn.Linear(h, cfg.k_rank, bias=False)
        self.lora_k_B = nn.Linear(cfg.k_rank, g * d, bias=False)
        self.lora_v_A = nn.Linear(h, cfg.v_rank, bias=False)
        self.lora_v_B = nn.Linear(cfg.v_rank, g * d, bias=False)

        # Zero-init B matrices so Step 0 starts directly at pretrained backbone Q/K/V
        nn.init.zeros_(self.lora_q_B.weight)
        nn.init.zeros_(self.lora_k_B.weight)
        nn.init.zeros_(self.lora_v_B.weight)

        # Learnable de-centering biases to escape backbone Q/K anisotropic cone
        self.k_center = nn.Parameter(torch.zeros(1, 1, g, d))
        self.q_center = nn.Parameter(torch.zeros(1, 1, q, d))

        # Write gates per KV head G (pure Delta-Rule: alpha = 1.0, no passive per-token decay)
        self.proj_eta = nn.Linear(h, g, bias=True)
        self.proj_beta = nn.Linear(h, g, bias=True)
        nn.init.constant_(self.proj_eta.bias, -2.0)   # sharper write selectivity (~0.12 base)
        nn.init.constant_(self.proj_beta.bias, 1.0)   # strong delta write step (~0.73)

        # Query-conditioned mixing gate per Q head
        self.g_proj = nn.Linear(h, q, bias=True)
        nn.init.constant_(self.g_proj.bias, -1.0)

        # Scale-invariant state-aware abstention gate (hit_gamma) per Q head
        self.hit_w_snr = nn.Parameter(torch.full((q,), 1.5))
        self.hit_w_energy = nn.Parameter(torch.full((q,), 1.5))
        self.hit_w_cos = nn.Parameter(torch.full((q,), 1.5))
        self.hit_tau = nn.Parameter(torch.full((q,), 2.5))

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(
            batch_size,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            self.cfg.head_dim,
            device=device,
            dtype=dtype,
        )

    def project_k(self, h: torch.Tensor, k_nope: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = h.shape
        g, d = self.cfg.num_kv_heads, self.cfg.head_dim
        dk = self.lora_k_B(self.lora_k_A(h)).view(bsz, seq_len, g, d)
        return F.normalize((k_nope + dk).float() - self.k_center.float(), p=2, dim=-1, eps=self.cfg.eps)

    def project_q(self, h: torch.Tensor, q_nope: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = h.shape
        q_heads, d = self.cfg.num_q_heads, self.cfg.head_dim
        dq = self.lora_q_B(self.lora_q_A(h)).view(bsz, seq_len, q_heads, d)
        return F.normalize((q_nope + dq).float() - self.q_center.float(), p=2, dim=-1, eps=self.cfg.eps)

    def commit(
        self,
        h: torch.Tensor,
        k_nope: torch.Tensor,
        v_nat: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure Delta-Rule commit (`alpha=1.0`). Returns (new_state, eta_logits, k_unit [B,T,G,D])."""
        bsz, seq_len, _ = h.shape
        g, d = self.cfg.num_kv_heads, self.cfg.head_dim

        k = self.project_k(h, k_nope)  # [B, T, G, D] float32 unit-norm
        dv = self.lora_v_B(self.lora_v_A(h)).view(bsz, seq_len, g, d)
        v = (v_nat + dv).float()

        eta_logits = self.proj_eta(h)  # [B, T, G]
        eta = torch.sigmoid(eta_logits).float()
        beta = torch.sigmoid(self.proj_beta(h)).float()
        w_eff = eta * beta  # in (0, 1); contractive along k -> provably non-expansive!

        cur = state.float()
        for t in range(seq_len):
            kt = k[:, t]  # [B, G, D]
            vt = v[:, t]
            v_pred = torch.einsum("bgdk,bgk->bgd", cur, kt)
            delta = vt - v_pred
            upd = torch.einsum("bgd,bgk->bgdk", delta, kt)
            cur = cur + w_eff[:, t, :, None, None] * upd
        return cur.to(state.dtype), eta_logits, k

    def compute_readout_and_hit(
        self,
        h: torch.Tensor,
        q_nope: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (r_f32 [B,T,Q,D], hit_logit [B,T,Q,1], hit_gamma [B,T,Q,1], q_unit [B,T,Q,D])."""
        bsz, seq_len, _ = h.shape
        q_heads, g, d = self.cfg.num_q_heads, self.cfg.num_kv_heads, self.cfg.head_dim
        m = q_heads // g

        q = self.project_q(h, q_nope)  # [B, T, Q, D] float32 unit-norm
        q_grp = q.view(bsz, seq_len, g, m, d)

        state_f32 = state.float()
        r_f32 = torch.einsum("bgdk,btgmk->btgmd", state_f32, q_grp).reshape(bsz, seq_len, q_heads, d)

        r_sq = (r_f32 ** 2).sum(dim=-1, keepdim=True)  # [B, T, Q, 1]
        s_frob_sq = (state_f32 ** 2).sum(dim=(-2, -1))  # [B, G]
        non_empty = s_frob_sq / (s_frob_sq + self.cfg.non_empty_eps)
        noise_floor = s_frob_sq / float(d)

        s_frob_sq_q = s_frob_sq.repeat_interleave(m, dim=-1)[:, None, :, None]
        non_empty_q = non_empty.repeat_interleave(m, dim=-1)[:, None, :, None]
        noise_floor_q = noise_floor.repeat_interleave(m, dim=-1)[:, None, :, None]

        snr = r_sq / (noise_floor_q + self.cfg.non_empty_eps)
        log_snr = torch.log1p(snr)
        r_norm = torch.sqrt(r_sq + 1e-8)
        raw_energy = r_norm / math.sqrt(float(d))
        cos_frob = r_norm / (torch.sqrt(s_frob_sq_q + 1e-8) + 1e-4)

        hit_logit = (
            self.hit_w_snr.float().view(1, 1, q_heads, 1) * log_snr
            + self.hit_w_energy.float().view(1, 1, q_heads, 1) * raw_energy
            + self.hit_w_cos.float().view(1, 1, q_heads, 1) * cos_frob
            - self.hit_tau.float().view(1, 1, q_heads, 1)
        )
        hit_gamma = torch.sigmoid(hit_logit) * non_empty_q
        return r_f32, hit_logit, hit_gamma, q

    def read_and_mix(
        self,
        h: torch.Tensor,
        q_nope: torch.Tensor,
        attn_pre_o: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mixed [B,T,Q*D], hit_logit [B,T,Q,1], lam_eff [B,T,Q,1], q_unit [B,T,Q,D])."""
        bsz, seq_len, _ = h.shape
        q_heads, d = self.cfg.num_q_heads, self.cfg.head_dim

        r_f32, hit_logit, hit_gamma, q_unit = self.compute_readout_and_hit(h, q_nope, state)
        lam = torch.sigmoid(self.g_proj(h).float()).unsqueeze(-1)
        lam_eff = lam * hit_gamma

        base = attn_pre_o.view(bsz, seq_len, q_heads, d)
        mixed = (1.0 - lam_eff.to(attn_pre_o.dtype)) * base + lam_eff.to(attn_pre_o.dtype) * r_f32.to(attn_pre_o.dtype)
        return mixed.reshape(bsz, seq_len, q_heads * d), hit_logit, lam_eff, q_unit


class Gemma4MemTv22Manager(nn.Module):
    def __init__(self, cfg: MemTv22Config = MemTv22Config()):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleDict({str(idx): Gemma4MemTv22Block(cfg) for idx in cfg.target_layers})

    def init_states(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> dict[int, torch.Tensor]:
        return {idx: self.blocks[str(idx)].init_state(batch_size, device, dtype) for idx in self.cfg.target_layers}

    @staticmethod
    def save_states(states: dict[int, torch.Tensor], path: str) -> None:
        torch.save({str(k): v.detach().to(torch.float16).cpu() for k, v in states.items()}, path)

    @staticmethod
    def load_states(path: str, device: torch.device, dtype: torch.dtype) -> dict[int, torch.Tensor]:
        raw = torch.load(path, map_location="cpu", weights_only=True)
        return {int(k): v.to(device=device, dtype=dtype) for k, v in raw.items()}
