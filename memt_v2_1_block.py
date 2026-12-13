"""MYN MemTv2.1 Block for Gemma 4 12B Global 8 Full-Attention layers.

Adds scale-invariant state-aware abstention gate (`hit_gamma`) on top of MemTv2:
  - Exact zero leakage when state S == 0 (`non_empty = ||S||_F^2 / (||S||_F^2 + eps)`).
  - Combines three complementary state-readout signals per Q-head:
      1. log_snr    = log1p(||r||^2 / (||S||_F^2 / D + eps))  (scale-invariant for N=1..200)
      2. raw_energy = ||r|| / sqrt(D)                         (separates weak partial overlap)
      3. cos_frob   = ||r|| / (||S||_F + eps)                 (exact |k^T q| at N=1)
  - Total state size remains unchanged: 4.0 MiB fp16 across the 8 Global layers.
  - Adds only 64 learnable parameters per layer (512 total across all 8 layers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

GLOBAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)


@dataclass(frozen=True)
class MemTv21Config:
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


class Gemma4MemTv21Block(nn.Module):
    """Backbone-aligned MemTv2.1 block with scale-invariant hit_gamma abstention gate."""

    def __init__(self, cfg: MemTv21Config = MemTv21Config()):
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

        # Scalar write/forget gates per KV head G
        self.proj_eta = nn.Linear(h, g, bias=True)
        self.proj_beta = nn.Linear(h, g, bias=True)
        self.proj_alpha = nn.Linear(h, g, bias=True)
        nn.init.constant_(self.proj_eta.bias, -1.5)
        nn.init.constant_(self.proj_beta.bias, 0.0)
        nn.init.constant_(self.proj_alpha.bias, 3.0)

        # Query-conditioned mixing gate per Q head
        self.g_proj = nn.Linear(h, q, bias=True)
        nn.init.constant_(self.g_proj.bias, -1.0)

        # Scale-invariant state-aware abstention gate (hit_gamma) per Q head
        self.hit_w_snr = nn.Parameter(torch.full((q,), 1.0))
        self.hit_w_energy = nn.Parameter(torch.full((q,), 1.5))
        self.hit_w_cos = nn.Parameter(torch.full((q,), 1.0))
        self.hit_tau = nn.Parameter(torch.full((q,), 2.0))

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(
            batch_size,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            self.cfg.head_dim,
            device=device,
            dtype=dtype,
        )

    def commit(
        self,
        h: torch.Tensor,
        k_nope: torch.Tensor,
        v_nat: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Commit context tokens [B, T, H] using backbone k_nope/v_nat [B, T, G, D]."""
        bsz, seq_len, _ = h.shape
        g, d = self.cfg.num_kv_heads, self.cfg.head_dim

        dk = self.lora_k_B(self.lora_k_A(h)).view(bsz, seq_len, g, d)
        dv = self.lora_v_B(self.lora_v_A(h)).view(bsz, seq_len, g, d)
        k = F.normalize((k_nope + dk).float(), p=2, dim=-1, eps=self.cfg.eps)
        v = (v_nat + dv).float()

        eta_logits = self.proj_eta(h)  # [B, T, G]
        eta = torch.sigmoid(eta_logits).float()
        beta = torch.sigmoid(self.proj_beta(h)).float()
        alpha = torch.sigmoid(self.proj_alpha(h)).float()
        w_eff = eta * beta

        cur = state.float()
        for t in range(seq_len):
            kt = k[:, t]  # [B, G, D]
            vt = v[:, t]
            v_pred = torch.einsum("bgdk,bgk->bgd", cur, kt)
            delta = vt - v_pred
            upd = torch.einsum("bgd,bgk->bgdk", delta, kt)
            cur = alpha[:, t, :, None, None] * cur + w_eff[:, t, :, None, None] * upd
        return cur.to(state.dtype), eta_logits

    def compute_readout_and_hit(
        self,
        h: torch.Tensor,
        q_nope: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (r_f32 [B,T,Q,D], hit_logit [B,T,Q,1], hit_gamma [B,T,Q,1])."""
        bsz, seq_len, _ = h.shape
        q_heads, g, d = self.cfg.num_q_heads, self.cfg.num_kv_heads, self.cfg.head_dim
        m = q_heads // g

        dq = self.lora_q_B(self.lora_q_A(h)).view(bsz, seq_len, q_heads, d)
        q = F.normalize((q_nope + dq).float(), p=2, dim=-1, eps=self.cfg.eps)
        q_grp = q.view(bsz, seq_len, g, m, d)

        state_f32 = state.float()
        r_f32 = torch.einsum("bgdk,btgmk->btgmd", state_f32, q_grp).reshape(bsz, seq_len, q_heads, d)

        # State energy statistics per KV head -> broadcast to Q heads
        r_sq = (r_f32 ** 2).sum(dim=-1, keepdim=True)  # [B, T, Q, 1]
        s_frob_sq = (state_f32 ** 2).sum(dim=(-2, -1))  # [B, G]
        non_empty = s_frob_sq / (s_frob_sq + self.cfg.non_empty_eps)  # exact 0 when S==0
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
        return r_f32, hit_logit, hit_gamma

    def read_and_mix(
        self,
        h: torch.Tensor,
        q_nope: torch.Tensor,
        attn_pre_o: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read memory, apply hit_gamma abstention gate, and mix into attn_pre_o before o_proj.

        Returns (mixed [B,T,Q*D], hit_logit [B,T,Q,1], lam_eff [B,T,Q,1]).
        """
        bsz, seq_len, _ = h.shape
        q_heads, d = self.cfg.num_q_heads, self.cfg.head_dim

        r_f32, hit_logit, hit_gamma = self.compute_readout_and_hit(h, q_nope, state)
        lam = torch.sigmoid(self.g_proj(h).float()).unsqueeze(-1)  # [B, T, Q, 1]
        lam_eff = lam * hit_gamma  # [B, T, Q, 1]

        base = attn_pre_o.view(bsz, seq_len, q_heads, d)
        lam_cast = lam_eff.to(attn_pre_o.dtype)
        r_cast = r_f32.to(attn_pre_o.dtype)
        mixed = (1.0 - lam_cast) * base + lam_cast * r_cast
        return mixed.reshape(bsz, seq_len, q_heads * d), hit_logit, lam_eff


class Gemma4MemTv21Manager(nn.Module):
    def __init__(self, cfg: MemTv21Config = MemTv21Config()):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleDict({str(idx): Gemma4MemTv21Block(cfg) for idx in cfg.target_layers})

    def init_states(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> dict[int, torch.Tensor]:
        return {idx: self.blocks[str(idx)].init_state(batch_size, device, dtype) for idx in self.cfg.target_layers}

    @staticmethod
    def save_states(states: dict[int, torch.Tensor], path: str) -> None:
        torch.save({str(k): v.detach().to(torch.float16).cpu() for k, v in states.items()}, path)

    @staticmethod
    def load_states(path: str, device: torch.device, dtype: torch.dtype) -> dict[int, torch.Tensor]:
        raw = torch.load(path, map_location="cpu", weights_only=True)
        return {int(k): v.to(device=device, dtype=dtype) for k, v in raw.items()}
