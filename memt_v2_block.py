"""MYN MemTv2 Block for Gemma 4 12B Global 8 Full-Attention layers.

Aligned with kabedayo's verified MemTv2Block architecture:
  - Reuses frozen backbone's pretrained Q_nope, K_nope, V_nat and o_proj!
  - Adds small LoRA deltas (lora_q, lora_k, lora_v) on top of backbone Q/K/V.
  - Mixes memory readout `r = S^T q` BEFORE backbone `o_proj` via per-head gate `lam`,
    with nonzero initial gate (~0.18) so gradients flow cleanly from Step 1!
  - Gemma 4 12B Global 8 layers: G=1 KV head, Q=16 query heads, D=512 head_dim, k_eq_v=True.
    -> Total params across 8 layers: ~10.1M | Total state S (fp16): 4.0 MiB!
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

GLOBAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)


@dataclass(frozen=True)
class MemTv2Config:
    hidden_size: int = 3840
    num_q_heads: int = 16
    num_kv_heads: int = 1
    head_dim: int = 512
    q_rank: int = 64
    k_rank: int = 64
    v_rank: int = 32
    target_layers: tuple[int, ...] = GLOBAL_LAYERS
    eps: float = 1e-12

    @property
    def state_bytes_fp16(self) -> int:
        return len(self.target_layers) * self.num_kv_heads * self.head_dim * self.head_dim * 2


class Gemma4MemTv2Block(nn.Module):
    """Backbone-aligned MemTv2Block for one Gemma 4 12B Global Full-Attention layer."""

    def __init__(self, cfg: MemTv2Config = MemTv2Config()):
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

        # Zero-init B matrices so Step 0 starts directly at pretrained backbone Q/K/V!
        nn.init.zeros_(self.lora_q_B.weight)
        nn.init.zeros_(self.lora_k_B.weight)
        nn.init.zeros_(self.lora_v_B.weight)

        # Scalar gates per KV head G
        self.proj_eta = nn.Linear(h, g, bias=True)    # write gate (supervised by value_spans)
        self.proj_beta = nn.Linear(h, g, bias=True)   # delta step
        self.proj_alpha = nn.Linear(h, g, bias=True)  # forget gate
        nn.init.constant_(self.proj_eta.bias, -1.5)
        nn.init.constant_(self.proj_beta.bias, 0.0)
        nn.init.constant_(self.proj_alpha.bias, 3.0)

        # Mixing gate per Q head Q (initialized to bias=-1.5 -> sigmoid ~0.18 so gradients flow immediately!)
        self.g_proj = nn.Linear(h, q, bias=True)
        nn.init.constant_(self.g_proj.bias, -1.5)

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
        w_eff = eta * beta  # effective write strength

        cur = state.float()
        for t in range(seq_len):
            kt = k[:, t]  # [B, G, D]
            vt = v[:, t]
            v_pred = torch.einsum("bgdk,bgk->bgd", cur, kt)
            delta = vt - v_pred
            upd = torch.einsum("bgd,bgk->bgdk", delta, kt)
            cur = alpha[:, t, :, None, None] * cur + w_eff[:, t, :, None, None] * upd
        return cur.to(state.dtype), eta_logits

    def read_and_mix(
        self,
        h: torch.Tensor,
        q_nope: torch.Tensor,
        attn_pre_o: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        """Read memory via backbone q_nope + lora_q, mix into attn_pre_o [B, T, Q*D] before o_proj."""
        bsz, seq_len, _ = h.shape
        q_heads, g, d = self.cfg.num_q_heads, self.cfg.num_kv_heads, self.cfg.head_dim
        m = q_heads // g

        dq = self.lora_q_B(self.lora_q_A(h)).view(bsz, seq_len, q_heads, d)
        q = F.normalize((q_nope + dq).float(), p=2, dim=-1, eps=self.cfg.eps)
        q_grp = q.view(bsz, seq_len, g, m, d)
        # r[b, t, g, m, d] = sum_k S[b, g, d, k] * q[b, t, g, m, k]
        r = torch.einsum("bgdk,btgmk->btgmd", state.float(), q_grp).reshape(bsz, seq_len, q_heads, d)
        r = r.to(attn_pre_o.dtype)

        lam = torch.sigmoid(self.g_proj(h)).unsqueeze(-1)  # [B, T, Q, 1]
        base = attn_pre_o.view(bsz, seq_len, q_heads, d)
        mixed = (1.0 - lam) * base + lam * r
        return mixed.reshape(bsz, seq_len, q_heads * d)


class Gemma4MemTv2Manager(nn.Module):
    def __init__(self, cfg: MemTv2Config = MemTv2Config()):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleDict({str(idx): Gemma4MemTv2Block(cfg) for idx in cfg.target_layers})

    def init_states(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> dict[int, torch.Tensor]:
        return {idx: self.blocks[str(idx)].init_state(batch_size, device, dtype) for idx in self.cfg.target_layers}

    @staticmethod
    def save_states(states: dict[int, torch.Tensor], path: str) -> None:
        torch.save({str(k): v.detach().to(torch.float16).cpu() for k, v in states.items()}, path)

    @staticmethod
    def load_states(path: str, device: torch.device, dtype: torch.dtype) -> dict[int, torch.Tensor]:
        raw = torch.load(path, map_location="cpu", weights_only=True)
        return {int(k): v.to(device=device, dtype=dtype) for k, v in raw.items()}
