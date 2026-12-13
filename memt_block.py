"""MYN Native Memory Block (MemT) for Gemma 4 12B Global 8 Full-Attention layers.

Target layers verified by Step 1 Layer Check (20/20 = 100% long-range recall):
  GLOBAL_LAYERS = [5, 11, 17, 23, 29, 35, 41, 47]

Provides:
  1. Pure-NumPy reference (`MemTMathReference`) for CPU unit testing on CT 165.
  2. PyTorch `Gemma4NativeMemoryBlock` & `Gemma4MemTManager` for Colab distillation
     and ExLlamaV3 (`myn_server.py`) runtime hooks + disk state persistence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GLOBAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)


@dataclass(frozen=True)
class MemTConfig:
    hidden_size: int = 3840
    num_channels: int = 8  # H
    mem_dim: int = 256  # d_k = d_v
    target_layers: tuple[int, ...] = GLOBAL_LAYERS
    eps: float = 1e-6

    @property
    def state_bytes_fp16(self) -> int:
        return len(self.target_layers) * self.num_channels * self.mem_dim * self.mem_dim * 2


class MemTMathReference:
    """Pure-NumPy SGDN-2 / Delta-Rule state update & gated readout reference."""

    def __init__(self, num_channels: int = 4, mem_dim: int = 16, eps: float = 1e-6):
        self.h = num_channels
        self.d = mem_dim
        self.eps = eps

    def init_state(self) -> np.ndarray:
        return np.zeros((self.h, self.d, self.d), dtype=np.float32)

    def _l2_norm(self, x: np.ndarray) -> np.ndarray:
        return x / (np.linalg.norm(x, axis=-1, keepdims=True) + self.eps)

    def commit_step(
        self,
        state: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
        write_gate: np.ndarray,
        forget_gate: np.ndarray,
    ) -> np.ndarray:
        """Single-token delta-rule update: S_t = alpha * S_{t-1} + beta * (v - S^T k) k^T."""
        k_hat = self._l2_norm(k)  # [H, D]
        # Predicted value from current memory: [H, D]
        v_pred = np.einsum("hdk,hk->hd", state, k_hat)
        delta = v - v_pred  # [H, D]
        update = np.einsum("hd,hk->hdk", delta, k_hat)
        alpha = forget_gate[:, None, None]
        beta = write_gate[:, None, None]
        return alpha * state + beta * update

    def read_step(self, state: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Readout r = S^T q_hat."""
        q_hat = self._l2_norm(q)  # [H, D]
        return np.einsum("hdk,hk->hd", state, q_hat)


try:
    import torch
    from torch import nn

    class Gemma4NativeMemoryBlock(nn.Module):
        """Trainable Hyper Memory Block + dynamic Local Memory State S for one Global layer."""

        def __init__(self, cfg: MemTConfig = MemTConfig()):
            super().__init__()
            self.cfg = cfg
            h, d, dim = cfg.num_channels, cfg.mem_dim, cfg.hidden_size
            self.q_proj = nn.Linear(dim, h * d, bias=False)
            self.k_proj = nn.Linear(dim, h * d, bias=False)
            self.v_proj = nn.Linear(dim, h * d, bias=False)
            self.write_gate = nn.Linear(dim, h, bias=True)
            self.forget_gate = nn.Linear(dim, h, bias=True)
            self.out_gate = nn.Linear(dim, h, bias=True)
            self.o_proj = nn.Linear(h * d, dim, bias=False)
            self.read_norm = nn.RMSNorm(d, eps=cfg.eps)
            # Zero-init output projection & bias forget gate high so initial behavior matches frozen base
            nn.init.zeros_(self.o_proj.weight)
            nn.init.constant_(self.forget_gate.bias, 3.0)
            nn.init.constant_(self.write_gate.bias, -2.0)

        def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(
                batch_size,
                self.cfg.num_channels,
                self.cfg.mem_dim,
                self.cfg.mem_dim,
                device=device,
                dtype=dtype,
            )

        def commit(
            self,
            hidden_states: torch.Tensor,
            state: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Token-level delta-rule write over sequence [B, T, hidden]. Returns (new_state, write_logits)."""
            bsz, seq_len, _ = hidden_states.shape
            h, d = self.cfg.num_channels, self.cfg.mem_dim
            k = self.k_proj(hidden_states).view(bsz, seq_len, h, d)
            k = k / (k.norm(dim=-1, keepdim=True) + self.cfg.eps)
            v = self.v_proj(hidden_states).view(bsz, seq_len, h, d)
            w_logits = self.write_gate(hidden_states)  # [B, T, H]
            beta = torch.sigmoid(w_logits)
            alpha = torch.sigmoid(self.forget_gate(hidden_states))

            cur = state.float()
            for t in range(seq_len):
                kt = k[:, t].float()  # [B, H, D]
                vt = v[:, t].float()
                v_pred = torch.einsum("bhdk,bhk->bhd", cur, kt)
                delta = vt - v_pred
                upd = torch.einsum("bhd,bhk->bhdk", delta, kt)
                cur = alpha[:, t, :, None, None].float() * cur + beta[:, t, :, None, None].float() * upd
            return cur.to(state.dtype), w_logits

        def read(self, hidden_states: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
            """Gated memory readout [B, T, hidden] to add to backbone attention output."""
            bsz, seq_len, _ = hidden_states.shape
            h, d = self.cfg.num_channels, self.cfg.mem_dim
            q = self.q_proj(hidden_states).view(bsz, seq_len, h, d)
            q = q / (q.norm(dim=-1, keepdim=True) + self.cfg.eps)
            r = torch.einsum("bhdk,bthk->bthd", state.float(), q.float()).to(hidden_states.dtype)
            gate = torch.sigmoid(self.out_gate(hidden_states)).unsqueeze(-1)
            r = (self.read_norm(r) * gate).reshape(bsz, seq_len, h * d)
            return self.o_proj(r)

    class Gemma4MemTManager(nn.Module):
        """Manages the 8 Global-layer Native Memory Blocks and persistent state file."""

        def __init__(self, cfg: MemTConfig = MemTConfig()):
            super().__init__()
            self.cfg = cfg
            self.blocks = nn.ModuleDict({
                str(idx): Gemma4NativeMemoryBlock(cfg) for idx in cfg.target_layers
            })

        def init_states(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> dict[int, torch.Tensor]:
            return {
                idx: self.blocks[str(idx)].init_state(batch_size, device, dtype)
                for idx in self.cfg.target_layers
            }

        @staticmethod
        def save_states(states: dict[int, torch.Tensor], path: str) -> None:
            payload = {str(k): v.detach().to(torch.float16).cpu() for k, v in states.items()}
            torch.save(payload, path)

        @staticmethod
        def load_states(path: str, device: torch.device, dtype: torch.dtype) -> dict[int, torch.Tensor]:
            raw = torch.load(path, map_location="cpu", weights_only=True)
            return {int(k): v.to(device=device, dtype=dtype) for k, v in raw.items()}

except ImportError:
    pass
