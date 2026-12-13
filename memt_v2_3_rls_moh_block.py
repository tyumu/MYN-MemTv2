"""MYN MemTv2.3-RLS-MoH Block for frozen Gemma 4 12B Global 8 Full-Attention layers.

Implements the v2.3-RLS-MoH architecture:
  1. Exact Block-Woodbury Recursive Least Squares (RLS) in FP32 with inverse regularized
     key Gram matrix A_g = (lambda I + K_g^T W_g K_g)^{-1}, whitening the anisotropic
     backbone Q/K cone without manual k_center/q_center biases.
  2. Asymmetric Disjoint-Orthogonal LoRA (AsymmetricOrthoLoRA) expanding MQA H_kv=1
     into G virtual memory slots with exact initial cross-slot orthogonality B[i] B[j]^T = 0
     and breaking Gemma 4's attention_k_eq_v=True collinearity.
  3. Sparse Write Gate with Straight-Through Estimator (STE) hard-zero cutoff
     (Dead Gate fixed: full STE gradient flows even when w_soft < write_cut_thr at Step 0)
     plus eta_logits exposure for direct Write-Gate BCE supervision.
  4. Top-1 Write-Side Slot Router with DoF-balanced ALF (Auxiliary-Loss-Free) bias
     and calibrated Mahalanobis overwrite at inference.
  5. Cross-Head Readout across all Q heads and all G slots with Populated-Slot-Only
     6-feature hit_mlp abstention and G1 headwise sigmoid output gate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

GLOBAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)


@dataclass(frozen=True)
class MemTv23Config:
    hidden_size: int = 3840
    num_q_heads: int = 16
    num_kv_heads: int = 1
    head_dim: int = 512
    num_slots: int = 4  # G=1 for Step 1 ablation, G=4 for Step 2+ MoH
    q_rank: int = 64
    k_rank: int = 64  # G * k_rank <= head_dim for disjoint ortho slices
    v_rank: int = 32  # G * v_rank <= head_dim
    rls_lambda: float = 0.1
    rho_k: float = 1e-2
    rho_v: float = 2e-2
    write_bias_init: float = -2.0
    beta_bias_init: float = 1.0
    write_cut_thr: float = 0.05
    chunk_size: int = 64
    alf_gamma: float = 0.05
    dof_route_alpha: float = 2.0
    pop_dof_thr: float = 0.25
    edit_abs_thr: float = 0.88
    edit_gap_thr: float = 0.10
    edit_ridge: float = 0.02
    target_layers: tuple[int, ...] = GLOBAL_LAYERS
    eps: float = 1e-6

    @property
    def state_bytes_fp16(self) -> int:
        # Both S [G, D, D] and A [G, D, D] stored in fp16 per target layer
        return len(self.target_layers) * self.num_slots * 2 * self.head_dim * self.head_dim * 2


@dataclass
class MemTv23State:
    """Per-layer dynamic memory state for v2.3-RLS-MoH (maintained in FP32)."""

    S: torch.Tensor  # [B, G, D, D], float32 associative memory matrices
    A: torch.Tensor  # [B, G, D, D], float32 inverse regularized key Gram matrices
    dof: torch.Tensor  # [B, G], float32 effective DoF: D - lam * tr(A)

    def detach(self) -> MemTv23State:
        return MemTv23State(S=self.S.detach(), A=self.A.detach(), dof=self.dof.detach())

    def clone(self) -> MemTv23State:
        return MemTv23State(S=self.S.clone(), A=self.A.clone(), dof=self.dof.clone())

    def to(self, device: torch.device) -> MemTv23State:
        return MemTv23State(
            S=self.S.to(device=device, dtype=torch.float32),
            A=self.A.to(device=device, dtype=torch.float32),
            dof=self.dof.to(device=device, dtype=torch.float32),
        )


class AsymmetricOrthoLoRA(nn.Module):
    """Shared down-projection A [H_hid, r] + G mutually orthogonal up-projections B [G, r, D].

    Breaks MQA (H_kv=1) symmetry from Step 1 with exact cross-slot orthogonality B[i] B[j]^T = 0,
    while bounding Step-0 perturbation magnitude by rho.
    """

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_slots: int,
        rank: int,
        rho: float = 1e-2,
    ):
        super().__init__()
        if num_slots * rank > head_dim:
            raise ValueError(
                f"Disjoint ortho slices require G*r ({num_slots * rank}) <= D ({head_dim})"
            )
        self.num_slots = num_slots
        self.rank = rank
        self.head_dim = head_dim

        self.A = nn.Linear(hidden_size, rank, bias=False)
        self.B = nn.Parameter(torch.empty(num_slots, rank, head_dim))
        self.scale = nn.Parameter(torch.full((num_slots, 1, 1), float(rho)))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        with torch.no_grad():
            mat = torch.randn(self.head_dim, self.num_slots * self.rank)
            q_mat, _ = torch.linalg.qr(mat, mode="reduced")  # [D, G*r], orthonormal cols
            q_mat = q_mat.T.view(self.num_slots, self.rank, self.head_dim)  # [G, r, D]
            self.B.copy_(q_mat / math.sqrt(self.rank))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states: [B, T, H_hid] -> delta: [B, T, G, D]
        z = self.A(hidden_states)  # [B, T, r]
        delta = torch.einsum("btr,grd->btgd", z, self.B)  # [B, T, G, D]
        return delta * self.scale.view(1, 1, self.num_slots, 1)


class ReadoutRMSNorm(nn.Module):
    """Learnable-weight RMSNorm aligning memory readout to Gemma 4 v_nat scale."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class MemTv23RLSMoHBlock(nn.Module):
    """v2.3-RLS-MoH Block for frozen Gemma 4 12B Global Attention layers."""

    def __init__(self, cfg: MemTv23Config = MemTv23Config()):
        super().__init__()
        self.cfg = cfg
        self.hidden_size = cfg.hidden_size
        self.num_q_heads = cfg.num_q_heads
        self.head_dim = cfg.head_dim
        self.num_slots = cfg.num_slots
        self.rls_lambda = cfg.rls_lambda
        self.write_cut_thr = cfg.write_cut_thr
        self.chunk_size = cfg.chunk_size
        self.alf_gamma = cfg.alf_gamma
        self.dof_route_alpha = cfg.dof_route_alpha
        self.pop_dof_thr = cfg.pop_dof_thr
        self.edit_abs_thr = cfg.edit_abs_thr
        self.edit_gap_thr = cfg.edit_gap_thr
        self.edit_ridge = cfg.edit_ridge
        self.eps = cfg.eps

        # 1. Q projection LoRA (16 heads, zero-init B preserves pretrained Q at Step 0)
        self.q_lora_A = nn.Linear(cfg.hidden_size, cfg.q_rank, bias=False)
        self.q_lora_B = nn.Linear(cfg.q_rank, cfg.num_q_heads * cfg.head_dim, bias=False)
        nn.init.kaiming_uniform_(self.q_lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.q_lora_B.weight)

        # 2. K / V Asymmetric Disjoint-Ortho LoRA (expands H_kv=1 -> G & breaks k_eq_v)
        self.k_lora = AsymmetricOrthoLoRA(
            cfg.hidden_size, cfg.head_dim, cfg.num_slots, cfg.k_rank, rho=cfg.rho_k
        )
        self.v_lora = AsymmetricOrthoLoRA(
            cfg.hidden_size, cfg.head_dim, cfg.num_slots, cfg.v_rank, rho=cfg.rho_v
        )

        # 3. Sparse Write Gate (per-slot eta & beta)
        self.proj_eta = nn.Linear(cfg.hidden_size, cfg.num_slots, bias=True)
        self.proj_beta = nn.Linear(cfg.hidden_size, cfg.num_slots, bias=True)
        nn.init.zeros_(self.proj_eta.weight)
        nn.init.constant_(self.proj_eta.bias, cfg.write_bias_init)
        nn.init.zeros_(self.proj_beta.weight)
        nn.init.constant_(self.proj_beta.bias, cfg.beta_bias_init)

        # 4. Write-Side Slot Router + ALF non-gradient bias buffer
        self.write_router = nn.Linear(cfg.hidden_size, cfg.num_slots, bias=False)
        nn.init.normal_(self.write_router.weight, std=0.01)
        self.register_buffer("alf_bias", torch.zeros(cfg.num_slots, dtype=torch.float32))

        # 5. Cross-Head Readout Fusion & Populated-Slot Abstention MLP
        self.read_log_temp = nn.Parameter(
            torch.full((cfg.num_q_heads, 1), math.log(20.0))
        )
        self.hit_mlp = nn.Sequential(
            nn.Linear(6, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        nn.init.constant_(self.hit_mlp[-1].bias, -2.0)

        # 6. G1 Headwise Sigmoid Output Gate (input-dependent no-op)
        self.g_proj = nn.Linear(cfg.hidden_size, cfg.num_q_heads, bias=True)
        nn.init.zeros_(self.g_proj.weight)
        nn.init.constant_(self.g_proj.bias, -2.0)

        self.read_norm = ReadoutRMSNorm(cfg.head_dim)
        self._last_aux: dict[str, torch.Tensor] = {}

    def init_state(self, batch_size: int, device: torch.device) -> MemTv23State:
        g, d = self.num_slots, self.head_dim
        s_mat = torch.zeros(batch_size, g, d, d, device=device, dtype=torch.float32)
        eye = torch.eye(d, device=device, dtype=torch.float32) / self.rls_lambda
        a_mat = eye.view(1, 1, d, d).expand(batch_size, g, d, d).clone()
        dof = torch.zeros(batch_size, g, device=device, dtype=torch.float32)
        return MemTv23State(S=s_mat, A=a_mat, dof=dof)

    def project_q(
        self, hidden_states: torch.Tensor, q_nope: torch.Tensor
    ) -> torch.Tensor:
        """hidden_states: [B,T,H], q_nope: [B,T,Hq,D] -> unit-norm Q [B,T,Hq,D] fp32."""
        bsz, seq_len, _ = hidden_states.shape
        dq = self.q_lora_B(self.q_lora_A(hidden_states)).view(
            bsz, seq_len, self.num_q_heads, self.head_dim
        )
        q_base = F.normalize(q_nope.float(), p=2, dim=-1, eps=self.eps)
        return F.normalize(q_base + dq.float(), p=2, dim=-1, eps=self.eps)

    def project_kv(
        self,
        hidden_states: torch.Tensor,
        k_nope: torch.Tensor,
        v_nat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scale-invariant expansion of MQA k_nope, v_nat [B,T,1,D] -> K, V [B,T,G,D] fp32."""
        dk = self.k_lora(hidden_states).float()  # [B, T, G, D]
        dv = self.v_lora(hidden_states).float()  # [B, T, G, D]
        k_base = F.normalize(k_nope.float(), p=2, dim=-1, eps=self.eps)  # [B, T, 1, D]
        k = F.normalize(k_base + dk, p=2, dim=-1, eps=self.eps)

        # Scale dv relative to v_nat L2 norm (~sqrt(D) under Gemma 4 scaleless v_norm)
        v_scale = v_nat.float().norm(dim=-1, keepdim=True).clamp_min(1.0)
        v = v_nat.float() + dv * v_scale
        return k, v

    def _sparse_write_weights(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-token, per-slot sparse write strength w [B, T, G] with full STE (Dead Gate fixed)."""
        eta_logits = self.proj_eta(hidden_states).float()  # [B, T, G]
        eta = torch.sigmoid(eta_logits)
        beta = torch.sigmoid(self.proj_beta(hidden_states).float())
        w_soft = eta * beta  # [B, T, G]
        mask = (w_soft >= self.write_cut_thr).to(w_soft.dtype)
        w_hard = w_soft * mask
        # Full STE: forward == w_hard (exact 0 below threshold), backward == d/d(w_soft) == 1.0
        w_sparse = w_hard + (w_soft - w_soft.detach())
        return w_sparse, w_soft, eta_logits, eta, beta

    def _block_woodbury_update(
        self,
        S_g: torch.Tensor,  # [B, D, D] float32
        A_g: torch.Tensor,  # [B, D, D] float32
        K: torch.Tensor,  # [B, C, D] float32
        V: torch.Tensor,  # [B, C, D] float32
        w: torch.Tensor,  # [B, C]    float32 >= 0
        is_edit: torch.Tensor | None = None,  # [B] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact weighted Block-Woodbury RLS update in FP32.

        Uses FP32 Cholesky on M = I + W^{1/2} K A K^T W^{1/2} during inference / no-grad,
        and algebraically identical sqrt-free solve on (I + W K A K^T) when gradients w.r.t. w
        are required (preventing 1/(2*sqrt(0)) NaN and clamp_min(0) zero-subgradient at w=0).
        """
        bsz, chunk_len, _ = K.shape
        eye_c = torch.eye(chunk_len, device=K.device, dtype=torch.float32).unsqueeze(0)

        if torch.is_grad_enabled() and w.requires_grad:
            # w is already non-negative (product of sigmoids & binary mask); do not clamp_min(0)
            # here because clamp_min has zero subgradient at w == 0 (which would kill STE grads).
            Z = torch.bmm(A_g, K.transpose(1, 2))  # [B, D, C]
            P = torch.bmm(K, Z)  # [B, C, C] symmetric PSD
            P = 0.5 * (P + P.transpose(1, 2))
            M_ns = eye_c + w.unsqueeze(-1) * P + 1e-6 * eye_c  # eigenvalues >= 1
            rhs = w.unsqueeze(-1) * Z.transpose(1, 2)  # [B, C, D]
            X = torch.linalg.solve(M_ns, rhs)  # [B, C, D] = (I + W P)^{-1} W K A
            resid = V.transpose(1, 2) - torch.bmm(S_g, K.transpose(1, 2))  # [B, D, C]
            S_ins = S_g + torch.bmm(resid, X)
            A_ins = A_g - torch.bmm(Z, X)
            A_ins = 0.5 * (A_ins + A_ins.transpose(1, 2))
        else:
            w_pos = w.clamp_min(0.0)
            sqrt_w = torch.sqrt(w_pos).unsqueeze(-1)  # [B, C, 1]
            Kw = K * sqrt_w  # [B, C, D]
            Vw = V * sqrt_w  # [B, C, D]

            Z = torch.bmm(A_g, Kw.transpose(1, 2))  # [B, D, C]
            M = eye_c + torch.bmm(Kw, Z)  # [B, C, C], SPD with min_eig >= 1
            M = 0.5 * (M + M.transpose(1, 2)) + 1e-6 * eye_c
            L = torch.linalg.cholesky(M)
            G_gain = torch.cholesky_solve(Z.transpose(1, 2), L).transpose(1, 2)

            resid = Vw.transpose(1, 2) - torch.bmm(S_g, Kw.transpose(1, 2))
            S_ins = S_g + torch.bmm(resid, G_gain.transpose(1, 2))
            A_ins = A_g - torch.bmm(G_gain, Z.transpose(1, 2))
            A_ins = 0.5 * (A_ins + A_ins.transpose(1, 2))

        if is_edit is None or not torch.any(is_edit):
            return S_ins, A_ins

        # Calibrated Mahalanobis Overwrite for detected fact edits (inference path)
        active = (w.detach() > 1e-5).to(K.dtype).unsqueeze(-1)  # [B, C, 1]
        Ka = K * active
        Va = V * active
        Ze = torch.bmm(A_g, Ka.transpose(1, 2))
        Me = torch.bmm(Ka, Ze) + self.edit_ridge * eye_c
        Me = 0.5 * (Me + Me.transpose(1, 2))
        Le = torch.linalg.cholesky(Me)
        Ge = torch.cholesky_solve(Ze.transpose(1, 2), Le).transpose(1, 2)
        resid_e = Va.transpose(1, 2) - torch.bmm(S_g, Ka.transpose(1, 2))
        S_ed = S_g + torch.bmm(resid_e, Ge.transpose(1, 2))

        mask_b = is_edit.view(bsz, 1, 1)
        S_new = torch.where(mask_b, S_ed, S_ins)
        A_new = torch.where(mask_b, A_g, A_ins)
        return S_new, A_new

    def commit(
        self,
        state: MemTv23State,
        hidden_states: torch.Tensor,  # [B, T, H]
        k_nope: torch.Tensor,  # [B, T, 1, D]
        v_nat: torch.Tensor,  # [B, T, 1, D]
        token_mask: torch.Tensor | None = None,  # [B, T]
    ) -> tuple[MemTv23State, dict[str, torch.Tensor]]:
        """Turn-end commit with Top-1 Sparse Write Routing + Block-Woodbury RLS."""
        bsz, seq_len, _ = hidden_states.shape
        g, d = self.num_slots, self.head_dim
        K_all, V_all = self.project_kv(hidden_states, k_nope, v_nat)  # [B, T, G, D]
        w_sparse, w_soft, eta_logits, eta, beta = self._sparse_write_weights(hidden_states)  # [B, T, G]
        if token_mask is not None:
            tm = token_mask.unsqueeze(-1).float()
            w_sparse = w_sparse * tm
            w_soft = w_soft * tm

        salience = w_soft.mean(dim=-1, keepdim=True) + 1e-6  # [B, T, 1]
        h_turn = (hidden_states.float() * salience).sum(dim=1) / salience.sum(dim=1)
        raw_logits = self.write_router(h_turn.to(hidden_states.dtype)).float()
        probs = F.softmax(raw_logits, dim=-1)  # [B, G]

        is_edit = torch.zeros(bsz, dtype=torch.bool, device=hidden_states.device)

        if self.training:
            dof_norm = state.dof / float(d)
            sel_scores = (
                raw_logits
                + self.alf_bias.unsqueeze(0)
                - self.dof_route_alpha * dof_norm
            )
            slot_idx = sel_scores.argmax(dim=-1)  # [B]
            p_sel = probs.gather(1, slot_idx.unsqueeze(1)).squeeze(1)
            ste_route_scale = 1.0 + (p_sel - p_sel.detach())

            if g >= 2:
                with torch.no_grad():
                    counts = F.one_hot(slot_idx, num_classes=g).float().sum(dim=0)
                    self.alf_bias.add_(self.alf_gamma * torch.sign(counts.mean() - counts))
                    self.alf_bias.sub_(self.alf_bias.mean())
        else:
            slot_idx = torch.empty(bsz, dtype=torch.long, device=hidden_states.device)
            ste_route_scale = torch.ones(bsz, device=hidden_states.device)
            for b in range(bsz):
                dofs_b = state.dof[b]  # [G]
                wb = w_sparse[b]  # [T, G]
                if wb.sum() <= 1e-6 or dofs_b.min() < self.pop_dof_thr:
                    slot_idx[b] = dofs_b.argmin()
                else:
                    w_probe = torch.where(
                        wb.sum(dim=0, keepdim=True) > 1e-6, wb, w_soft[b]
                    )
                    kb_num = (K_all[b] * w_probe.unsqueeze(-1)).sum(dim=0)  # [G, D]
                    k_bar = F.normalize(kb_num, p=2, dim=-1, eps=self.eps)  # [G, D]
                    Ak = torch.einsum("gde,ge->gd", state.A[b], k_bar)  # [G, D]
                    levs = (1.0 - self.rls_lambda * (k_bar * Ak).sum(dim=-1)).clamp(0.0, 1.0)
                    adj_levs = levs - (dofs_b / float(d))
                    top2_vals, top2_idx = torch.topk(adj_levs, k=min(2, g))
                    gap = (
                        (top2_vals[0] - top2_vals[1])
                        if g >= 2
                        else torch.tensor(0.0, device=levs.device)
                    )
                    best_g = top2_idx[0]
                    if levs[best_g] > self.edit_abs_thr and gap > self.edit_gap_thr:
                        slot_idx[b] = best_g
                        is_edit[b] = True
                    else:
                        slot_idx[b] = dofs_b.argmin()

        idx_dd = slot_idx.view(bsz, 1, 1, 1).expand(bsz, 1, d, d)
        S_sel = state.S.gather(1, idx_dd).squeeze(1)  # [B, D, D]
        A_sel = state.A.gather(1, idx_dd).squeeze(1)  # [B, D, D]

        idx_td = slot_idx.view(bsz, 1, 1, 1).expand(bsz, seq_len, 1, d)
        K_sel = K_all.gather(2, idx_td).squeeze(2)  # [B, T, D]
        V_sel = V_all.gather(2, idx_td).squeeze(2)  # [B, T, D]
        w_sel = (
            w_sparse.gather(2, slot_idx.view(bsz, 1, 1).expand(bsz, seq_len, 1)).squeeze(2)
            * ste_route_scale.unsqueeze(1)
        )  # [B, T]

        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            S_sel, A_sel = self._block_woodbury_update(
                S_sel,
                A_sel,
                K_sel[:, start:end],
                V_sel[:, start:end],
                w_sel[:, start:end],
                is_edit=is_edit if not self.training else None,
            )

        S_new = state.S.scatter(1, idx_dd, S_sel.unsqueeze(1))
        A_new = state.A.scatter(1, idx_dd, A_sel.unsqueeze(1))
        tr_A = torch.diagonal(A_new, dim1=-2, dim2=-1).sum(dim=-1)
        dof_new = (float(d) - self.rls_lambda * tr_A).clamp(0.0, float(d))

        aux_info = {
            "router_logits": raw_logits,
            "router_probs": probs,
            "slot_idx": slot_idx,
            "eta_logits": eta_logits,
            "eta": eta,
            "beta": beta,
            "w_soft": w_soft,
            "w_sparse": w_sparse,
            "dof": dof_new,
            "is_edit": is_edit,
        }
        self._last_aux = aux_info
        return MemTv23State(S=S_new, A=A_new, dof=dof_new), aux_info

    def compute_readout_and_hit(
        self,
        state: MemTv23State,
        hidden_states: torch.Tensor,  # [B, T, H]
        q_nope: torch.Tensor,  # [B, T, Hq, D]
        attn_out: torch.Tensor,  # [B, T, Hq, D] pre-o_proj SDPA output
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Cross-Head Readout across ALL G slots + Leverage Margin Abstention + G1 Gate."""
        bsz, seq_len, hq, d = q_nope.shape
        g = self.num_slots
        Q = self.project_q(hidden_states, q_nope)  # [B, T, Hq, D] fp32

        pop_mask = state.dof > self.pop_dof_thr  # [B, G] bool
        has_any = pop_mask.any(dim=-1)  # [B] bool
        non_empty = has_any.view(bsz, 1, 1).to(Q.dtype)  # [B, 1, 1]

        # 1. Cross-Head Readout & Exact Ridge Leverage across ALL G slots
        R_all = torch.einsum("bgde,bthe->bthgd", state.S, Q)  # [B, T, Hq, G, D]
        Aq = torch.einsum("bgde,bthe->bthgd", state.A, Q)  # [B, T, Hq, G, D]
        qAq = (Q.unsqueeze(3) * Aq).sum(dim=-1)  # [B, T, Hq, G]
        lev = (1.0 - self.rls_lambda * qAq).clamp(0.0, 1.0)

        pop_4d = pop_mask.view(bsz, 1, 1, g)
        dof_frac = (state.dof / float(d)).view(bsz, 1, 1, g)
        excess_lev = lev - dof_frac  # [B, T, Hq, G]

        temp = self.read_log_temp.exp().clamp(1.0, 60.0).view(1, 1, hq, 1)
        route_logits = (excess_lev * temp).masked_fill(~pop_4d, -1e9)
        alpha = F.softmax(route_logits, dim=-1) * pop_4d.to(Q.dtype)

        r_fused = torch.einsum("bthg,bthgd->bthd", alpha, R_all)
        r_normed = self.read_norm(r_fused.to(attn_out.dtype))

        # 2. Populated-Slot-Only 6 Geometric Features (cancels shared cone)
        pop_cnt = pop_mask.sum(dim=-1, keepdim=True).clamp_min(1).view(bsz, 1, 1)
        lev_masked = lev.masked_fill(~pop_4d, -1e4)
        exc_masked = excess_lev.masked_fill(~pop_4d, -1e4)

        max_lev = lev_masked.max(dim=-1).values.clamp(0.0, 1.0)
        max_exc = torch.where(
            has_any.view(bsz, 1, 1),
            exc_masked.max(dim=-1).values.clamp(-1.0, 1.0),
            torch.zeros_like(max_lev),
        )
        mean_exc = (excess_lev * pop_4d.to(Q.dtype)).sum(dim=-1) / pop_cnt
        margin_mean = (max_exc - mean_exc).clamp(0.0, 1.0) * non_empty

        if g >= 2:
            top2 = torch.topk(exc_masked, k=2, dim=-1).values
            has_two = (pop_mask.sum(dim=-1) >= 2).view(bsz, 1, 1)
            margin_top2 = torch.where(
                has_two,
                (top2[..., 0] - top2[..., 1]).clamp(0.0, 1.0),
                torch.zeros_like(max_exc),
            )
        else:
            margin_top2 = torch.zeros_like(max_exc)

        ent = -(alpha * torch.log(alpha.clamp_min(1e-8))).sum(dim=-1)
        max_ent = math.log(g) if g >= 2 else 0.0
        neg_entropy = (torch.log(pop_cnt.float()) - ent).clamp(0.0, max_ent)
        neg_entropy = neg_entropy * non_empty
        frac_pop = pop_mask.float().mean(dim=-1).view(bsz, 1, 1).expand(bsz, seq_len, hq)

        hit_feats = torch.stack(
            [max_lev, max_exc, margin_mean, margin_top2, neg_entropy, frac_pop],
            dim=-1,
        )  # [B, T, Hq, 6]
        # hit_mlp parameters may be in bf16/fp16 when manager is cast to compute_dt
        mlp_dt = self.hit_mlp[0].weight.dtype
        hit_logit = self.hit_mlp(hit_feats.to(mlp_dt)).float().squeeze(-1)  # [B, T, Hq]
        hit_gamma = torch.sigmoid(hit_logit) * non_empty  # [B, T, Hq]

        # 3. G1 Headwise Sigmoid Output Gate (input-dependent no-op)
        g_gate = torch.sigmoid(self.g_proj(hidden_states).float())  # [B, T, Hq]
        lam_eff = (g_gate * hit_gamma).unsqueeze(-1).to(attn_out.dtype)

        out = (1.0 - lam_eff) * attn_out + lam_eff * r_normed
        return out, {
            "lam_eff": lam_eff.squeeze(-1),
            "hit_logit": hit_logit,
            "hit_gamma": hit_gamma,
            "max_lev": max_lev,
            "margin_mean": margin_mean,
            "read_alpha": alpha,
            "non_empty": non_empty,
        }

    def read_and_mix(
        self,
        state: MemTv23State,
        hidden_states: torch.Tensor,
        q_nope: torch.Tensor,
        attn_pre_o: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Drop-in wrapper accepting flattened [B, T, Hq*D] pre-o_proj activations."""
        bsz, seq_len, _ = hidden_states.shape
        attn_4d = attn_pre_o.view(bsz, seq_len, self.num_q_heads, self.head_dim)
        out_4d, info = self.compute_readout_and_hit(state, hidden_states, q_nope, attn_4d)
        return out_4d.reshape(bsz, seq_len, self.num_q_heads * self.head_dim), info

    def compute_aux_losses(
        self,
        c_bal: float = 1e-2,
        c_z: float = 1e-3,
        c_sparse: float = 5e-3,
    ) -> dict[str, torch.Tensor]:
        """Router load-balancing, Z-loss, and write-gate L1 sparsity losses."""
        zero = self.read_log_temp.new_zeros((), dtype=torch.float32)
        if not self._last_aux:
            return {
                "loss_aux_total": zero,
                "loss_bal": zero,
                "loss_z": zero,
                "loss_sparse": zero,
            }
        logits = self._last_aux["router_logits"]
        probs = self._last_aux["router_probs"]
        slot_idx = self._last_aux["slot_idx"]
        eta = self._last_aux["eta"]
        g = self.num_slots

        # Apply L1 sparsity only to eta (never beta) so unsupervised proj_beta cannot collapse.
        loss_sparse = eta.mean()
        if g >= 2:
            f_g = F.one_hot(slot_idx, num_classes=g).float().mean(dim=0)
            p_g = probs.mean(dim=0)
            loss_bal = float(g) * torch.sum(f_g * p_g)
            loss_z = torch.logsumexp(logits, dim=-1).pow(2).mean()
        else:
            loss_bal = zero
            loss_z = zero

        total_aux = c_bal * loss_bal + c_z * loss_z + c_sparse * loss_sparse
        return {
            "loss_aux_total": total_aux,
            "loss_bal": loss_bal,
            "loss_z": loss_z,
            "loss_sparse": loss_sparse,
        }


class Gemma4MemTv23Manager(nn.Module):
    """Manages MemTv23RLSMoHBlock instances across Gemma 4 12B Global 8 layers."""

    def __init__(self, cfg: MemTv23Config = MemTv23Config()):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleDict(
            {str(idx): MemTv23RLSMoHBlock(cfg) for idx in cfg.target_layers}
        )

    def init_states(self, batch_size: int, device: torch.device) -> dict[int, MemTv23State]:
        return {
            idx: self.blocks[str(idx)].init_state(batch_size, device)
            for idx in self.cfg.target_layers
        }

    def parameter_groups(
        self, main_lr: float = 3e-4, fast_lr: float = 1e-3, weight_decay: float = 0.01
    ) -> list[dict]:
        """Split parameters into main group (lr=3e-4) and fast group (hit_mlp, read_log_temp: lr=1e-3)."""
        fast_params: list[nn.Parameter] = []
        main_params: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "hit_mlp" in name or "read_log_temp" in name:
                fast_params.append(param)
            else:
                main_params.append(param)
        return [
            {"params": main_params, "lr": main_lr, "weight_decay": weight_decay},
            {"params": fast_params, "lr": fast_lr, "weight_decay": 0.0},
        ]

    @staticmethod
    def save_states(states: dict[int, MemTv23State], path: str) -> None:
        payload = {
            str(k): {
                "S": st.S.detach().to(torch.float16).cpu(),
                "A": st.A.detach().to(torch.float16).cpu(),
                "dof": st.dof.detach().to(torch.float32).cpu(),
            }
            for k, st in states.items()
        }
        torch.save(payload, path)

    @staticmethod
    def load_states(path: str, device: torch.device) -> dict[int, MemTv23State]:
        raw = torch.load(path, map_location="cpu", weights_only=True)
        out: dict[int, MemTv23State] = {}
        for k, entry in raw.items():
            a_f32 = entry["A"].to(device=device, dtype=torch.float32)
            a_f32 = 0.5 * (a_f32 + a_f32.transpose(-2, -1))
            out[int(k)] = MemTv23State(
                S=entry["S"].to(device=device, dtype=torch.float32),
                A=a_f32,
                dof=entry["dof"].to(device=device, dtype=torch.float32),
            )
        return out


@torch.no_grad()
def compute_matrix_diagnostics(state: MemTv23State) -> dict[str, float]:
    """Compute effective rank erank(S), top-1 energy ratio sigma_1^2/||S||_F^2, and mean DoF."""
    s_mat = state.S.float()  # [B, G, D, D]
    bsz, g, _d, _ = s_mat.shape
    eranks: list[float] = []
    top1_ratios: list[float] = []
    for b in range(bsz):
        for slot in range(g):
            sv = torch.linalg.svdvals(s_mat[b, slot])
            sv_sum = float(sv.sum().item())
            frob_sq = float((sv * sv).sum().item())
            if sv_sum <= 1e-12 or frob_sq <= 1e-12:
                eranks.append(0.0)
                top1_ratios.append(0.0)
            else:
                p = (sv / sv_sum).clamp_min(1e-12)
                ent = float(-(p * torch.log(p)).sum().item())
                eranks.append(math.exp(ent))
                top1_ratios.append(float((sv[0] * sv[0]).item() / frob_sq))
    return {
        "erank": round(sum(eranks) / max(1, len(eranks)), 3),
        "sigma1_energy_ratio": round(sum(top1_ratios) / max(1, len(top1_ratios)), 4),
        "dof_mean": round(float(state.dof.float().mean().item()), 3),
        "dof_max": round(float(state.dof.float().max().item()), 3),
    }


@torch.no_grad()
def compute_write_entropy(slot_counts: torch.Tensor) -> float:
    """Compute write routing entropy H_write (in nats) across slots."""
    total = float(slot_counts.float().sum().item())
    if total <= 0.0:
        return 0.0
    p = (slot_counts.float() / total).clamp_min(1e-12)
    mask = slot_counts.float() > 0
    return round(float(-(p[mask] * torch.log(p[mask])).sum().item()), 4)

