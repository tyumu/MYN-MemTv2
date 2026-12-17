"""MC-Titans-YAAD-G8 Parallel Residual Memory Module for frozen Gemma 4 12B.

Implements the selected awakening-layer architecture from
`myn-memory-architecture-research-2026-12-16.md` (v1.1 Pretrained-Anchored):
  1. Pretrained semantic & steering subspace preservation without K=V collinearity:
     - Q and K anchor to Gemma 4's pretrained `q_norm(q_proj)` head-mean (512-D, avoiding
       `k_proj == v_proj`) refined by compact 512-D asymmetric residual adapters (psi_q, psi_k),
       centered by a pre-calibrated corpus buffer `mu_k_prior`.
     - V and output decoding operate in a 512-D orthonormal subspace `basis_v` spanning
       MYN's 12-axis affective steering vectors (`vecs_myn_v2.npz`) + principal Teacher
       residual directions, with zero-initialized `w_dec` (and `w_out` alias) + smooth
       tanh trust-region norm cap (`max_res_norm`) preventing repetition collapse.
  2. Nonlinear 3-layer Fast-MLP (M_live) updated online at test time via:
     - Asymmetric span binding (Cue context window -> Post-layer Experience/response span)
     - Delta readout `r_delta = M(q; weights) - M(q; init_weights)` with bounded unit scaling
     - YAAD (vector-norm Huber) associative loss with dynamic vividness threshold delta_t
     - Titans Surprise Momentum + Synaptic importance trace Omega (MIRAS Elastic Retention)
     - 2-tier Vividness V_e = f(A_e, U_e) excluding physiological axes (e.g., sleepy_tone)
  3. Toggleable Memory Caching (`use_capsules=True` -> M2, `False` -> M1):
     - Bounded vivid/short-term episode capsules with SSC Top-2 routing
     - Power-law decay R_m(t) = S_m * (1 + dt / 2.0)^(-beta_m)
     - Spacing-effect rehearsal boost, affective reconsolidation & Memory Soup merging
  4. N-invariant Z-normalized prototype cosine margin + weight-delta norm abstention gate
     initialized from pre-calibrated `(mu_bg_prior, sigma_bg_prior)` so N=1 cold-start never leaks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

GLOBAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)


@dataclass(frozen=True)
class MCTitansConfig:
    hidden_size: int = 3840
    d_mem: int = 512
    mlp_hidden: int = 512
    adapter_hidden: int = 256
    use_capsules: bool = True  # False -> M1 (Single Fast-MLP), True -> M2 (+SSC Capsules)
    max_capsules: int = 12
    num_prototypes: int = 32
    top_k_capsules: int = 2
    # Write gate & YAAD / Titans hyperparameters
    tau_write: float = 0.25
    write_bias_init: float = -0.2
    eta_max: float = 0.28
    delta_0: float = 0.40
    inner_steps: int = 6
    cap_eta: float = 0.32
    lambda_decay: float = 0.02
    gamma_omega: float = 0.95
    tau_omega: float = 5e-4
    omega_tag_thr: float = 0.55
    ema_k_decay: float = 0.98
    default_max_res_norm: float = 16.0
    # Vividness V_e hyperparameters
    v_0: float = 0.15
    c_A: float = 0.35
    c_U: float = 0.25
    c_AU: float = 0.45
    kappa_shift: float = 1.2
    kappa_mag: float = 0.8
    gamma_lm: float = 1.0
    gamma_mem: float = 1.2
    b_u: float = 1.0
    # Capsule / Power-law / Spacing effect hyperparameters
    tau_cache: float = 0.20
    tau_forget: float = 0.10
    t0_days: float = 2.0
    beta_init: float = 0.35
    beta_min: float = 0.15
    kappa_reh: float = 0.45
    tau_hit: float = 0.40
    min_spacing_dt: float = 0.25
    soup_sim_thr: float = 0.78
    eta_recon: float = 0.05
    # Gate & Z-normalization
    bg_ema_decay: float = 0.98
    gate_bias_init: float = -2.0
    target_layers: tuple[int, ...] = GLOBAL_LAYERS
    eps: float = 1e-6


@dataclass
class FastMLPWeights:
    """FP32 weights of the 3-layer nonlinear Fast-MLP: d_mem -> mlp_hidden -> mlp_hidden -> d_mem."""

    w1: torch.Tensor  # [mlp_hidden, d_mem]
    w2: torch.Tensor  # [mlp_hidden, mlp_hidden]
    w3: torch.Tensor  # [d_mem, mlp_hidden]
    ln_w: torch.Tensor  # [mlp_hidden]
    ln_b: torch.Tensor  # [mlp_hidden]

    def clone(self) -> FastMLPWeights:
        return FastMLPWeights(
            w1=self.w1.clone(),
            w2=self.w2.clone(),
            w3=self.w3.clone(),
            ln_w=self.ln_w.clone(),
            ln_b=self.ln_b.clone(),
        )

    def detach(self) -> FastMLPWeights:
        return FastMLPWeights(
            w1=self.w1.detach(),
            w2=self.w2.detach(),
            w3=self.w3.detach(),
            ln_w=self.ln_w.detach(),
            ln_b=self.ln_b.detach(),
        )

    def zeros_like(self) -> FastMLPWeights:
        return FastMLPWeights(
            w1=torch.zeros_like(self.w1),
            w2=torch.zeros_like(self.w2),
            w3=torch.zeros_like(self.w3),
            ln_w=torch.zeros_like(self.ln_w),
            ln_b=torch.zeros_like(self.ln_b),
        )

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        return (self.w1, self.w2, self.w3, self.ln_w, self.ln_b)

    @classmethod
    def from_tuple(cls, tensors: tuple[torch.Tensor, ...]) -> FastMLPWeights:
        return cls(w1=tensors[0], w2=tensors[1], w3=tensors[2], ln_w=tensors[3], ln_b=tensors[4])

    def to(self, device: torch.device) -> FastMLPWeights:
        return FastMLPWeights(
            w1=self.w1.to(device=device, dtype=torch.float32),
            w2=self.w2.to(device=device, dtype=torch.float32),
            w3=self.w3.to(device=device, dtype=torch.float32),
            ln_w=self.ln_w.to(device=device, dtype=torch.float32),
            ln_b=self.ln_b.to(device=device, dtype=torch.float32),
        )


@dataclass
class EpisodeCapsule:
    """Lightweight Fast-Weight capsule for vivid episodic Memory Caching (SSC)."""

    capsule_id: int
    weights: FastMLPWeights
    prototypes: torch.Tensor  # [num_active_protos, d_mem], unit-norm
    centroid: torch.Tensor  # [d_mem], unit-norm
    strength: float
    beta: float
    last_t: float
    vividness: float
    spaced_hits: int = 0
    mu_bg: float = 0.0
    sigma_bg: float = 0.15

    def activity(self, t_now: float, t0_days: float = 2.0) -> float:
        dt = max(0.0, float(t_now) - self.last_t)
        return float(self.strength * ((1.0 + dt / t0_days) ** (-self.beta)))

    def clone(self) -> EpisodeCapsule:
        return EpisodeCapsule(
            capsule_id=self.capsule_id,
            weights=self.weights.clone(),
            prototypes=self.prototypes.clone(),
            centroid=self.centroid.clone(),
            strength=self.strength,
            beta=self.beta,
            last_t=self.last_t,
            vividness=self.vividness,
            spaced_hits=self.spaced_hits,
            mu_bg=self.mu_bg,
            sigma_bg=self.sigma_bg,
        )


@dataclass
class MCTitansState:
    """Per-layer dynamic memory state for MC-Titans-YAAD-G8."""

    weights: FastMLPWeights
    init_weights: FastMLPWeights
    momentum: FastMLPWeights
    omega: FastMLPWeights
    theta_star: FastMLPWeights
    mu_k_ema: torch.Tensor  # [d_mem]
    mu_k_initialized: bool
    live_prototypes: torch.Tensor  # [0..P, d_mem]
    live_proto_strengths: torch.Tensor  # [0..P]
    mu_bg_live: float
    sigma_bg_live: float
    bg_count: int
    capsules: list[EpisodeCapsule] = field(default_factory=list)
    next_capsule_id: int = 0
    write_steps: int = 0

    def detach(self) -> MCTitansState:
        return MCTitansState(
            weights=self.weights.detach(),
            init_weights=self.init_weights.detach(),
            momentum=self.momentum.detach(),
            omega=self.omega.detach(),
            theta_star=self.theta_star.detach(),
            mu_k_ema=self.mu_k_ema.detach(),
            mu_k_initialized=self.mu_k_initialized,
            live_prototypes=self.live_prototypes.detach(),
            live_proto_strengths=self.live_proto_strengths.detach(),
            mu_bg_live=self.mu_bg_live,
            sigma_bg_live=self.sigma_bg_live,
            bg_count=self.bg_count,
            capsules=[
                EpisodeCapsule(
                    capsule_id=c.capsule_id,
                    weights=c.weights.detach(),
                    prototypes=c.prototypes.detach(),
                    centroid=c.centroid.detach(),
                    strength=c.strength,
                    beta=c.beta,
                    last_t=c.last_t,
                    vividness=c.vividness,
                    spaced_hits=c.spaced_hits,
                    mu_bg=c.mu_bg,
                    sigma_bg=c.sigma_bg,
                )
                for c in self.capsules
            ],
            next_capsule_id=self.next_capsule_id,
            write_steps=self.write_steps,
        )

    def clone(self) -> MCTitansState:
        return MCTitansState(
            weights=self.weights.clone(),
            init_weights=self.init_weights.clone(),
            momentum=self.momentum.clone(),
            omega=self.omega.clone(),
            theta_star=self.theta_star.clone(),
            mu_k_ema=self.mu_k_ema.clone(),
            mu_k_initialized=self.mu_k_initialized,
            live_prototypes=self.live_prototypes.clone(),
            live_proto_strengths=self.live_proto_strengths.clone(),
            mu_bg_live=self.mu_bg_live,
            sigma_bg_live=self.sigma_bg_live,
            bg_count=self.bg_count,
            capsules=[c.clone() for c in self.capsules],
            next_capsule_id=self.next_capsule_id,
            write_steps=self.write_steps,
        )


def fast_mlp_forward(x: torch.Tensor, w: FastMLPWeights, eps: float = 1e-5) -> torch.Tensor:
    """Evaluate 3-layer nonlinear Fast-MLP without identity skip (no K=V self-projection): x [..., D] -> [..., D]."""
    x_f = x.float()
    h1 = F.silu(F.linear(x_f, w.w1))
    h1_ln = F.layer_norm(h1, (h1.shape[-1],), weight=w.ln_w, bias=w.ln_b, eps=eps)
    h2 = F.silu(F.linear(h1_ln, w.w2))
    return F.linear(h2, w.w3)


def yaad_huber_loss(pred: torch.Tensor, target: torch.Tensor, delta: float) -> torch.Tensor:
    """Vector-norm Huber (YAAD) loss: bounded L1 gradient norm for ||err||_2 > delta."""
    err = pred - target
    norm = torch.sqrt((err * err).sum(dim=-1) + 1e-12)
    quad_mask = norm <= delta
    loss_vec = torch.where(
        quad_mask,
        0.5 * norm * norm,
        delta * (norm - 0.5 * delta),
    )
    return loss_vec.mean()


def compute_vividness(
    alpha_e: torch.Tensor,
    alpha_ema: torch.Tensor,
    alpha_rest: torch.Tensor | None = None,
    axis_weights: torch.Tensor | None = None,
    lm_surp: float = 0.0,
    mem_surp: float = 0.0,
    cfg: MCTitansConfig = MCTitansConfig(),
) -> tuple[float, float, float]:
    """Compute 2-tier Vividness V_e in [0.05, 1.0] from affective shift A_e and surprise U_e."""
    a_e = alpha_e.float()
    a_ema = alpha_ema.float()
    a_rest = torch.zeros_like(a_e) if alpha_rest is None else alpha_rest.float()
    w = torch.ones_like(a_e) if axis_weights is None else axis_weights.float().clamp_min(0.0)

    diff_shift = (a_e - a_ema) * torch.sqrt(w)
    diff_mag = (a_e - a_rest) * torch.sqrt(w)
    shift_norm = float(torch.linalg.vector_norm(diff_shift).item())
    mag_norm = float(torch.linalg.vector_norm(diff_mag).item())

    a_score = math.tanh(cfg.kappa_shift * shift_norm + cfg.kappa_mag * mag_norm)
    u_logit = cfg.gamma_lm * float(lm_surp) + cfg.gamma_mem * float(mem_surp) - cfg.b_u
    u_score = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, u_logit))))

    v_raw = cfg.v_0 + cfg.c_A * a_score + cfg.c_U * u_score + cfg.c_AU * (a_score * u_score)
    v_e = max(0.05, min(1.0, v_raw))
    return v_e, a_score, u_score


def _make_semi_orthogonal(rows: int, cols: int, seed_offset: int = 0) -> torch.Tensor:
    """Create deterministic semi-orthogonal matrix [rows, cols] without random parameter bloat."""
    g = torch.Generator().manual_seed(20261216 + seed_offset)
    m = torch.randn(max(rows, cols), min(rows, cols), generator=g)
    q, _ = torch.linalg.qr(m, mode="reduced")
    return q[:rows, :cols].contiguous() if rows >= cols else q.t()[:rows, :cols].contiguous()


class ResidualAdapter512(nn.Module):
    """Compact bounded 2-layer residual MLP preserving whitened pretrained anchor geometry without overfitting."""

    def __init__(self, d_mem: int, adapter_hidden: int, init_gain: float = 0.04, dropout: float = 0.15):
        super().__init__()
        self.ln = nn.LayerNorm(d_mem)
        self.fc1 = nn.Linear(d_mem, adapter_hidden, bias=True)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(adapter_hidden, d_mem, bias=True)
        nn.init.kaiming_uniform_(self.fc1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight, gain=init_gain)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        delta = self.fc2(self.drop(F.silu(self.fc1(self.ln(x_f)))))
        return x_f + 0.38 * torch.tanh(delta)


class MCTitansYAADBlock(nn.Module):
    """Single-layer MC-Titans-YAAD parallel residual memory block."""

    def __init__(self, cfg: MCTitansConfig = MCTitansConfig(), layer_seed: int = 0):
        super().__init__()
        self.cfg = cfg
        self.hidden_size = cfg.hidden_size
        self.d_mem = cfg.d_mem
        self.mlp_hidden = cfg.mlp_hidden

        self.d_half = cfg.d_mem // 2
        self.d_rem = cfg.d_mem - self.d_half

        # Fixed orthonormal anchors (populated from Gemma 4 q_proj/k_proj & steering+Teacher SVD on GPU)
        self.register_buffer("q_anchor", _make_semi_orthogonal(cfg.d_mem, cfg.hidden_size, seed_offset=layer_seed * 2 + 1))
        self.register_buffer("basis_v", _make_semi_orthogonal(cfg.d_mem, cfg.hidden_size, seed_offset=layer_seed * 2 + 2))
        self.register_buffer("h_qk_mean", torch.zeros(cfg.hidden_size, dtype=torch.float32))
        self.register_buffer("h_qk_basis", _make_semi_orthogonal(self.d_half, cfg.hidden_size, seed_offset=layer_seed * 2 + 3))
        self.register_buffer("mqa_q_mean", torch.zeros(cfg.d_mem, dtype=torch.float32))
        self.register_buffer("mqa_k_mean", torch.zeros(cfg.d_mem, dtype=torch.float32))
        self.register_buffer("mqa_proj", torch.eye(cfg.d_mem, dtype=torch.float32)[: self.d_rem, :].contiguous())
        self.register_buffer("hybrid_ready", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("mu_q_prior", torch.zeros(cfg.d_mem, dtype=torch.float32))
        self.register_buffer("mu_k_prior", torch.zeros(cfg.d_mem, dtype=torch.float32))
        self.register_buffer("mu_exp_prior", torch.zeros(cfg.hidden_size, dtype=torch.float32))
        self.register_buffer("aff_dim", torch.tensor(0, dtype=torch.long))
        self.register_buffer("z_aff_mean", torch.zeros(cfg.d_mem, dtype=torch.float32))
        self.register_buffer("z_aff_scale", torch.ones(cfg.d_mem, dtype=torch.float32))
        self.register_buffer("mu_bg_prior", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("sigma_bg_prior", torch.tensor(0.15, dtype=torch.float32))
        self.register_buffer("max_res_norm", torch.tensor(cfg.default_max_res_norm, dtype=torch.float32))
        self.register_buffer("prior_ready", torch.tensor(False, dtype=torch.bool))

        # 1. Compact asymmetric residual Q, K, V adapters in d_mem space (prevents 3840-D overfitting)
        self.psi_q = ResidualAdapter512(cfg.d_mem, cfg.adapter_hidden, init_gain=0.05)
        self.psi_k = ResidualAdapter512(cfg.d_mem, cfg.adapter_hidden, init_gain=0.05)
        self.psi_v = ResidualAdapter512(cfg.d_mem, cfg.adapter_hidden, init_gain=0.02)

        # 2. Initial Fast-MLP template weights (non-zero W3 so W1 & W2 receive full gradients from Step 1)
        self.init_w1 = nn.Parameter(torch.empty(cfg.mlp_hidden, cfg.d_mem))
        self.init_w2 = nn.Parameter(torch.empty(cfg.mlp_hidden, cfg.mlp_hidden))
        self.init_w3 = nn.Parameter(torch.empty(cfg.d_mem, cfg.mlp_hidden))
        self.init_ln_w = nn.Parameter(torch.ones(cfg.mlp_hidden))
        self.init_ln_b = nn.Parameter(torch.zeros(cfg.mlp_hidden))
        nn.init.kaiming_uniform_(self.init_w1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.init_w2, a=math.sqrt(5))
        nn.init.orthogonal_(self.init_w3, gain=0.18)

        # 3. Sparse Write Gate (ReLU hard-threshold in d_mem space)
        self.write_gate_proj = nn.Linear(cfg.d_mem, 1, bias=True)
        nn.init.zeros_(self.write_gate_proj.weight)
        nn.init.constant_(self.write_gate_proj.bias, cfg.write_bias_init)

        # 4. N-invariant Readout Abstention Gate: [z_margin, delta_r, raw_max_cos] -> logit
        self.read_gate_mlp = nn.Sequential(
            nn.Linear(3, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        nn.init.constant_(self.read_gate_mlp[-1].bias, cfg.gate_bias_init)

        # 5. Subspace output decoder w_out: maps d_mem -> d_mem inside basis_v (strictly zero-init for Step 0)
        # Exposed as `self.w_out` [d_mem -> d_mem] projected via `basis_v` to hidden_size.
        self.w_out = nn.Linear(cfg.d_mem, cfg.d_mem, bias=False)
        nn.init.zeros_(self.w_out.weight)

    def set_calibrated_priors(
        self,
        mu_k: torch.Tensor,
        mu_bg: float,
        sigma_bg: float,
        mu_q: torch.Tensor | None = None,
        mu_exp: torch.Tensor | None = None,
        basis_v: torch.Tensor | None = None,
        max_res_norm: float | None = None,
        aff_dim: int | None = None,
        z_aff_mean: torch.Tensor | None = None,
        z_aff_scale: torch.Tensor | None = None,
    ) -> None:
        """Freeze corpus-level centering & single-prototype (P=1) background stats for N-invariant gating."""
        with torch.no_grad():
            self.mu_k_prior.copy_(mu_k.detach().to(device=self.mu_k_prior.device, dtype=torch.float32))
            q_center = mu_k if mu_q is None else mu_q
            self.mu_q_prior.copy_(q_center.detach().to(device=self.mu_q_prior.device, dtype=torch.float32))
            self.mu_bg_prior.fill_(float(mu_bg))
            self.sigma_bg_prior.fill_(max(0.04, float(sigma_bg)))
            if mu_exp is not None:
                self.mu_exp_prior.copy_(mu_exp.detach().to(device=self.mu_exp_prior.device, dtype=torch.float32))
            if basis_v is not None:
                self.basis_v.copy_(basis_v.detach().to(device=self.basis_v.device, dtype=torch.float32))
            if max_res_norm is not None:
                self.max_res_norm.fill_(max(1.0, float(max_res_norm)))
            if aff_dim is not None:
                self.aff_dim.fill_(max(0, min(self.d_mem // 2, int(aff_dim))))
            if z_aff_mean is not None:
                self.z_aff_mean.copy_(z_aff_mean.detach().to(device=self.z_aff_mean.device, dtype=torch.float32))
            if z_aff_scale is not None:
                self.z_aff_scale.copy_(
                    z_aff_scale.detach().to(device=self.z_aff_scale.device, dtype=torch.float32).clamp_min(1e-3)
                )
            self.prior_ready.fill_(True)

    def decode_to_residual(self, r_mem: torch.Tensor) -> torch.Tensor:
        """Map bounded memory vector [..., d_mem] -> [..., hidden_size] via w_out & basis_v with smooth norm cap."""
        dec_512 = self.w_out(r_mem.to(self.w_out.weight.dtype)).float()
        raw_h = torch.matmul(dec_512, self.basis_v.to(device=dec_512.device, dtype=torch.float32))
        cap = float(self.max_res_norm.item())
        norm = torch.sqrt((raw_h * raw_h).sum(dim=-1, keepdim=True) + 1e-12)
        scale = (cap * torch.tanh(norm / cap)) / norm
        return raw_h * scale

    def init_state(self, device: torch.device | None = None) -> MCTitansState:
        dev = self.w_out.weight.device if device is None else device
        init_w = FastMLPWeights(
            w1=self.init_w1.detach().to(device=dev, dtype=torch.float32).clone(),
            w2=self.init_w2.detach().to(device=dev, dtype=torch.float32).clone(),
            w3=self.init_w3.detach().to(device=dev, dtype=torch.float32).clone(),
            ln_w=self.init_ln_w.detach().to(device=dev, dtype=torch.float32).clone(),
            ln_b=self.init_ln_b.detach().to(device=dev, dtype=torch.float32).clone(),
        )
        has_prior = bool(self.prior_ready.item())
        return MCTitansState(
            weights=init_w.clone(),
            init_weights=init_w.clone(),
            momentum=init_w.zeros_like(),
            omega=init_w.zeros_like(),
            theta_star=init_w.clone(),
            mu_k_ema=self.mu_k_prior.detach().to(device=dev, dtype=torch.float32).clone(),
            mu_k_initialized=has_prior,
            live_prototypes=torch.zeros(0, self.d_mem, device=dev, dtype=torch.float32),
            live_proto_strengths=torch.zeros(0, device=dev, dtype=torch.float32),
            mu_bg_live=float(self.mu_bg_prior.item()),
            sigma_bg_live=float(self.sigma_bg_prior.item()),
            bg_count=1 if has_prior else 0,
            capsules=[],
            next_capsule_id=0,
            write_steps=0,
        )

    def set_hybrid_qk_whitening(
        self,
        h_mean: torch.Tensor,
        h_basis: torch.Tensor,
        mqa_q_mean: torch.Tensor,
        mqa_k_mean: torch.Tensor,
        mqa_proj: torch.Tensor,
    ) -> None:
        """Install closed-form SVD power-whitened residual + MQA projection buffers for zero-lexical-overlap Q/K."""
        with torch.no_grad():
            self.h_qk_mean.copy_(h_mean.detach().to(device=self.h_qk_mean.device, dtype=torch.float32))
            self.h_qk_basis.copy_(h_basis.detach().to(device=self.h_qk_basis.device, dtype=torch.float32))
            self.mqa_q_mean.copy_(mqa_q_mean.detach().to(device=self.mqa_q_mean.device, dtype=torch.float32))
            self.mqa_k_mean.copy_(mqa_k_mean.detach().to(device=self.mqa_k_mean.device, dtype=torch.float32))
            self.mqa_proj.copy_(mqa_proj.detach().to(device=self.mqa_proj.device, dtype=torch.float32))
            self.hybrid_ready.fill_(True)

    def _extract_q_anchor(
        self,
        h: torch.Tensor,
        q_base: torch.Tensor | None = None,
        is_key: bool = False,
    ) -> torch.Tensor:
        if q_base is not None and bool(self.hybrid_ready.item()):
            dev = h.device
            h_shift = h.float() - self.h_qk_mean.to(device=dev, dtype=torch.float32)
            z_h = F.linear(h_shift, self.h_qk_basis.to(device=dev, dtype=torch.float32))
            z_h = F.normalize(z_h, p=2, dim=-1, eps=self.cfg.eps)

            qb_u = F.normalize(q_base.float(), p=2, dim=-1, eps=self.cfg.eps)
            m_mean = self.mqa_k_mean if is_key else self.mqa_q_mean
            z_m = F.linear(
                qb_u - m_mean.to(device=dev, dtype=torch.float32),
                self.mqa_proj.to(device=dev, dtype=torch.float32),
            )
            z_m = F.normalize(z_m, p=2, dim=-1, eps=self.cfg.eps)
            return F.normalize(torch.cat([1.20 * z_h, 0.80 * z_m], dim=-1), p=2, dim=-1, eps=self.cfg.eps)
        if q_base is not None:
            return F.normalize(q_base.float(), p=2, dim=-1, eps=self.cfg.eps)
        proj = F.linear(h.float(), self.q_anchor.to(device=h.device, dtype=torch.float32))
        return F.normalize(proj, p=2, dim=-1, eps=self.cfg.eps)

    def project_q(
        self,
        h: torch.Tensor,
        state: MCTitansState,
        q_base: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qb = self._extract_q_anchor(h, q_base=q_base)
        q_raw = self.psi_q(qb).float()
        q_center = self.mu_q_prior.to(q_raw.device) if bool(self.prior_ready.item()) else state.mu_k_ema.to(q_raw.device)
        q_centered = q_raw - q_center
        return F.normalize(q_centered, p=2, dim=-1, eps=self.cfg.eps)

    def encode_v(self, h_exp: torch.Tensor) -> torch.Tensor:
        h_shift = h_exp.float() - self.mu_exp_prior.to(device=h_exp.device, dtype=torch.float32)
        z_v = F.linear(h_shift, self.basis_v.to(device=h_exp.device, dtype=torch.float32))
        k_aff = int(self.aff_dim.item())
        if k_aff > 0 and k_aff < self.d_mem:
            zm = self.z_aff_mean[:k_aff].to(device=z_v.device, dtype=torch.float32)
            zs = self.z_aff_scale[:k_aff].to(device=z_v.device, dtype=torch.float32)
            z_aff = 0.85 * torch.tanh((z_v[..., :k_aff] - zm) / zs)
            z_sem = F.normalize(z_v[..., k_aff:], p=2, dim=-1, eps=self.cfg.eps)
            z_v = torch.cat([z_aff, z_sem], dim=-1)
        return F.normalize(self.psi_v(z_v).float(), p=2, dim=-1, eps=self.cfg.eps)

    def project_kv(
        self,
        h_cue: torch.Tensor,
        h_exp: torch.Tensor,
        state: MCTitansState,
        update_ema: bool = True,
        q_base_cue: torch.Tensor | None = None,
        k_base_cue: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kb_anchor = k_base_cue if k_base_cue is not None else q_base_cue
        qb_cue = self._extract_q_anchor(h_cue, q_base=kb_anchor, is_key=True)
        k_raw = self.psi_k(qb_cue).float()
        if update_ema:
            with torch.no_grad():
                flat_k = k_raw.reshape(-1, self.d_mem)
                k_mean = flat_k.mean(dim=0)
                if bool(self.prior_ready.item()):
                    # Keep coordinate center anchored to calibrated corpus prior so N=1 never zeroes itself
                    state.mu_k_ema.mul_(0.995).add_(k_mean, alpha=0.005)
                    state.mu_k_initialized = True
                elif not state.mu_k_initialized:
                    if flat_k.shape[0] > 1:
                        state.mu_k_ema.copy_(k_mean)
                    else:
                        state.mu_k_ema.copy_(0.25 * k_mean)
                    state.mu_k_initialized = True
                else:
                    d = self.cfg.ema_k_decay
                    state.mu_k_ema.mul_(d).add_(k_mean, alpha=1.0 - d)
        k_centered = k_raw - state.mu_k_ema.to(k_raw.device)
        k = F.normalize(k_centered, p=2, dim=-1, eps=self.cfg.eps)
        v = self.encode_v(h_exp)
        return k, v

    def compute_sparse_write_gate(self, h_cue: torch.Tensor, q_base_cue: torch.Tensor | None = None) -> torch.Tensor:
        """ReLU hard-threshold sparse write gate g_t in [0, 1]."""
        qb = self._extract_q_anchor(h_cue, q_base=q_base_cue)
        p = torch.sigmoid(self.write_gate_proj(qb).float()).squeeze(-1)
        tau = self.cfg.tau_write
        return F.relu(p - tau) / max(1e-6, 1.0 - tau)

    def _yaad_grads(
        self,
        weights: FastMLPWeights,
        k: torch.Tensor,
        v: torch.Tensor,
        delta: float,
        create_graph: bool = False,
        init_weights: FastMLPWeights | None = None,
    ) -> tuple[FastMLPWeights, torch.Tensor, torch.Tensor]:
        with torch.enable_grad():
            w_req = tuple(t.detach().requires_grad_(True) if not t.requires_grad else t for t in weights.as_tuple())
            w_obj = FastMLPWeights.from_tuple(w_req)
            pred = fast_mlp_forward(k, w_obj, eps=self.cfg.eps)
            if init_weights is not None:
                pred = pred - fast_mlp_forward(k, init_weights, eps=self.cfg.eps).detach()
            loss = yaad_huber_loss(pred, v, delta=delta)
            mem_err = float(torch.linalg.vector_norm(pred.detach() - v.detach(), dim=-1).mean().item())
            grads = torch.autograd.grad(
                loss,
                w_req,
                create_graph=create_graph,
                allow_unused=False,
            )
        return FastMLPWeights.from_tuple(grads), loss.detach(), torch.tensor(mem_err, device=k.device)

    @staticmethod
    def _normalize_r_delta(r_delta: torch.Tensor) -> torch.Tensor:
        """Soft-unit normalization: strictly 0 at r_delta==0, smoothly unit-bounded [0, 1] when active."""
        sq = (r_delta * r_delta).sum(dim=-1, keepdim=True)
        return r_delta / torch.sqrt(sq + 0.01)

    @staticmethod
    def _evt_shift(num_protos: int) -> float:
        """Expected Gaussian maximum shift E[max_{1..P} Z_i] for P unit-sphere prototypes (0 at P=1)."""
        if num_protos <= 1:
            return 0.0
        return 1.05 * math.sqrt(math.log(1.0 + 0.45 * float(num_protos - 1)))

    @staticmethod
    def _update_prototypes(
        protos: torch.Tensor,
        strengths: torch.Tensor,
        k_vec: torch.Tensor,
        vividness: float,
        max_p: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Maintain up to P=32 prototypes with strength-aware eviction (preserving vivid/rehearsed keys)."""
        k_unit = F.normalize(k_vec.detach().float().reshape(-1, k_vec.shape[-1]).mean(dim=0, keepdim=True), p=2, dim=-1)
        s_new = torch.tensor([float(vividness)], device=k_unit.device, dtype=torch.float32)
        if protos.shape[0] == 0:
            return k_unit, s_new
        decayed_s = strengths * 0.985
        sims = (protos @ k_unit.T).squeeze(-1)
        best_idx = int(torch.argmax(sims).item())
        best_sim = float(sims[best_idx].item())
        if best_sim < 0.90:
            if protos.shape[0] < max_p:
                return torch.cat([protos, k_unit], dim=0), torch.cat([decayed_s, s_new], dim=0)
            drop_idx = int(torch.argmin(decayed_s).item())
            kept_p = torch.cat([protos[:drop_idx], protos[drop_idx + 1 :], k_unit], dim=0)
            kept_s = torch.cat([decayed_s[:drop_idx], decayed_s[drop_idx + 1 :], s_new], dim=0)
            return kept_p, kept_s
        updated_p = protos.clone()
        updated_s = decayed_s.clone()
        updated_p[best_idx] = F.normalize(0.7 * protos[best_idx] + 0.3 * k_unit.squeeze(0), p=2, dim=-1)
        updated_s[best_idx] = max(float(decayed_s[best_idx].item()), float(vividness))
        return updated_p, updated_s

    def _prune_and_merge_capsules(self, state: MCTitansState, t_now: float) -> None:
        cfg = self.cfg
        kept: list[EpisodeCapsule] = [
            cap for cap in state.capsules if cap.activity(t_now, cfg.t0_days) >= cfg.tau_forget
        ]
        state.capsules = kept

        while len(state.capsules) > cfg.max_capsules:
            n = len(state.capsules)
            best_pair: tuple[int, int] | None = None
            best_sim = -1.0
            for i in range(n):
                for j in range(i + 1, n):
                    sim = float(torch.dot(state.capsules[i].centroid, state.capsules[j].centroid).item())
                    if sim > best_sim:
                        best_sim = sim
                        best_pair = (i, j)
            if best_pair is not None and best_sim >= cfg.soup_sim_thr:
                i, j = best_pair
                c1, c2 = state.capsules[i], state.capsules[j]
                r1 = max(1e-6, c1.activity(t_now, cfg.t0_days))
                r2 = max(1e-6, c2.activity(t_now, cfg.t0_days))
                w1_coef, w2_coef = r1 / (r1 + r2), r2 / (r1 + r2)
                merged_w = FastMLPWeights(
                    w1=w1_coef * c1.weights.w1 + w2_coef * c2.weights.w1,
                    w2=w1_coef * c1.weights.w2 + w2_coef * c2.weights.w2,
                    w3=w1_coef * c1.weights.w3 + w2_coef * c2.weights.w3,
                    ln_w=w1_coef * c1.weights.ln_w + w2_coef * c2.weights.ln_w,
                    ln_b=w1_coef * c1.weights.ln_b + w2_coef * c2.weights.ln_b,
                )
                merged_protos = torch.cat([c1.prototypes, c2.prototypes], dim=0)[: cfg.num_prototypes]
                merged_cent = F.normalize(w1_coef * c1.centroid + w2_coef * c2.centroid, p=2, dim=-1)
                merged = EpisodeCapsule(
                    capsule_id=c1.capsule_id,
                    weights=merged_w,
                    prototypes=merged_protos,
                    centroid=merged_cent,
                    strength=min(1.0, max(c1.strength, c2.strength) + 0.05),
                    beta=min(c1.beta, c2.beta),
                    last_t=max(c1.last_t, c2.last_t),
                    vividness=max(c1.vividness, c2.vividness),
                    spaced_hits=max(c1.spaced_hits, c2.spaced_hits),
                    mu_bg=0.5 * (c1.mu_bg + c2.mu_bg),
                    sigma_bg=0.5 * (c1.sigma_bg + c2.sigma_bg),
                )
                state.capsules.pop(j)
                state.capsules[i] = merged
            else:
                acts = [c.activity(t_now, cfg.t0_days) for c in state.capsules]
                drop_idx = int(min(range(n), key=lambda idx: acts[idx]))
                state.capsules.pop(drop_idx)

    def commit_episode(
        self,
        state: MCTitansState,
        h_cue: torch.Tensor,
        h_exp: torch.Tensor,
        vividness: float = 0.5,
        t_now: float = 0.0,
        force_write: bool = False,
        q_base_cue: torch.Tensor | None = None,
        k_base_cue: torch.Tensor | None = None,
    ) -> tuple[MCTitansState, dict[str, float]]:
        """Online test-time update of M_live (and optional SSC capsule creation)."""
        cfg = self.cfg
        v_e = max(0.05, min(1.0, float(vividness)))

        cue_vec = h_cue.mean(dim=-2) if h_cue.dim() == 3 else h_cue
        exp_vec = h_exp.mean(dim=-2) if h_exp.dim() == 3 else h_exp
        qb_vec = q_base_cue.mean(dim=-2) if (q_base_cue is not None and q_base_cue.dim() == 3) else q_base_cue
        kb_vec = k_base_cue.mean(dim=-2) if (k_base_cue is not None and k_base_cue.dim() == 3) else k_base_cue

        k, v = self.project_kv(cue_vec, exp_vec, state, update_ema=True, q_base_cue=qb_vec, k_base_cue=kb_vec)
        g_t = self.compute_sparse_write_gate(cue_vec, q_base_cue=qb_vec).mean()
        g_val = max(float(g_t.item()), 0.65) if force_write else float(g_t.item())

        if g_val <= 0.0:
            return state, {
                "g_write": 0.0,
                "yaad_loss": 0.0,
                "mem_surp": 0.0,
                "vividness": v_e,
                "capsule_created": 0.0,
            }

        eta_t = cfg.eta_max * g_val * (0.20 + 0.80 * v_e)
        delta_t = cfg.delta_0 * (1.0 + 2.0 * v_e)
        beta_t = 0.55 + 0.30 * v_e
        decay_base = cfg.lambda_decay * (1.0 - v_e)
        k_det = k.detach()
        v_det = v.detach()

        loss_t = torch.tensor(0.0, device=k.device)
        mem_surp = torch.tensor(0.0, device=k.device)
        n_inner = max(1, cfg.inner_steps)
        for _inner_i in range(n_inner):
            grads, loss_t, mem_surp = self._yaad_grads(
                state.weights, k_det, v_det, delta=delta_t, init_weights=state.init_weights
            )
            g_sq = sum((g * g).sum() for g in grads.as_tuple())
            g_norm = torch.sqrt(g_sq + 1e-12)
            g_clip = (1.0 / g_norm).clamp(max=1.0)
            new_mom_tensors: list[torch.Tensor] = []
            new_w_tensors: list[torch.Tensor] = []

            for theta, init_t, mom, grad, om, star in zip(
                state.weights.as_tuple(),
                state.init_weights.as_tuple(),
                state.momentum.as_tuple(),
                grads.as_tuple(),
                state.omega.as_tuple(),
                state.theta_star.as_tuple(),
                strict=True,
            ):
                grad_c = grad * g_clip
                om_tilde = om / (om + cfg.tau_omega)
                if v_e < cfg.omega_tag_thr:
                    plast = (1.0 - om_tilde) * (1.0 - om_tilde)
                    eff_grad = grad_c * plast
                    mom_factor = beta_t * (1.0 - 0.85 * om_tilde)
                else:
                    eff_grad = grad_c
                    mom_factor = beta_t
                u_next = mom_factor * mom - eta_t * eff_grad
                # Untagged weights decay cleanly toward init_weights (r_delta=0); tagged weights anchor to theta_star
                elastic_pull = (decay_base / n_inner) * (
                    (1.0 - om_tilde) * (theta - init_t) + om_tilde * (theta - star)
                )
                theta_next = theta - elastic_pull + u_next

                new_mom_tensors.append(u_next.detach())
                new_w_tensors.append(theta_next.detach())

            state.weights = FastMLPWeights.from_tuple(tuple(new_w_tensors))
            state.momentum = FastMLPWeights.from_tuple(tuple(new_mom_tensors))

        # Dimension-invariant post-write Fisher synaptic tagging & per-synapse Laplace consolidation
        if v_e >= cfg.omega_tag_thr:
            with torch.enable_grad():
                w_req = tuple(t.detach().requires_grad_(True) for t in state.weights.as_tuple())
                w_obj = FastMLPWeights.from_tuple(w_req)
                rc = fast_mlp_forward(k_det, w_obj, eps=cfg.eps)
                ri = fast_mlp_forward(k_det, state.init_weights, eps=cfg.eps).detach()
                l_fisher = 0.5 * (rc - ri).pow(2).sum(dim=-1).mean()
                f_grads = torch.autograd.grad(l_fisher, w_req, allow_unused=False)
            new_omega_tensors: list[torch.Tensor] = []
            new_star_tensors: list[torch.Tensor] = []
            for theta, om, star, fg in zip(
                state.weights.as_tuple(),
                state.omega.as_tuple(),
                state.theta_star.as_tuple(),
                f_grads,
                strict=True,
            ):
                f_e = fg.detach() * fg.detach()
                e_mean = f_e.mean().clamp_min(1e-12)
                add_om = v_e * (f_e / e_mean) * (6.0 * cfg.tau_omega)
                om_prev = cfg.gamma_omega * om
                om_next = om_prev + add_om
                star_next = torch.where(
                    om_next > 1e-12,
                    (om_prev * star + add_om * theta.detach()) / (om_next + 1e-12),
                    theta.detach(),
                )
                new_omega_tensors.append(om_next.detach())
                new_star_tensors.append(star_next.detach())
            state.omega = FastMLPWeights.from_tuple(tuple(new_omega_tensors))
            state.theta_star = FastMLPWeights.from_tuple(tuple(new_star_tensors))

        state.live_prototypes, state.live_proto_strengths = self._update_prototypes(
            state.live_prototypes, state.live_proto_strengths, k, v_e, cfg.num_prototypes
        )
        state.write_steps += 1

        cap_created = 0.0
        if cfg.use_capsules and v_e >= cfg.tau_cache:
            cap_w = self._fit_capsule_weights(
                state.init_weights, k_det, v_det, cfg.cap_eta, delta_t, steps=6
            )
            k_cent = F.normalize(k.detach().float().reshape(-1, self.d_mem).mean(dim=0), p=2, dim=-1)
            cap = EpisodeCapsule(
                capsule_id=state.next_capsule_id,
                weights=cap_w.detach(),
                prototypes=k_cent.unsqueeze(0),
                centroid=k_cent,
                strength=v_e,
                beta=cfg.beta_init,
                last_t=float(t_now),
                vividness=v_e,
                spaced_hits=0,
                mu_bg=state.mu_bg_live,
                sigma_bg=state.sigma_bg_live,
            )
            state.next_capsule_id += 1
            state.capsules.append(cap)
            self._prune_and_merge_capsules(state, t_now)
            cap_created = 1.0

        return state, {
            "g_write": g_val,
            "yaad_loss": float(loss_t.item()),
            "mem_surp": float(mem_surp.item()),
            "vividness": v_e,
            "capsule_created": cap_created,
        }

    def _fit_capsule_weights(
        self,
        init_weights: FastMLPWeights,
        k: torch.Tensor,
        v: torch.Tensor,
        cap_eta: float,
        delta: float,
        steps: int = 6,
    ) -> FastMLPWeights:
        """Fit a dedicated fast-weight capsule from init_weights using clipped YAAD steps."""
        cap_w = init_weights.clone()
        for _ in range(steps):
            c_grads, _, _ = self._yaad_grads(cap_w, k, v, delta=delta, init_weights=init_weights)
            cg_sq = sum((g * g).sum() for g in c_grads.as_tuple())
            cg_clip = (1.0 / torch.sqrt(cg_sq + 1e-12)).clamp(max=1.0)
            cap_w = FastMLPWeights.from_tuple(
                tuple(t - cap_eta * (g * cg_clip) for t, g in zip(cap_w.as_tuple(), c_grads.as_tuple(), strict=True))
            )
        return cap_w

    def _score_z_and_gate(
        self,
        q: torch.Tensor,
        protos: torch.Tensor,
        weights: FastMLPWeights,
        init_weights: FastMLPWeights,
        mu_bg: float,
        sigma_bg: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute N-invariant Z-normalized prototype margin + delta_r readout gate."""
        if protos.shape[0] == 0:
            zeros = q.new_zeros(q.shape[:-1], dtype=torch.float32)
            r_zero = torch.zeros_like(q, dtype=torch.float32)
            return zeros, zeros, zeros, r_zero

        sims = torch.matmul(q.float(), protos.t().to(q.device))  # [..., P]
        raw_max_cos = sims.max(dim=-1).values
        mu_eff = mu_bg + sigma_bg * self._evt_shift(int(protos.shape[0]))
        z_margin = (raw_max_cos - mu_eff) / (sigma_bg + self.cfg.eps)

        r_cur = fast_mlp_forward(q, weights, eps=self.cfg.eps)
        r_init = fast_mlp_forward(q, init_weights, eps=self.cfg.eps)
        r_delta_raw = r_cur - r_init
        delta_r = torch.sqrt((r_delta_raw * r_delta_raw).sum(dim=-1) + 1e-12)
        r_unit = self._normalize_r_delta(r_delta_raw)

        feats = torch.stack([z_margin, delta_r.clamp(max=3.0), raw_max_cos], dim=-1)
        mlp_dt = self.read_gate_mlp[0].weight.dtype
        gate_logit = self.read_gate_mlp(feats.to(mlp_dt)).float().squeeze(-1)
        lam = torch.sigmoid(gate_logit)
        return lam, z_margin, delta_r, r_unit

    def update_bg_stats(
        self,
        state: MCTitansState,
        q_bg: torch.Tensor,
    ) -> None:
        """Update single-prototype baseline (mu_bg, sigma_bg) after removing EVT P-shift."""
        num_p = int(state.live_prototypes.shape[0])
        if num_p == 0:
            return
        with torch.no_grad():
            q_flat = q_bg.float().reshape(-1, self.d_mem)
            sims = torch.matmul(q_flat, state.live_prototypes.t().to(q_flat.device)).max(dim=-1).values
            s = max(0.05, float(sims.std(unbiased=False).item()))
            m_single = float(sims.mean().item()) - s * self._evt_shift(num_p)
            if state.bg_count == 0:
                state.mu_bg_live = m_single
                state.sigma_bg_live = s
            else:
                d = self.cfg.bg_ema_decay
                state.mu_bg_live = d * state.mu_bg_live + (1.0 - d) * m_single
                state.sigma_bg_live = max(0.05, d * state.sigma_bg_live + (1.0 - d) * s)
            state.bg_count += 1

    def forward_read(
        self,
        h: torch.Tensor,
        state: MCTitansState,
        t_now: float = 0.0,
        a_now: float = 0.0,
        update_rehearsal: bool = True,
        q_base: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Read from M_live + SSC capsules and return norm-capped residual delta_h [..., H]."""
        cfg = self.cfg
        if state.write_steps == 0 and len(state.capsules) == 0:
            return torch.zeros(*h.shape[:-1], self.hidden_size, device=h.device, dtype=h.dtype), {
                "gate_max": 0.0,
                "z_max": 0.0,
                "delta_r": 0.0,
                "capsule_hits": 0,
            }

        q = self.project_q(h, state, q_base=q_base)
        lam_live, z_live, dr_live, r_live = self._score_z_and_gate(
            q,
            state.live_prototypes,
            state.weights,
            state.init_weights,
            state.mu_bg_live,
            state.sigma_bg_live,
        )

        # When SSC capsules are active and matching, prefer dedicated vivid/rehearsed capsule vectors
        # so M_live's recent mundane flood does not dilute early preserved capsules!
        total_r = lam_live.unsqueeze(-1) * r_live
        total_w = lam_live.unsqueeze(-1)
        best_gate = lam_live
        best_z = z_live
        best_dr = dr_live
        cap_hits = 0

        if cfg.use_capsules and state.capsules:
            cap_scores: list[tuple[float, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]] = []
            for idx, cap in enumerate(state.capsules):
                act = cap.activity(t_now, cfg.t0_days)
                if act < cfg.tau_forget:
                    continue
                lam_c, z_c, dr_c, r_c = self._score_z_and_gate(
                    q, cap.prototypes, cap.weights, state.init_weights, cap.mu_bg, cap.sigma_bg
                )
                eff_gate = lam_c * min(1.0, act / 0.35)
                score = float(eff_gate.max().item())
                lam_c_max = float(lam_c.max().item())
                cap_scores.append((score, idx, eff_gate, z_c, dr_c, r_c, lam_c_max))

            cap_scores.sort(key=lambda x: x[0], reverse=True)
            if cap_scores:
                # Damp flood-diluted M_live readout when a crisp dedicated episodic capsule matches
                top_eff = cap_scores[0][2]
                live_damp = (1.0 - 0.85 * top_eff).clamp_min(0.05).unsqueeze(-1)
                total_r = total_r * live_damp
                total_w = total_w * live_damp

            # Quadratic eff_gate^2 weighting eliminates cross-capsule noise from non-matching 2nd capsule
            for _score, idx, eff_gate, z_c, dr_c, r_c, lam_c_max in cap_scores[: cfg.top_k_capsules]:
                c_w = 4.0 * (eff_gate * eff_gate).unsqueeze(-1)
                total_r = total_r + c_w * r_c
                total_w = total_w + c_w
                best_gate = torch.maximum(best_gate, eff_gate)
                best_z = torch.maximum(best_z, z_c)
                best_dr = torch.maximum(best_dr, dr_c)

                if update_rehearsal and lam_c_max > cfg.tau_hit:
                    cap_hits += 1
                    cap = state.capsules[idx]
                    dt = max(0.0, float(t_now) - cap.last_t)
                    spacing_gain = math.tanh(dt / max(0.25, cfg.min_spacing_dt * 2.0))
                    cap.strength = min(
                        1.0,
                        cap.strength + cfg.kappa_reh * (1.0 - cap.strength) * lam_c_max * spacing_gain,
                    )
                    if dt >= cfg.min_spacing_dt:
                        cap.spaced_hits += 1
                        cap.beta = max(
                            cfg.beta_min,
                            cfg.beta_init * ((1.0 + 0.4 * cap.spaced_hits) ** (-0.25)),
                        )
                    cap.last_t = float(t_now)

                    if a_now > 0.1:
                        eta_r = cfg.eta_recon * min(1.0, a_now)
                        h_pool = h.detach().mean(dim=-2) if h.dim() == 3 else h.detach()
                        q_pool = q.detach().mean(dim=-2) if q.dim() == 3 else q.detach()
                        v_now = self.encode_v(h_pool).detach()
                        r_grads, _, _ = self._yaad_grads(
                            cap.weights, q_pool, v_now, delta=cfg.delta_0, init_weights=state.init_weights
                        )
                        cap.weights = FastMLPWeights.from_tuple(
                            tuple(
                                t - eta_r * g
                                for t, g in zip(cap.weights.as_tuple(), r_grads.as_tuple(), strict=True)
                            )
                        )

        if update_rehearsal and state.write_steps > 0 and float(lam_live.detach().max().item()) > cfg.tau_hit:
            q_pool = q.detach().float().reshape(-1, self.d_mem).mean(dim=0, keepdim=True)
            if state.live_prototypes.shape[0] > 0:
                p_sims = (state.live_prototypes @ q_pool.T).squeeze(-1)
                hit_p = int(torch.argmax(p_sims).item())
                state.live_proto_strengths[hit_p] = min(1.0, float(state.live_proto_strengths[hit_p].item()) + 0.25)
            with torch.enable_grad():
                w_req = tuple(t.detach().requires_grad_(True) for t in state.weights.as_tuple())
                w_obj = FastMLPWeights.from_tuple(w_req)
                rc = fast_mlp_forward(q_pool, w_obj, eps=cfg.eps)
                ri = fast_mlp_forward(q_pool, state.init_weights, eps=cfg.eps).detach()
                r_delta_live = rc - ri
                l_fisher = 0.5 * r_delta_live.pow(2).sum(dim=-1).mean()
                f_grads = torch.autograd.grad(l_fisher, w_req, allow_unused=False)
            new_om_reh: list[torch.Tensor] = []
            new_st_reh: list[torch.Tensor] = []
            for tw, om, ts, fg in zip(
                state.weights.as_tuple(), state.omega.as_tuple(), state.theta_star.as_tuple(), f_grads, strict=True
            ):
                fe = fg.detach() * fg.detach()
                em = fe.mean().clamp_min(1e-12)
                add_o = 0.5 * (fe / em) * (4.0 * cfg.tau_omega)
                om_n = om + add_o
                st_n = torch.where(om_n > 1e-12, (om * ts + add_o * tw.detach()) / (om_n + 1e-12), tw.detach())
                new_om_reh.append(om_n.detach())
                new_st_reh.append(st_n.detach())
            state.omega = FastMLPWeights.from_tuple(tuple(new_om_reh))
            state.theta_star = FastMLPWeights.from_tuple(tuple(new_st_reh))

        r_fused = total_r / total_w.clamp_min(1e-6)
        r_bounded = self._normalize_r_delta(r_fused)
        delta_h = self.decode_to_residual(r_bounded)
        delta_h = delta_h * best_gate.unsqueeze(-1).to(delta_h.dtype)

        return delta_h.to(h.dtype), {
            "gate_max": float(best_gate.detach().max().item()),
            "gate_mean": float(best_gate.detach().mean().item()),
            "z_max": float(best_z.detach().max().item()),
            "delta_r": float(best_dr.detach().max().item()),
            "capsule_hits": cap_hits,
        }


class Gemma4MCTitansManager(nn.Module):
    """Manages MCTitansYAADBlock instances across Gemma 4 12B Global 8 layers."""

    def __init__(self, cfg: MCTitansConfig = MCTitansConfig()):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleDict(
            {str(idx): MCTitansYAADBlock(cfg, layer_seed=i) for i, idx in enumerate(cfg.target_layers)}
        )

    def init_states(self, device: torch.device | None = None) -> dict[int, MCTitansState]:
        return {
            idx: self.blocks[str(idx)].init_state(device=device)
            for idx in self.cfg.target_layers
        }

    def forward_layer(
        self,
        layer_idx: int,
        h: torch.Tensor,
        states: dict[int, MCTitansState],
        t_now: float = 0.0,
        a_now: float = 0.0,
        update_rehearsal: bool = True,
        q_base: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        return self.blocks[str(layer_idx)].forward_read(
            h, states[layer_idx], t_now=t_now, a_now=a_now, update_rehearsal=update_rehearsal, q_base=q_base
        )

    def commit_episode(
        self,
        states: dict[int, MCTitansState],
        h_cues: dict[int, torch.Tensor],
        h_exps: dict[int, torch.Tensor],
        vividness: float = 0.5,
        t_now: float = 0.0,
        force_write: bool = False,
        q_bases_cue: dict[int, torch.Tensor] | None = None,
        k_bases_cue: dict[int, torch.Tensor] | None = None,
    ) -> dict[int, dict[str, float]]:
        stats: dict[int, dict[str, float]] = {}
        for idx in self.cfg.target_layers:
            if idx in h_cues and idx in h_exps:
                qb = q_bases_cue.get(idx) if q_bases_cue is not None else None
                kb = k_bases_cue.get(idx) if k_bases_cue is not None else None
                states[idx], st = self.blocks[str(idx)].commit_episode(
                    states[idx],
                    h_cues[idx],
                    h_exps[idx],
                    vividness=vividness,
                    t_now=t_now,
                    force_write=force_write,
                    q_base_cue=qb,
                    k_base_cue=kb,
                )
                stats[idx] = st
        return stats
