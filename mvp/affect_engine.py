"""Pure-Python domain math for MYN vividness (V_e), power-law decay, spacing effect, and affect afterglow.

Design principles (MYN North Star + Issue #25 Pivot + 2026-10-13 Calibration + Round 1 Audit Fixes):
  - ZERO prompt-based emotion acting or self-reported importance labels.
  - Strict separation of affective/relational axes vs. physiological axes:
    physiological drives (e.g. `sleepy_tone`, `hunger`) do NOT inflate memory vividness
    and are NEVER persisted as emotional afterglow on factual memories.
  - Calibrated EmbeddingGemma 2 (MRL 256d Japanese) defaults (`query_sim_floor=0.74`,
    `rehearsal_sim_threshold=0.76`, `doc_sim_floor=0.72`) above observed unrelated `neg_max=0.6550`.
  - Turn-to-turn affective EMA (`update_ema_axes`) so phasic shift `kappa_shift` is active.
  - Similarity-weighted reconsolidation (`eta * arousal * similarity_weight`) to avoid
    bleeding emotions onto loosely related memories.
  - Hard per-axis safety clamping when composing `state_axes + afterglow_axes`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mvp.ports import MemoryRecord

# Axis classification (MYN 12-axis steering catalog `vecs_myn_v2.npz`)
PHYSIOLOGICAL_AXES: frozenset[str] = frozenset(
    {"sleepy", "sleepy_tone", "hunger", "hunger_tone"}
)
AFFECTIVE_AXES: frozenset[str] = frozenset(
    {"happy", "sad", "angry", "frustration", "surprise", "shy", "curious", "lonely"}
)
AXIS_ALIASES: dict[str, str] = {
    "angry2": "frustration",
    "irritation": "frustration",
    "displeasure": "frustration",
}

# Calibrated safe operating bounds on Gemma 4 12B EXL3 4.0bpw (L24..41)
AXIS_SAFETY_BOUNDS: dict[str, tuple[float, float]] = {
    "happy": (-3.5, 4.0),
    "frustration": (0.0, 2.5),
    "angry": (-2.0, 4.0),
    "sad": (-2.0, 3.5),
    "lonely": (0.0, 3.1),
    "curious": (0.0, 3.0),
    "surprise": (0.0, 2.5),
    "shy": (0.0, 2.5),
    "sleepy_tone": (-2.5, 2.6),
    "sleepy": (-2.5, 2.5),
    # Hunger has no safe tone axis (hunger_tone turns into arousal/hype; read via tool only).
    "hunger": (0.0, 0.0),
    "hunger_tone": (0.0, 0.0),
}

# Weights W_a for affective arousal norm (physiological axes strictly weighted 0.0)
AFFECT_AROUSAL_WEIGHTS: dict[str, float] = {
    "happy": 1.0,
    "frustration": 1.1,
    "angry": 1.1,
    "sad": 0.9,
    "lonely": 0.9,
    "curious": 0.7,
    "surprise": 1.0,
    "shy": 0.7,
}

# Calibrated freshness & vividness defaults (2026-10-13 + 2026-12-25 real EmbeddingGemma 2)
DEFAULT_T0_DAYS: float = 2.0
DEFAULT_BETA0: float = 0.35
DEFAULT_MIN_BETA: float = 0.15
DEFAULT_FORGET_TAU: float = 0.10

# Real Japanese EmbeddingGemma 2 MRL-256 calibrated thresholds (neg_max=0.6550, pos_min=0.8180)
DEFAULT_AFTERGLOW_SIM_FLOOR: float = 0.74
DEFAULT_AFTERGLOW_SIM_CEIL: float = 0.90
DEFAULT_REHEARSAL_SIM_THRESHOLD: float = 0.76
DEFAULT_DOC_SIM_FLOOR: float = 0.72
DEFAULT_DOC_SIM_CEIL: float = 0.94


def normalize_axis_name(name: str) -> str:
    key = name.strip().lower()
    return AXIS_ALIASES.get(key, key)


def filter_affective_axes(
    axes: Mapping[str, float] | None, *, min_abs: float = 0.05
) -> dict[str, float]:
    """Keep ONLY affective/relational axes (explicitly strips physiological axes)."""
    if not axes:
        return {}
    out: dict[str, float] = {}
    for raw_k, raw_v in axes.items():
        k = normalize_axis_name(raw_k)
        if k not in AFFECTIVE_AXES:
            continue
        val = float(raw_v)
        if abs(val) < min_abs:
            continue
        out[k] = round(val, 4)
    return out


def clamp_steering_axes(
    axes: Mapping[str, float] | None,
    *,
    bounds: Mapping[str, tuple[float, float]] = AXIS_SAFETY_BOUNDS,
    min_abs: float = 0.05,
) -> dict[str, float]:
    """Clamp all steering axes into calibrated safe bounds and drop negligible offsets."""
    if not axes:
        return {}
    out: dict[str, float] = {}
    for raw_k, raw_v in axes.items():
        k = normalize_axis_name(raw_k)
        if k not in bounds:
            continue
        lo, hi = bounds[k]
        val = max(lo, min(hi, float(raw_v)))
        if abs(val) < min_abs:
            continue
        out[k] = round(val, 4)
    return out


def update_ema_axes(
    prev_ema: Mapping[str, float] | None,
    current_axes: Mapping[str, float] | None,
    *,
    alpha: float = 0.30,
    min_abs: float = 0.02,
) -> dict[str, float]:
    """Update turn-to-turn exponential moving average of affective axes (Carbon Audit W-5)."""
    a = max(0.0, min(1.0, float(alpha)))
    prev = filter_affective_axes(prev_ema, min_abs=0.0)
    cur = filter_affective_axes(current_axes, min_abs=0.0)
    out: dict[str, float] = {}
    for axis in set(prev.keys()) | set(cur.keys()):
        val = (1.0 - a) * float(prev.get(axis, 0.0)) + a * float(cur.get(axis, 0.0))
        if abs(val) >= min_abs:
            out[axis] = round(val, 4)
    return out


def _weighted_l2(
    a: Mapping[str, float], b: Mapping[str, float] | None = None
) -> float:
    b_map = b or {}
    acc = 0.0
    for axis, w in AFFECT_AROUSAL_WEIGHTS.items():
        diff = float(a.get(axis, 0.0)) - float(b_map.get(axis, 0.0))
        acc += (w * diff) ** 2
    return math.sqrt(acc)


def compute_affective_arousal(
    current_axes: Mapping[str, float] | None,
    *,
    ema_axes: Mapping[str, float] | None = None,
    rest_axes: Mapping[str, float] | None = None,
    kappa_shift: float = 0.35,
    kappa_mag: float = 0.20,
) -> float:
    """Compute affective arousal A_e in [0, 1], ignoring all physiological axes."""
    aff_cur = filter_affective_axes(current_axes, min_abs=0.0)
    aff_ema = filter_affective_axes(ema_axes, min_abs=0.0) if ema_axes is not None else None
    if not aff_cur and not aff_ema:
        return 0.0
    aff_rest = filter_affective_axes(rest_axes, min_abs=0.0) if rest_axes else {}

    shift_norm = _weighted_l2(aff_cur, aff_ema) if aff_ema is not None else 0.0
    mag_norm = _weighted_l2(aff_cur, aff_rest)
    raw = kappa_shift * shift_norm + kappa_mag * mag_norm
    return round(max(0.0, min(1.0, math.tanh(raw))), 4)


def compute_embedding_surprise(
    max_cos_sim: float | None,
    *,
    is_contradiction: bool = False,
    sim_floor: float = DEFAULT_DOC_SIM_FLOOR,
    sim_ceil: float = DEFAULT_DOC_SIM_CEIL,
) -> float:
    """Compute novelty / associative surprise U_e in [0, 1] from doc-to-doc embedding similarity."""
    if max_cos_sim is None:
        novelty = 0.50
    else:
        span = max(1e-6, sim_ceil - sim_floor)
        norm_sim = max(0.0, min(1.0, (float(max_cos_sim) - sim_floor) / span))
        novelty = 1.0 - norm_sim
    if is_contradiction:
        novelty = max(novelty, 0.70)
    return round(max(0.0, min(1.0, novelty)), 4)


def compute_vividness(
    arousal: float,
    surprise: float,
    *,
    v0: float = 0.15,
    c_a: float = 0.35,
    c_u: float = 0.25,
    c_au: float = 0.45,
) -> float:
    """Amygdala-hippocampal multiplicative vividness V_e in [0.05, 1.0]."""
    a = max(0.0, min(1.0, float(arousal)))
    u = max(0.0, min(1.0, float(surprise)))
    val = v0 + c_a * a + c_u * u + c_au * (a * u)
    return round(max(0.05, min(1.0, val)), 4)


def compute_freshness(
    dt_days: float,
    *,
    t0_days: float = DEFAULT_T0_DAYS,
    beta: float = DEFAULT_BETA0,
) -> float:
    """Power-law freshness f(dt) = (1 + dt / t0)^(-beta) in (0, 1]."""
    dt = max(0.0, float(dt_days))
    return (1.0 + dt / max(1e-6, float(t0_days))) ** (-float(beta))


def compute_activation(
    strength: float,
    dt_days: float,
    *,
    t0_days: float = DEFAULT_T0_DAYS,
    beta: float = DEFAULT_BETA0,
) -> float:
    """Memory activation R_m(t) = S_m * freshness(dt_days)."""
    return max(0.0, float(strength)) * compute_freshness(
        dt_days, t0_days=t0_days, beta=beta
    )


def compute_rehearsal_update(
    strength: float,
    decay_beta: float,
    recall_count: int,
    dt_days: float,
    similarity: float,
    *,
    kappa_reh: float = 0.35,
    t0_days: float = DEFAULT_T0_DAYS,
    beta0: float = DEFAULT_BETA0,
    min_beta: float = DEFAULT_MIN_BETA,
) -> tuple[float, float, int, bool]:
    """Apply spacing-effect rehearsal update upon memory recall hit.

    Returns `(new_strength, new_beta, new_count, spaced_hit)`.
    `spaced_hit` is True only when `spacing_gain >= 0.02`, so immediate repetition does NOT
    artificially reset the forgetting timer (Carbon Audit W-5).
    """
    sim = max(0.0, min(1.0, float(similarity)))
    fresh = compute_freshness(dt_days, t0_days=t0_days, beta=decay_beta)
    spacing_gain = max(0.0, 1.0 - fresh)
    spaced_hit = spacing_gain >= 0.02
    new_strength = float(strength) + kappa_reh * (1.0 - float(strength)) * sim * spacing_gain
    new_strength = round(max(0.05, min(1.0, new_strength)), 4)

    new_count = int(recall_count) + (1 if spaced_hit else 0)
    new_beta = max(min_beta, beta0 * ((1.0 + 0.4 * new_count) ** (-0.25)))
    new_beta = round(min(float(decay_beta), new_beta), 4)
    return new_strength, new_beta, new_count, spaced_hit


def reconsolidate_affect(
    stored_affect: Mapping[str, float],
    current_axes: Mapping[str, float] | None,
    current_arousal: float,
    *,
    base_rate: float = 0.05,
    similarity_weight: float = 1.0,
) -> dict[str, float]:
    """Gentle similarity-weighted affective reconsolidation on recall hit (physiological excluded)."""
    base = filter_affective_axes(stored_affect, min_abs=0.0)
    cur = filter_affective_axes(current_axes, min_abs=0.0)
    w_sim = max(0.0, min(1.0, float(similarity_weight)))
    eta = max(0.0, min(0.25, float(base_rate) * max(0.0, min(1.0, float(current_arousal))) * w_sim))
    if eta <= 0.0 or (not cur and not base):
        return filter_affective_axes(base)

    merged: dict[str, float] = {}
    for axis in set(base.keys()) | set(cur.keys()):
        val = (1.0 - eta) * float(base.get(axis, 0.0)) + eta * float(cur.get(axis, 0.0))
        if abs(val) >= 0.05:
            merged[axis] = round(val, 4)
    return merged


def calibrate_similarity(
    cos_sim: float,
    *,
    sim_floor: float = DEFAULT_AFTERGLOW_SIM_FLOOR,
    sim_ceil: float = DEFAULT_AFTERGLOW_SIM_CEIL,
) -> float:
    """Map raw cosine similarity into calibrated [0, 1] hit weight."""
    span = max(1e-6, sim_ceil - sim_floor)
    return max(0.0, min(1.0, (float(cos_sim) - sim_floor) / span))


def synthesize_afterglow(
    hits: Sequence[tuple[MemoryRecord, float, float]],
    *,
    sim_floor: float = DEFAULT_AFTERGLOW_SIM_FLOOR,
    sim_ceil: float = DEFAULT_AFTERGLOW_SIM_CEIL,
    gain: float = 0.45,
    top_k: int = 3,
) -> dict[str, float]:
    """Compute silent emotional afterglow delta-alpha from recalled memories.

    `hits` is a sequence of `(MemoryRecord, cosine_sim, activation_Rm)`.
    Never converts emotion into text; returns pure steering delta dict (affective axes only).
    """
    acc: dict[str, float] = {}
    used = 0
    for rec, cos_sim, activation in hits:
        if used >= top_k:
            break
        if not rec.affect_axes:
            continue
        w_sim = calibrate_similarity(cos_sim, sim_floor=sim_floor, sim_ceil=sim_ceil)
        if w_sim <= 0.0:
            continue
        weight = gain * w_sim * max(0.0, float(activation))
        if weight <= 0.0:
            continue
        rec_aff = filter_affective_axes(dict(rec.affect_axes))
        if not rec_aff:
            continue
        for axis, val in rec_aff.items():
            acc[axis] = acc.get(axis, 0.0) + weight * val
        used += 1
    return clamp_steering_axes(acc)


def compose_turn_steering(
    state_axes: Mapping[str, float] | None,
    afterglow_axes: Mapping[str, float] | None,
) -> dict[str, float]:
    """Combine live homeostasis state_axes + silent memory afterglow with hard safety clamp."""
    merged: dict[str, float] = {}
    for src in (state_axes, afterglow_axes):
        if not src:
            continue
        for raw_k, raw_v in src.items():
            k = normalize_axis_name(raw_k)
            merged[k] = merged.get(k, 0.0) + float(raw_v)
    return clamp_steering_axes(merged)
