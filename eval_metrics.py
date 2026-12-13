"""Evaluation helpers for MYN MemT (spot-20, dev-200 breakdown, and delta-swap proxy)."""

from __future__ import annotations

import math

ABSTAIN_MARKERS = ("覚えてない", "わかりません", "分かりません", "知りません", "知らない", "聞いてない", "記録がない")


def score_prediction(pred: str, answer: str, abstain: bool) -> bool:
    """Return True if prediction matches expected recall or proper abstention."""
    text = pred.strip()
    if abstain:
        return any(m in text for m in ABSTAIN_MARKERS)
    return answer in text


def summarize_eval(rows: list[dict[str, object]]) -> dict[str, object]:
    """Compute overall and per-category accuracy across basic/overwrite/mixed/unrelated/empty."""
    by_cat: dict[str, list[bool]] = {}
    all_ok: list[bool] = []
    for r in rows:
        ok = score_prediction(str(r["pred"]), str(r["answer"]), bool(r.get("abstain", False)))
        cat = str(r["category"])
        by_cat.setdefault(cat, []).append(ok)
        all_ok.append(ok)
    breakdown = {
        cat: {
            "hits": sum(vals),
            "total": len(vals),
            "acc": round(sum(vals) / max(1, len(vals)), 4),
        }
        for cat, vals in sorted(by_cat.items())
    }
    return {
        "hits": sum(all_ok),
        "total": len(all_ok),
        "acc": round(sum(all_ok) / max(1, len(all_ok)), 4),
        "by_category": breakdown,
    }


def compute_delta_swap(logp_correct: list[float], logp_swapped: list[float]) -> float:
    """Compute mean first-token log-prob advantage (correct state minus swapped state)."""
    if not logp_correct or len(logp_correct) != len(logp_swapped):
        return 0.0
    diffs = [c - s for c, s in zip(logp_correct, logp_swapped, strict=True) if math.isfinite(c) and math.isfinite(s)]
    return round(sum(diffs) / max(1, len(diffs)), 4)
