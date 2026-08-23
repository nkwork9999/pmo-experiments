from __future__ import annotations

import numpy as np


def top_k_curve(scores: list[float], budget: int, k: int = 10) -> np.ndarray:
    """Return the incumbent top-k mean at calls 0..budget.

    The value at call zero is zero.  Before k observations exist, all available
    observations are averaged.  If a run stops early, its last incumbent is
    carried to the requested budget.
    """
    if budget <= 0:
        raise ValueError("budget must be positive")
    if k <= 0:
        raise ValueError("k must be positive")
    if len(scores) > budget:
        raise ValueError("scores exceed budget")
    curve = np.zeros(budget + 1, dtype=float)
    seen: list[float] = []
    for idx, score in enumerate(scores, start=1):
        seen.append(float(score))
        curve[idx] = float(np.mean(sorted(seen, reverse=True)[:k]))
    if scores:
        curve[len(scores) + 1 :] = curve[len(scores)]
    return curve


def auc_top_k(scores: list[float], budget: int, k: int = 10) -> float:
    """Trapezoidal AUC of the top-k curve, normalized by the call budget."""
    curve = top_k_curve(scores, budget, k)
    return float(np.trapz(curve, dx=1.0) / budget)
