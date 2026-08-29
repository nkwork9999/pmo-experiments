"""PMO trajectory metrics and paper target intervals."""

from __future__ import annotations

import numpy as np


PAPER_MOLLIBRA_G = {
    "jnk3": (0.376, 0.156),
    "gsk3b": (0.520, 0.056),
    "celecoxib_rediscovery": (0.418, 0.029),
}

PAPER_GRAPH_GA = {
    "jnk3": (0.301, 0.071),
    "gsk3b": (0.523, 0.047),
    "celecoxib_rediscovery": (0.424, 0.049),
}


def callwise_top10_auc(scores_in_call_order: list[float]) -> float:
    if not scores_in_call_order:
        return float("nan")
    best: list[float] = []
    curve: list[float] = []
    for score in scores_in_call_order:
        best.append(float(score))
        best.sort(reverse=True)
        del best[10:]
        curve.append(float(np.mean(best)))
    return float(np.mean(curve))


def pmo_top_auc(
    scores_in_call_order: list[float], top_n: int = 10, freq_log: int = 100
) -> float:
    """Mirror upstream PMO ``top_auc(..., finish=True)`` at full budget."""

    if not scores_in_call_order:
        return float("nan")
    total = 0.0
    previous = 0.0
    called = 0
    length = len(scores_in_call_order)
    for index in range(freq_log, length, freq_log):
        current = float(
            np.mean(sorted(scores_in_call_order[:index], reverse=True)[:top_n])
        )
        total += freq_log * (current + previous) / 2.0
        previous = current
        called = index
    current = float(np.mean(sorted(scores_in_call_order, reverse=True)[:top_n]))
    total += (length - called) * (current + previous) / 2.0
    return total / length


def within_reported_sd(value: float, oracle_name: str, method: str) -> bool:
    table = PAPER_MOLLIBRA_G if method == "mol_libra_g" else PAPER_GRAPH_GA
    mean, std = table[oracle_name]
    return mean - std <= value <= mean + std
