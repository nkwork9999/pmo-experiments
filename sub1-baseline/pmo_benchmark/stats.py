"""Paired method comparisons for runs sharing the same seed population."""

from __future__ import annotations

import numpy as np


def paired_bootstrap(
    a: list[float],
    b: list[float],
    n_resamples: int = 10000,
    seed: int = 0,
) -> dict:
    """Bootstrap the paired mean difference ``b - a``.

    Pairing retains the variance reduction gained from giving both methods the
    same seed-specific initial population.
    """
    if len(a) != len(b):
        raise ValueError(f"pairs must match: len(a)={len(a)} len(b)={len(b)}")
    if not a:
        raise ValueError("empty input")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")

    diffs = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    resampled = diffs[indices].mean(axis=1)

    mean_diff = float(diffs.mean())
    centered = resampled - mean_diff
    p_value = float((np.abs(centered) >= abs(mean_diff)).mean())

    return {
        "mean_diff": mean_diff,
        "ci_low": float(np.percentile(resampled, 2.5)),
        "ci_high": float(np.percentile(resampled, 97.5)),
        "p_value": p_value,
        "n_pairs": len(diffs),
    }
