"""Algorithm 5 ranking and Eq. (5) adaptive critic weights."""

from __future__ import annotations

import math

import numpy as np

from .gp import CriticPredictions


def pre_evaluate(
    candidates: list[str],
    clamp_scores: np.ndarray,
    rho: float,
    predictions: CriticPredictions,
    gp_weights: np.ndarray,
    rng: np.random.Generator,
) -> tuple[list[str], list[int]]:
    """Rank all candidates by the stochastic critic switch in Algorithm 5."""

    count = len(candidates)
    if clamp_scores.shape != (count,):
        raise ValueError("CLAMP score shape does not match candidate count")
    if predictions.expected_improvement.shape != (len(gp_weights), count):
        raise ValueError("GP acquisition shape does not match critics/candidates")
    probability = float(np.clip(rho, 0.0, 1.0))
    remaining = np.ones(count, dtype=bool)
    order: list[int] = []
    critic_order: list[int] = []
    normalized_weights = np.asarray(gp_weights, dtype=float)
    normalized_weights /= normalized_weights.sum()

    for _ in range(count):
        available = np.flatnonzero(remaining)
        if rng.random() < probability:
            local_index = int(np.argmax(clamp_scores[available]))
            critic = -1
        else:
            critic = int(rng.choice(len(gp_weights), p=normalized_weights))
            local_index = int(
                np.argmax(predictions.expected_improvement[critic, available])
            )
        selected = int(available[local_index])
        remaining[selected] = False
        order.append(selected)
        critic_order.append(critic)

    return [candidates[index] for index in order], critic_order


def update_gp_weights(
    weights: np.ndarray,
    selected_index: int,
    observed_score: float,
    predictions: CriticPredictions,
) -> np.ndarray:
    """Apply the normalized predictive-likelihood update from paper Eq. (5)."""

    means = predictions.mean[:, selected_index]
    variances = np.clip(predictions.variance[:, selected_index], 1e-12, None)
    log_likelihood = -0.5 * (
        np.log(2.0 * math.pi * variances)
        + np.square(float(observed_score) - means) / variances
    )
    log_weights = np.log(np.clip(weights, 1e-300, None)) + log_likelihood
    log_weights -= np.max(log_weights)
    updated = np.exp(log_weights)
    total = float(updated.sum())
    if not np.isfinite(total) or total <= 0:
        return np.full_like(weights, 1.0 / len(weights), dtype=float)
    return updated / total
