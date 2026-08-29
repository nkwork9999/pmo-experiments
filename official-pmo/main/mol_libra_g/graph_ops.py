"""GraphGA offspring generation matching paper Algorithm 2."""

from __future__ import annotations

import random

import numpy as np
from rdkit import Chem

import main.graph_ga.crossover as crossover
import main.graph_ga.mutate as mutate

from .fingerprints import canonicalize


def _parent_probabilities(scores: list[float]) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    values = values - min(0.0, float(values.min())) + 1e-10
    return values / values.sum()


def generate_offspring(
    scored_smiles: list[str],
    scored_scores: list[float],
    current_candidates: list[str],
    n_elite: int,
    n_pairs: int,
    n_siblings: int,
    mutation_rate: float,
    rng: np.random.Generator,
    max_rounds: int = 10,
) -> list[str]:
    """Generate up to ``n_pairs * n_siblings`` valid unique children."""

    ranked = sorted(
        zip(scored_smiles, scored_scores), key=lambda item: item[1], reverse=True
    )[:n_elite]
    elite_smiles = [item[0] for item in ranked]
    elite_scores = [float(item[1]) for item in ranked]
    elite_molecules = [Chem.MolFromSmiles(item) for item in elite_smiles]
    if any(item is None for item in elite_molecules):
        raise ValueError("invalid molecule in elite population")
    probabilities = _parent_probabilities(elite_scores)
    target = n_pairs * n_siblings
    excluded = set(scored_smiles) | set(current_candidates)
    children: list[str] = []

    for _ in range(max_rounds):
        for _pair in range(n_pairs):
            parent_indices = rng.choice(
                len(elite_molecules), size=2, replace=True, p=probabilities
            )
            parent_a = elite_molecules[int(parent_indices[0])]
            parent_b = elite_molecules[int(parent_indices[1])]
            for _sibling in range(n_siblings):
                child = crossover.crossover(parent_a, parent_b)
                if child is None:
                    continue
                child = mutate.mutate(child, mutation_rate)
                if child is None:
                    continue
                try:
                    smiles = canonicalize(Chem.MolToSmiles(child, canonical=True))
                except (RuntimeError, ValueError):
                    smiles = None
                if smiles is None or smiles in excluded:
                    continue
                excluded.add(smiles)
                children.append(smiles)
                if len(children) >= target:
                    return children
        # The upstream crossover/mutation routines use Python's RNG. Advance it
        # explicitly between retry rounds while retaining checkpointability.
        random.random()
    return children
