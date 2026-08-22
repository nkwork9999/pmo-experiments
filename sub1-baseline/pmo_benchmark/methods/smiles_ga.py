"""Grammar-based SMILES genetic algorithm using the official mutation code."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

from ..oracle import BudgetedOracle
from ..population import initial_population, load_zinc


POPULATION_SIZE = 100
OFFSPRING_SIZE = 100
MUTATION_RATE = 0.01
GENE_SIZE = 200

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / "external" / "mol_opt"
SMILES_GA_DIR = OFFICIAL / "main" / "smiles_ga"


def _official_components():
    for path in (str(OFFICIAL), str(SMILES_GA_DIR)):
        if path not in sys.path:
            sys.path.insert(0, path)
    import cfg_util
    from main.smiles_ga.run import canonicalize, cfg_to_gene, gene_to_cfg, mutation

    return cfg_util, canonicalize, cfg_to_gene, gene_to_cfg, mutation


def _encode(smiles: str) -> list[int] | None:
    cfg_util, _, cfg_to_gene, _, _ = _official_components()
    try:
        return list(cfg_to_gene(cfg_util.encode(smiles), max_len=GENE_SIZE))
    except (AssertionError, KeyError, StopIteration, ValueError):
        return None


def _mutate(gene: list[int], rng: random.Random) -> tuple[str, list[int]]:
    cfg_util, canonicalize, _, gene_to_cfg, mutation = _official_components()
    numpy_state = np.random.get_state()
    np.random.seed(rng.randrange(0, 2**31 - 1))
    try:
        child_gene = list(gene)
        # The official operator changes one grammar gene. Repeating it according
        # to a Binomial(GENE_SIZE, 0.01) preserves that operator while matching
        # the shared per-gene mutation rate.
        mutation_count = max(1, int(np.random.binomial(len(child_gene), MUTATION_RATE)))
        for _ in range(mutation_count):
            child_gene = list(mutation(child_gene))
        child = canonicalize(cfg_util.decode(gene_to_cfg(child_gene)))
    except (AssertionError, IndexError, KeyError, StopIteration, ValueError):
        return "", child_gene
    finally:
        np.random.set_state(numpy_state)
    return child or "", child_gene


def _rank(
    population: list[tuple[str, list[int] | None]], scores: list[float]
) -> tuple[list[tuple[str, list[int] | None]], list[float]]:
    unique: dict[str, tuple[float, list[int] | None]] = {}
    for (smiles, gene), score in zip(population, scores):
        if not smiles:
            continue
        previous = unique.get(smiles)
        if previous is None or score > previous[0]:
            unique[smiles] = (float(score), gene)
    ranked = sorted(unique.items(), key=lambda item: item[1][0], reverse=True)[:POPULATION_SIZE]
    return (
        [(smiles, payload[1]) for smiles, payload in ranked],
        [payload[0] for _, payload in ranked],
    )


def run(oracle: BudgetedOracle, seed: int) -> None:
    rng = random.Random(seed)
    initial = initial_population(seed, size=POPULATION_SIZE)
    population = [(smiles, _encode(smiles)) for smiles in initial]
    scores = oracle.score_many(initial)
    stagnant = 0

    while not oracle.exhausted:
        before = oracle.n_calls
        mutable = [
            (item, score)
            for item, score in zip(population, scores)
            if item[1] is not None
        ]
        if not mutable:
            raise RuntimeError("none of the shared initial population is SMILES-grammar encodable")
        parent_items = [item for item, _ in mutable]
        weights = [max(float(score), 0.0) + 1e-10 for _, score in mutable]
        parents = rng.choices(parent_items, weights=weights, k=OFFSPRING_SIZE)
        children = [_mutate(parent[1], rng) for parent in parents]
        candidates = population + children
        candidate_scores = oracle.score_many([item[0] for item in candidates])
        population, scores = _rank(candidates, candidate_scores)

        stagnant = stagnant + 1 if oracle.n_calls == before else 0
        if stagnant >= 5 and not oracle.exhausted:
            fresh = rng.sample(load_zinc(), k=POPULATION_SIZE // 2)
            fresh_population = [(smiles, _encode(smiles)) for smiles in fresh]
            fresh_scores = oracle.score_many(fresh)
            population, scores = _rank(
                population + fresh_population, scores + fresh_scores
            )
            stagnant = 0
