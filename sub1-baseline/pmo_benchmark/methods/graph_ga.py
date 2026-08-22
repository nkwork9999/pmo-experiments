"""Graph genetic algorithm adapted to the shared benchmark contract."""

from __future__ import annotations

import random
import sys
from pathlib import Path

from rdkit import Chem

from ..oracle import BudgetedOracle
from ..population import initial_population, load_zinc


POPULATION_SIZE = 100
OFFSPRING_SIZE = 100
MUTATION_RATE = 0.01

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / "external" / "mol_opt"


def _official_reproduce(mating_pool: list[Chem.Mol], mutation_rate: float):
    official_path = str(OFFICIAL)
    if official_path not in sys.path:
        sys.path.insert(0, official_path)
    from main.graph_ga.run import reproduce

    return reproduce(mating_pool, mutation_rate)


def make_offspring(
    population: list[str], scores: list[float], count: int, rng: random.Random
) -> list[str]:
    """Select parents proportionally and create ``count`` graph-GA children.

    Failed reproduction is represented by an empty SMILES and left for
    ``BudgetedOracle`` to reject without consuming budget.
    """
    if len(population) != len(scores):
        raise ValueError("population and scores must have the same length")
    if not population:
        raise ValueError("population must not be empty")
    molecules = [Chem.MolFromSmiles(smiles) for smiles in population]
    if any(molecule is None for molecule in molecules):
        raise ValueError("population contains invalid SMILES")
    weights = [max(float(score), 0.0) + 1e-10 for score in scores]
    mating_pool = rng.choices(molecules, weights=weights, k=count)

    children: list[str] = []
    for _ in range(count):
        module_state = random.getstate()
        random.seed(rng.randrange(0, 2**31 - 1))
        try:
            child = _official_reproduce(mating_pool, MUTATION_RATE)
        finally:
            random.setstate(module_state)
        try:
            children.append("" if child is None else Chem.MolToSmiles(child, canonical=True))
        except (RuntimeError, ValueError):
            children.append("")
    return children


def _keep_best(smiles: list[str], scores: list[float]) -> tuple[list[str], list[float]]:
    unique: dict[str, float] = {}
    for candidate, score in zip(smiles, scores):
        if not candidate:
            continue
        previous = unique.get(candidate)
        if previous is None or score > previous:
            unique[candidate] = float(score)
    ranked = sorted(unique.items(), key=lambda item: item[1], reverse=True)[:POPULATION_SIZE]
    return [item[0] for item in ranked], [item[1] for item in ranked]


def run(oracle: BudgetedOracle, seed: int) -> None:
    rng = random.Random(seed)
    population = initial_population(seed, size=POPULATION_SIZE)
    scores = oracle.score_many(population)
    stagnant = 0

    while not oracle.exhausted:
        before = oracle.n_calls
        children = make_offspring(population, scores, OFFSPRING_SIZE, rng)
        candidate_smiles = population + children
        candidate_scores = oracle.score_many(candidate_smiles)
        population, scores = _keep_best(candidate_smiles, candidate_scores)

        stagnant = stagnant + 1 if oracle.n_calls == before else 0
        if stagnant >= 5 and not oracle.exhausted:
            fresh = rng.sample(load_zinc(), k=POPULATION_SIZE // 2)
            fresh_scores = oracle.score_many(fresh)
            population, scores = _keep_best(
                population + fresh, scores + fresh_scores
            )
            stagnant = 0
