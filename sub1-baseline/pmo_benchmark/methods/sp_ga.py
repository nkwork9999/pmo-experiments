"""Surrogate-prescreened GA using the same population and operators as Graph GA.

The random-forest prediction is used only to rank unevaluated offspring. Only
the real oracle's values enter the trace, population fitness, and final score.
"""

from __future__ import annotations

import random

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor

from ..oracle import BudgetedOracle
from ..population import initial_population, load_zinc
from .graph_ga import POPULATION_SIZE, make_offspring


CANDIDATE_MULTIPLIER = 4
BATCH_SIZE = 32
SURROGATE_START = 128
N_TREES = 64
UNCERTAINTY_WEIGHT = 0.35
NOVELTY_WEIGHT = 0.15
FP_SIZE = 1024

FP_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_SIZE)


def _fp_array(smiles_list: list[str]) -> np.ndarray:
    matrix = np.zeros((len(smiles_list), FP_SIZE), dtype=np.uint8)
    for row, smiles in enumerate(smiles_list):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"invalid candidate reached surrogate: {smiles!r}")
        DataStructs.ConvertToNumpyArray(FP_GENERATOR.GetFingerprint(molecule), matrix[row])
    return matrix


def _canonical_candidates(
    raw: list[str], seen: set[str], limit: int
) -> list[str]:
    candidates: list[str] = []
    candidate_set: set[str] = set()
    for smiles in raw:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            continue
        canonical = Chem.MolToSmiles(molecule, canonical=True)
        if canonical in seen or canonical in candidate_set:
            continue
        candidate_set.add(canonical)
        candidates.append(canonical)
        if len(candidates) >= limit:
            break
    return candidates


def _rank(
    smiles: list[str], scores: list[float]
) -> tuple[list[str], list[float]]:
    unique: dict[str, float] = {}
    for candidate, score in zip(smiles, scores):
        molecule = Chem.MolFromSmiles(candidate)
        if molecule is None:
            continue
        canonical = Chem.MolToSmiles(molecule, canonical=True)
        previous = unique.get(canonical)
        if previous is None or score > previous:
            unique[canonical] = float(score)
    ranked = sorted(unique.items(), key=lambda item: item[1], reverse=True)[:POPULATION_SIZE]
    return [item[0] for item in ranked], [item[1] for item in ranked]


def _prescreen(
    candidates: list[str],
    population: list[str],
    oracle: BudgetedOracle,
    needed: int,
    seed: int,
) -> list[str]:
    train_smiles = list(oracle.cache)
    train_scores = np.asarray([oracle.cache[smiles] for smiles in train_smiles])
    model = RandomForestRegressor(
        n_estimators=N_TREES,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed + oracle.n_calls,
    )
    model.fit(_fp_array(train_smiles), train_scores)
    candidate_features = _fp_array(candidates)
    tree_predictions = np.vstack(
        [tree.predict(candidate_features) for tree in model.estimators_]
    )
    mean = tree_predictions.mean(axis=0)
    uncertainty = tree_predictions.std(axis=0)

    top_fingerprints = [
        FP_GENERATOR.GetFingerprint(Chem.MolFromSmiles(smiles))
        for smiles in population[:32]
    ]
    novelty = np.asarray(
        [
            1.0
            - max(
                DataStructs.BulkTanimotoSimilarity(
                    FP_GENERATOR.GetFingerprint(Chem.MolFromSmiles(smiles)),
                    top_fingerprints,
                )
            )
            for smiles in candidates
        ]
    )
    acquisition = mean + UNCERTAINTY_WEIGHT * uncertainty + NOVELTY_WEIGHT * novelty
    order = np.argsort(-acquisition)[:needed]
    return [candidates[int(index)] for index in order]


def run(oracle: BudgetedOracle, seed: int) -> None:
    rng = random.Random(seed)
    population = initial_population(seed, size=POPULATION_SIZE)
    scores = oracle.score_many(population)
    population, scores = _rank(population, scores)
    stagnant = 0

    while not oracle.exhausted:
        before = oracle.n_calls
        needed = min(BATCH_SIZE, oracle.budget - oracle.n_calls)
        pool_size = needed * CANDIDATE_MULTIPLIER
        candidates: list[str] = []
        attempts = 0
        while len(candidates) < pool_size and attempts < 10:
            raw = make_offspring(
                population, scores, pool_size - len(candidates), rng
            )
            candidates = _canonical_candidates(
                candidates + raw, set(oracle.cache), pool_size
            )
            attempts += 1

        if candidates:
            selected = (
                _prescreen(candidates, population, oracle, needed, seed)
                if oracle.n_calls >= SURROGATE_START and len(candidates) > needed
                else candidates[:needed]
            )
            selected_scores = oracle.score_many(selected)
            population, scores = _rank(
                population + selected, scores + selected_scores
            )

        stagnant = stagnant + 1 if oracle.n_calls == before else 0
        if stagnant >= 5 and not oracle.exhausted:
            fresh = rng.sample(load_zinc(), k=POPULATION_SIZE // 2)
            fresh_scores = oracle.score_many(fresh)
            population, scores = _rank(
                population + fresh, scores + fresh_scores
            )
            stagnant = 0
