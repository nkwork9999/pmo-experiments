"""Surrogate-prescreened Graph GA for the official PMO ``mol_opt`` API.

The surrogate only ranks unevaluated children. Population fitness, logs, and
benchmark metrics always use values returned by the real PMO oracle.
"""

from __future__ import annotations

import random

import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor

from main.graph_ga.run import make_mating_pool, reproduce
from main.optimizer import BaseOptimizer

rdBase.DisableLog("rdApp.error")

FP_SIZE = 1024
FP_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_SIZE)


def _canonical(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(smiles)
    return None if molecule is None else Chem.MolToSmiles(molecule, canonical=True)


def _fp_array(smiles_list: list[str]) -> np.ndarray:
    matrix = np.zeros((len(smiles_list), FP_SIZE), dtype=np.uint8)
    for row, smiles in enumerate(smiles_list):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"invalid candidate reached surrogate: {smiles!r}")
        DataStructs.ConvertToNumpyArray(
            FP_GENERATOR.GetFingerprint(molecule), matrix[row]
        )
    return matrix


def _rank(
    smiles: list[str], scores: list[float], population_size: int
) -> tuple[list[str], list[float]]:
    unique: dict[str, float] = {}
    for candidate, score in zip(smiles, scores):
        canonical = _canonical(candidate)
        if canonical is None:
            continue
        previous = unique.get(canonical)
        if previous is None or float(score) > previous:
            unique[canonical] = float(score)
    ranked = sorted(unique.items(), key=lambda item: item[1], reverse=True)
    ranked = ranked[:population_size]
    return [item[0] for item in ranked], [item[1] for item in ranked]


def _children(
    population: list[str],
    scores: list[float],
    count: int,
    mutation_rate: float,
) -> list[str]:
    molecules = [Chem.MolFromSmiles(smiles) for smiles in population]
    if any(molecule is None for molecule in molecules):
        raise ValueError("population contains invalid SMILES")
    minimum = min(scores)
    weights = [float(score) - minimum + 1e-10 for score in scores]
    mating_pool = make_mating_pool(molecules, weights, max(count, len(molecules)))
    generated: list[str] = []
    for _ in range(count):
        child = reproduce(mating_pool, mutation_rate)
        if child is None:
            continue
        try:
            generated.append(Chem.MolToSmiles(child, canonical=True))
        except (RuntimeError, ValueError):
            continue
    return generated


def _novel_candidates(
    raw: list[str], seen: set[str], limit: int
) -> list[str]:
    selected: list[str] = []
    local_seen: set[str] = set()
    for smiles in raw:
        canonical = _canonical(smiles)
        if canonical is None or canonical in seen or canonical in local_seen:
            continue
        local_seen.add(canonical)
        selected.append(canonical)
        if len(selected) >= limit:
            break
    return selected


class SP_GA_Optimizer(BaseOptimizer):
    def __init__(self, args=None):
        super().__init__(args)
        self.model_name = "sp_ga"

    def _prescreen(
        self,
        candidates: list[str],
        population: list[str],
        needed: int,
        config: dict,
    ) -> list[str]:
        train_smiles = list(self.oracle.mol_buffer)
        train_scores = np.asarray(
            [self.oracle.mol_buffer[smiles][0] for smiles in train_smiles]
        )
        model = RandomForestRegressor(
            n_estimators=int(config["n_trees"]),
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=self.n_jobs,
            random_state=self.seed + len(self.oracle),
        )
        model.fit(_fp_array(train_smiles), train_scores)
        candidate_features = _fp_array(candidates)
        tree_predictions = np.vstack(
            [tree.predict(candidate_features) for tree in model.estimators_]
        )
        mean = tree_predictions.mean(axis=0)
        uncertainty = tree_predictions.std(axis=0)
        reference = [
            FP_GENERATOR.GetFingerprint(Chem.MolFromSmiles(smiles))
            for smiles in population[:32]
        ]
        novelty = np.asarray(
            [
                1.0
                - max(
                    DataStructs.BulkTanimotoSimilarity(
                        FP_GENERATOR.GetFingerprint(Chem.MolFromSmiles(smiles)),
                        reference,
                    )
                )
                for smiles in candidates
            ]
        )
        acquisition = (
            mean
            + float(config["uncertainty_weight"]) * uncertainty
            + float(config["novelty_weight"]) * novelty
        )
        order = np.argsort(-acquisition)[:needed]
        return [candidates[int(index)] for index in order]

    def _fallback(self, needed: int) -> list[str]:
        seen = set(self.oracle.mol_buffer)
        order = np.random.permutation(len(self.all_smiles))
        candidates: list[str] = []
        for index in order:
            canonical = _canonical(self.all_smiles[int(index)])
            if canonical is None or canonical in seen:
                continue
            candidates.append(canonical)
            seen.add(canonical)
            if len(candidates) >= needed:
                break
        return candidates

    def _optimize(self, oracle, config):
        self.oracle.assign_evaluator(oracle)
        population_size = int(config["population_size"])
        starting = np.random.choice(
            self.all_smiles, population_size, replace=False
        ).tolist()
        population_scores = self.oracle(starting)
        population, population_scores = _rank(
            starting, population_scores, population_size
        )

        while not self.finish:
            remaining = self.oracle.max_oracle_calls - len(self.oracle)
            needed = min(int(config["batch_size"]), remaining)
            pool_size = needed * int(config["candidate_multiplier"])
            candidates: list[str] = []
            attempts = 0
            while len(candidates) < pool_size and attempts < 10:
                raw = _children(
                    population,
                    population_scores,
                    pool_size - len(candidates),
                    float(config["mutation_rate"]),
                )
                candidates = _novel_candidates(
                    candidates + raw, set(self.oracle.mol_buffer), pool_size
                )
                attempts += 1

            if not candidates:
                candidates = self._fallback(needed)
            if len(self.oracle) >= int(config["surrogate_start"]) and len(candidates) > needed:
                selected = self._prescreen(
                    candidates, population, needed, config
                )
            else:
                selected = candidates[:needed]
            if not selected:
                raise RuntimeError("SP-GA could not generate an unevaluated molecule")
            selected_scores = self.oracle(selected)
            population, population_scores = _rank(
                population + selected,
                population_scores + selected_scores,
                population_size,
            )

            if self.finish:
                break
