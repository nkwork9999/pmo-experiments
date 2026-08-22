"""Gaussian-process Bayesian optimization over the fixed ZINC library.

This CPU fallback does not generate molecules. It ranks unseen library members
by an upper-confidence-bound acquisition function over Morgan fingerprints.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, DotProduct, WhiteKernel

from ..oracle import BudgetedOracle
from ..population import initial_population, load_zinc


INITIAL_SIZE = 100
BATCH_SIZE = 20
CANDIDATE_POOL = 2000
EXPLORATION = 1.0
FP_SIZE = 1024


def _fingerprints(smiles_list: list[str]) -> np.ndarray:
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_SIZE)
    rows = np.zeros((len(smiles_list), FP_SIZE), dtype=np.float32)
    for row, smiles in enumerate(smiles_list):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is not None:
            rows[row] = np.asarray(generator.GetFingerprint(molecule), dtype=np.float32)
    return rows


def run(oracle: BudgetedOracle, seed: int) -> None:
    rng = np.random.default_rng(seed)
    library = load_zinc()
    observed = initial_population(seed, size=INITIAL_SIZE)
    observed_set = set(observed)
    scores = oracle.score_many(observed)
    kernel = ConstantKernel(1.0) * DotProduct() + WhiteKernel(1e-3)

    while not oracle.exhausted:
        model = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            random_state=seed,
        )
        model.fit(_fingerprints(observed), np.asarray(scores))

        pool: list[str] = []
        target_size = min(CANDIDATE_POOL, len(library) - len(observed_set))
        while len(pool) < target_size:
            index = int(rng.integers(0, len(library)))
            candidate = library[index]
            if candidate not in observed_set and candidate not in pool:
                pool.append(candidate)
        if not pool:
            return

        mean, std = model.predict(_fingerprints(pool), return_std=True)
        batch_size = min(BATCH_SIZE, oracle.budget - oracle.n_calls, len(pool))
        order = np.argsort(-(mean + EXPLORATION * std))[:batch_size]
        selected = [pool[int(position)] for position in order]
        selected_scores = oracle.score_many(selected)
        observed.extend(selected)
        scores.extend(selected_scores)
        observed_set.update(selected)
