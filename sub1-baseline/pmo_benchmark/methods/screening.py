"""Random-order screening baseline over the fixed ZINC library."""

from __future__ import annotations

import numpy as np

from ..oracle import BudgetedOracle
from ..population import load_zinc


def run(oracle: BudgetedOracle, seed: int) -> None:
    molecules = load_zinc()
    rng = np.random.default_rng(seed)
    for index in rng.permutation(len(molecules)):
        if oracle.exhausted:
            return
        oracle(molecules[int(index)])
