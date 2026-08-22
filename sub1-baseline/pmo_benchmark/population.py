"""Shared initial population for every optimization method.

Method comparisons are only paired when a seed identifies the same starting
molecules, so optimizers must obtain their initial population through this
module rather than sampling independently.
"""

from __future__ import annotations

import gzip
from functools import lru_cache
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ZINC_PATH = ROOT / "external" / "mol_opt" / "data" / "zinc.txt.gz"


@lru_cache(maxsize=1)
def _zinc_tuple() -> tuple[str, ...]:
    with gzip.open(ZINC_PATH, "rt", encoding="utf-8") as handle:
        return tuple(line.strip().split()[0] for line in handle if line.strip())


def load_zinc() -> list[str]:
    return list(_zinc_tuple())


def initial_population(seed: int, size: int = 100) -> list[str]:
    molecules = _zinc_tuple()
    if size < 0:
        raise ValueError("size must be non-negative")
    if size > len(molecules):
        raise ValueError(f"size {size} exceeds ZINC population {len(molecules)}")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(molecules), size=size, replace=False)
    return [molecules[int(index)] for index in indices]
