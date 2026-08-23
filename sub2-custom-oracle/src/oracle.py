from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

from rdkit import Chem


class BudgetExhausted(RuntimeError):
    """Raised before evaluating a new valid molecule beyond the call budget."""


class Oracle(ABC):
    """Budgeted, canonical-SMILES-cached scalar molecular oracle."""

    def __init__(self, budget: int):
        if budget < 0:
            raise ValueError("budget must be non-negative")
        self.budget = budget
        self.n_calls = 0
        self.cache: dict[str, float] = {}
        self.trace: list[tuple[int, str, float]] = []

    @abstractmethod
    def _score(self, canonical_smiles: str) -> float:
        pass

    @staticmethod
    def canonicalize(smiles: str) -> str | None:
        if not isinstance(smiles, str) or not smiles.strip():
            return None
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None

    def _call_one(self, smiles: str) -> float:
        canonical = self.canonicalize(smiles)
        if canonical is None:
            return 0.0
        if canonical in self.cache:
            return self.cache[canonical]
        if self.n_calls >= self.budget:
            raise BudgetExhausted(f"oracle budget exhausted ({self.budget})")
        score = float(self._score(canonical))
        self.n_calls += 1
        self.cache[canonical] = score
        self.trace.append((self.n_calls, canonical, score))
        return score

    def __call__(self, smiles: str | list[str]) -> float | list[float]:
        if isinstance(smiles, str):
            return self._call_one(smiles)
        if not isinstance(smiles, list):
            raise TypeError("smiles must be a string or list of strings")
        return [self._call_one(item) for item in smiles]

    def write_trace(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["call_idx", "smiles", "score"])
            writer.writerows(self.trace)


class FunctionOracle(Oracle):
    def __init__(self, function, budget: int):
        super().__init__(budget)
        self.function = function

    def _score(self, canonical_smiles: str) -> float:
        return float(self.function(canonical_smiles))


class TDCOracle(FunctionOracle):
    """Apply the common accounting contract without altering a tdc.Oracle score."""

    def __init__(self, name: str, budget: int):
        from tdc import Oracle as TDC

        self.name = name
        self.tdc_oracle = TDC(name=name)
        super().__init__(self.tdc_oracle, budget)
