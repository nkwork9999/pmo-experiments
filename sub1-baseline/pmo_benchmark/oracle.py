from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import numpy as np
from rdkit import Chem


class BudgetedOracle:
    """Canonicalizing, caching oracle wrapper implementing CONTRACT.md."""

    def __init__(self, oracle: Callable[[str], float], budget: int, trace_path: Path):
        self.oracle = oracle
        self.budget = budget
        self.trace_path = trace_path
        self.cache: dict[str, float] = {}
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = trace_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh)
        self._writer.writerow(["call_idx", "smiles", "score"])
        self._fh.flush()

    @property
    def n_calls(self) -> int:
        return len(self.cache)

    @property
    def exhausted(self) -> bool:
        return self.n_calls >= self.budget

    def __call__(self, smiles: str) -> float:
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            return 0.0
        canonical = Chem.MolToSmiles(mol, canonical=True)
        if canonical in self.cache:
            return self.cache[canonical]
        if self.exhausted:
            raise StopIteration("oracle budget exhausted")
        score = float(self.oracle(canonical))
        self.cache[canonical] = score
        self._writer.writerow([self.n_calls, canonical, score])
        self._fh.flush()
        return score

    def score_many(self, smiles_list: list[str]) -> list[float]:
        """Score a batch while preserving per-SMILES call accounting."""
        canonical: list[str | None] = []
        pending: list[str] = []
        pending_set: set[str] = set()
        remaining = self.budget - self.n_calls
        for smiles in smiles_list:
            mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
            can = Chem.MolToSmiles(mol, canonical=True) if mol is not None else None
            canonical.append(can)
            if can is not None and can not in self.cache and can not in pending_set and len(pending) < remaining:
                pending.append(can)
                pending_set.add(can)
        if pending:
            raw = self.oracle(pending)
            values = [float(raw)] if np.isscalar(raw) else [float(x) for x in raw]
            if len(values) != len(pending):
                raise RuntimeError("oracle returned the wrong batch length")
            for can, score in zip(pending, values):
                self.cache[can] = score
                self._writer.writerow([self.n_calls, can, score])
                self._fh.flush()
        return [0.0 if can is None or can not in self.cache else self.cache[can] for can in canonical]

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "BudgetedOracle":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
