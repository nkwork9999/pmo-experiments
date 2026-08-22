"""Registry for optimization methods in the shared PMO harness."""

from __future__ import annotations

from typing import Callable

from ..oracle import BudgetedOracle
from . import gpbo, graph_ga, screening, smiles_ga, sp_ga


MethodFn = Callable[[BudgetedOracle, int], None]

_REGISTRY: dict[str, MethodFn] = {
    "screening": screening.run,
    "graph_ga": graph_ga.run,
    "smiles_ga": smiles_ga.run,
    "gpbo": gpbo.run,
    "sp_ga": sp_ga.run,
}


def available() -> list[str]:
    return sorted(_REGISTRY)


def get_method(name: str) -> MethodFn:
    if name not in _REGISTRY:
        raise KeyError(f"unknown method: {name}. available: {available()}")
    return _REGISTRY[name]
