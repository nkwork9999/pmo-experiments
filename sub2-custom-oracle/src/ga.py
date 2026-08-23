from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
from rdkit import Chem

from src.oracle import BudgetExhausted, Oracle

ALLOWED_ATOMS = (6, 6, 6, 7, 8, 9, 16, 17)


def _clean(mol) -> str | None:
    try:
        Chem.SanitizeMol(mol)
        if mol.GetNumAtoms() < 3 or mol.GetNumAtoms() > 70:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except (ValueError, RuntimeError):
        return None


def mutate(smiles: str, rng: random.Random) -> str | None:
    base = Chem.MolFromSmiles(smiles)
    if base is None:
        return None
    mol = Chem.RWMol(base)
    op = rng.choice(("replace", "add", "remove", "bond"))
    try:
        if op == "replace" and mol.GetNumAtoms():
            idx = rng.randrange(mol.GetNumAtoms())
            mol.ReplaceAtom(idx, Chem.Atom(rng.choice(ALLOWED_ATOMS)))
        elif op == "add" and mol.GetNumAtoms() < 70:
            idx = rng.randrange(mol.GetNumAtoms())
            new = mol.AddAtom(Chem.Atom(rng.choice(ALLOWED_ATOMS)))
            mol.AddBond(idx, new, Chem.BondType.SINGLE)
        elif op == "remove" and mol.GetNumAtoms() > 3:
            candidates = [a.GetIdx() for a in mol.GetAtoms() if a.GetDegree() == 1]
            if not candidates:
                return None
            mol.RemoveAtom(rng.choice(candidates))
        elif op == "bond" and mol.GetNumBonds():
            bond = rng.choice(list(mol.GetBonds()))
            bond.SetBondType(rng.choice((Chem.BondType.SINGLE, Chem.BondType.DOUBLE)))
        return _clean(mol)
    except (ValueError, RuntimeError):
        return None


def crossover(first: str, second: str, rng: random.Random) -> str | None:
    """Join random atoms from two parents; sanitization rejects invalid valence."""
    left, right = Chem.MolFromSmiles(first), Chem.MolFromSmiles(second)
    if left is None or right is None or left.GetNumAtoms() + right.GetNumAtoms() > 70:
        return None
    combo = Chem.CombineMols(left, right)
    mol = Chem.RWMol(combo)
    a = rng.randrange(left.GetNumAtoms())
    b = left.GetNumAtoms() + rng.randrange(right.GetNumAtoms())
    try:
        mol.AddBond(a, b, Chem.BondType.SINGLE)
        return _clean(mol)
    except (ValueError, RuntimeError):
        return None


def auc_top10(trace: list[tuple[int, str, float]], budget: int) -> float:
    """Normalized call-axis AUC, right-continuous top-10 mean, zero at call 0."""
    if budget <= 0 or not trace:
        return 0.0
    seen: list[float] = []
    area = 0.0
    for call_idx, _, score in trace:
        seen.append(score)
        area += float(np.mean(sorted(seen, reverse=True)[:10]))
    if len(trace) < budget:
        area += (budget - len(trace)) * float(np.mean(sorted(seen, reverse=True)[:10]))
    return area / budget


def optimize(oracle: Oracle, initial_smiles: list[str], seed: int, population_size: int = 60):
    rng = random.Random(seed)
    started = time.perf_counter()
    candidates = list(dict.fromkeys(initial_smiles))
    rng.shuffle(candidates)
    scores: dict[str, float] = {}

    def evaluate(smiles: str | None):
        if smiles is None or smiles in scores:
            return
        try:
            scores[smiles] = float(oracle(smiles))
        except BudgetExhausted:
            raise

    try:
        for smiles in candidates[:population_size]:
            evaluate(smiles)
        while oracle.n_calls < oracle.budget:
            ranked = sorted(scores, key=scores.get, reverse=True)
            parents = ranked[: max(10, min(population_size, len(ranked)))]
            if not parents:
                break
            child = None
            for _ in range(30):
                if rng.random() < 0.25 and len(parents) > 1:
                    child = crossover(*rng.sample(parents, 2), rng)
                else:
                    child = mutate(rng.choice(parents), rng)
                if child is not None and child not in scores:
                    break
            evaluate(child)
    except BudgetExhausted:
        pass
    return scores, time.perf_counter() - started
