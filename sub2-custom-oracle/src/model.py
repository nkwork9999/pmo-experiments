from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

from src.oracle import Oracle


def fingerprint(smiles: str, n_bits: int = 1024):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    return AllChem.GetMorganGenerator(radius=2, fpSize=n_bits).GetFingerprint(mol)


def fp_array(fp, n_bits: int = 1024) -> np.ndarray:
    array = np.zeros(n_bits, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, array)
    return array


@dataclass
class TrainedModel:
    estimator: ExtraTreesRegressor
    train_smiles: list[str]
    train_fps: list
    def predict(self, smiles: str) -> float:
        return float(self.estimator.predict(fp_array(fingerprint(smiles))[None, :])[0])

    def max_similarity(self, smiles: str) -> float:
        return float(max(DataStructs.BulkTanimotoSimilarity(fingerprint(smiles), self.train_fps)))


def _scaffold(smiles: str) -> str:
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles)
    # Acyclic molecules have an empty Murcko scaffold. Keeping every such
    # molecule in one group makes a fold pathological, so use its canonical
    # structure as the most conservative available fallback.
    return scaffold or smiles


def train_model(
    smiles: list[str], targets: list[float], seed: int = 0
) -> tuple[TrainedModel, dict[str, float | int | str]]:
    if len(smiles) != len(targets):
        raise ValueError("smiles and targets must have the same length")
    rows: list[tuple[str, float, object]] = []
    for raw_smiles, target in zip(smiles, targets):
        mol = Chem.MolFromSmiles(str(raw_smiles))
        if mol is None or not np.isfinite(float(target)):
            continue
        canonical = Chem.MolToSmiles(mol, canonical=True)
        rows.append((canonical, float(target), fingerprint(canonical)))
    # Deduplicate before CV so identical structures cannot leak across folds.
    unique: dict[str, tuple[float, object]] = {}
    for smiles, target, fp in rows:
        unique[smiles] = (target, fp)
    smiles = list(unique)
    y = np.asarray([unique[s][0] for s in smiles])
    fps = [unique[s][1] for s in smiles]
    X = np.stack([fp_array(fp) for fp in fps])
    estimator = ExtraTreesRegressor(
        random_state=seed, n_estimators=300, min_samples_leaf=2,
        max_features="sqrt", n_jobs=-1,
    )
    groups = np.asarray([_scaffold(s) for s in smiles])
    folds = min(5, len(np.unique(groups)))
    if folds < 2:
        raise ValueError("at least two distinct molecular scaffolds are required")
    maes, r2s = [], []
    for train_idx, test_idx in GroupKFold(n_splits=folds).split(X, y, groups):
        fold_model = ExtraTreesRegressor(
            random_state=seed, n_estimators=300, min_samples_leaf=2,
            max_features="sqrt", n_jobs=-1,
        )
        fold_model.fit(X[train_idx], y[train_idx])
        prediction = fold_model.predict(X[test_idx])
        maes.append(mean_absolute_error(y[test_idx], prediction))
        if len(test_idx) >= 2:
            r2s.append(r2_score(y[test_idx], prediction))
    estimator.fit(X, y)
    metrics = {
        "n_samples": len(smiles),
        "folds": folds,
        "split": "scaffold",
        "mae_mean": float(np.mean(maes)),
        "mae_std": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
        "r2_mean": float(np.mean(r2s)) if r2s else float("nan"),
        "r2_std": float(np.std(r2s, ddof=1)) if len(r2s) > 1 else 0.0,
    }
    return TrainedModel(estimator, smiles, fps), metrics


class CustomPropertyOracle(Oracle):
    def __init__(self, model: TrainedModel, budget: int):
        super().__init__(budget)
        self.model = model

    def _score(self, canonical_smiles: str) -> float:
        return self.model.predict(canonical_smiles)


# Backward-compatible name for the original 42-sample prototype.
CustomT80Oracle = CustomPropertyOracle
