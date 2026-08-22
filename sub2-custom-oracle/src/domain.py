"""予測器の適用範囲から外れた候補を減点する。

最適化は予測器の穴を突く。訓練分布から遠い分子で高得点が出たとき、
それは物性の改善ではなく外挿の誤りである。
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem import DataStructs


def fingerprint_matrix(smiles_list: list[str]) -> np.ndarray:
    rows = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        rows.append(np.array(fp, dtype=np.uint8))
    return np.vstack(rows)


def _max_tanimoto(smiles: str, training_fps: np.ndarray) -> float:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0
    query = np.array(
        AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048), dtype=np.uint8
    )
    intersection = training_fps @ query
    union = training_fps.sum(axis=1) + query.sum() - intersection
    union = np.where(union == 0, 1, union)
    return float((intersection / union).max())


def applicability_penalty(
    smiles: str, training_fps: np.ndarray, limits: dict
) -> float:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.0
    if Descriptors.MolWt(mol) > limits["max_mol_weight"]:
        return 0.0
    if Descriptors.MolLogP(mol) > limits["max_logp"]:
        return 0.0
    similarity = _max_tanimoto(smiles, training_fps)
    if similarity >= limits["min_similarity"]:
        return 1.0
    return float(similarity / limits["min_similarity"])
