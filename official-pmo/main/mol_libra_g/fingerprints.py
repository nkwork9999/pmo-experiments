"""Six molecular representations used by MolLIBRA-G."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from skfp.fingerprints import (
    AvalonFingerprint,
    ECFPFingerprint,
    MAPFingerprint,
    PharmacophoreFingerprint,
)

FINGERPRINT_NAMES = (
    "ecfp",
    "fcfp",
    "avalon",
    "pharmacophore",
    "map",
    "boc",
)


def canonicalize(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, canonical=True)


@dataclass(frozen=True)
class FingerprintConfig:
    size: int = 2048
    cache_size: int = 5000


class FingerprintBank:
    """Compute and LRU-cache the six paper fingerprint families."""

    def __init__(self, config: FingerprintConfig = FingerprintConfig()):
        self.config = config
        size = config.size
        self._encoders = {
            "ecfp": ECFPFingerprint(
                fp_size=size,
                radius=2,
                count=False,
                include_chirality=False,
                n_jobs=1,
            ),
            "fcfp": ECFPFingerprint(
                fp_size=size,
                radius=2,
                use_pharmacophoric_invariants=True,
                count=False,
                include_chirality=False,
                n_jobs=1,
            ),
            "avalon": AvalonFingerprint(
                fp_size=size,
                count=False,
                n_jobs=1,
            ),
            "pharmacophore": PharmacophoreFingerprint(
                variant="folded",
                min_points=2,
                max_points=3,
                fp_size=size,
                use_3D=False,
                count=False,
                n_jobs=1,
            ),
            "map": MAPFingerprint(
                fp_size=size,
                radius=2,
                include_chirality=False,
                count=False,
                n_jobs=1,
                random_state=0,
            ),
        }
        self._cache: dict[str, OrderedDict[str, np.ndarray]] = {
            name: OrderedDict() for name in FINGERPRINT_NAMES
        }

    @staticmethod
    def _boc(smiles: str) -> np.ndarray:
        vector = np.zeros(128, dtype=np.float32)
        for char in smiles:
            code = ord(char)
            if code < 128:
                vector[code] += 1.0
        return vector

    def _remember(self, name: str, smiles: str, value: np.ndarray) -> None:
        cache = self._cache[name]
        cache[smiles] = np.asarray(value, dtype=np.float32)
        cache.move_to_end(smiles)
        while len(cache) > self.config.cache_size:
            cache.popitem(last=False)

    def transform(self, name: str, smiles: list[str]) -> np.ndarray:
        if name not in self._cache:
            raise KeyError(f"unknown fingerprint: {name}")
        cache = self._cache[name]
        # Keep the complete request in a transient mapping.  A single GP batch can
        # be larger than the bounded LRU cache, so looking rows up in the cache
        # after inserting every missing value can evict an item from this same
        # request before it is returned.
        unique = list(dict.fromkeys(smiles))
        resolved: dict[str, np.ndarray] = {}
        missing = []
        for item in unique:
            if item in cache:
                resolved[item] = cache[item]
                cache.move_to_end(item)
            else:
                missing.append(item)
        if missing:
            if name == "boc":
                encoded = np.stack([self._boc(item) for item in missing])
            else:
                encoded = np.asarray(
                    self._encoders[name].transform(missing), dtype=np.float32
                )
            for item, vector in zip(missing, encoded):
                value = np.asarray(vector, dtype=np.float32)
                resolved[item] = value
                self._remember(name, item, value)
        return np.stack([resolved[item] for item in smiles]).astype(
            np.float32, copy=False
        )

    def cache_info(self) -> dict[str, int]:
        return {name: len(cache) for name, cache in self._cache.items()}
