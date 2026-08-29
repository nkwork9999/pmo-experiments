"""Official frozen CLAMP critic with bounded score caching."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import sys

import numpy as np
import torch


class ClampCritic:
    def __init__(
        self,
        task_description: str,
        clamp_repo: str | Path,
        checkpoint_dir: str | Path,
        batch_size: int = 128,
        cache_size: int = 20000,
        device: str = "cpu",
    ):
        clamp_repo = Path(clamp_repo).resolve()
        if not (clamp_repo / "clamp" / "__init__.py").exists():
            raise FileNotFoundError(f"official CLAMP checkout not found: {clamp_repo}")
        if str(clamp_repo) not in sys.path:
            sys.path.insert(0, str(clamp_repo))
        import clamp

        self.task_description = task_description
        self.batch_size = int(batch_size)
        self.cache_size = int(cache_size)
        self.cache: OrderedDict[str, float] = OrderedDict()
        self.model = clamp.CLAMP(
            path_dir=str(Path(checkpoint_dir).resolve()), device=device
        )
        self.model.eval()

    def _remember(self, smiles: str, score: float) -> None:
        self.cache[smiles] = float(score)
        self.cache.move_to_end(smiles)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)

    def score(self, smiles: list[str]) -> np.ndarray:
        missing = list(dict.fromkeys(item for item in smiles if item not in self.cache))
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            with torch.inference_mode():
                values = self.model.forward_dense(
                    batch, [self.task_description]
                )[:, 0]
            for item, value in zip(batch, values.detach().cpu().numpy()):
                self._remember(item, float(value))
        output = []
        for item in smiles:
            value = self.cache[item]
            self.cache.move_to_end(item)
            output.append(value)
        return np.asarray(output, dtype=np.float64)

    @property
    def cached_count(self) -> int:
        return len(self.cache)
