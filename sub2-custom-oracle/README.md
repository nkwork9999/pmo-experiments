# PMO custom solubility oracle

Python 3.11 / `uv` project implementing a budgeted cached molecular oracle,
a score-preserving TDC adapter, and a model trained on TDC
`Solubility_AqSolDB` data. The property model uses radius-2, 1024-bit Morgan
fingerprints and an Extra Trees regressor, and is optimized by a simple RDKit
genetic algorithm.

```bash
uv sync --python 3.11
.venv/bin/pytest -q
.venv/bin/python -m scripts.run_experiment \
  --budget 1000 --seeds 0 1 2
```

The data is downloaded through PyTDC. The initial experiment uses 9,982 rows,
five-fold Murcko scaffold cross-validation, and three optimization seeds. The
recorded cross-validation result is MAE 1.299 ± 0.136 and R² 0.426 ± 0.324.

The optimizer starts from training molecules, so its best molecule can be a
rediscovered training example. The included applicability-domain gate is tested
but has not yet been wired into the recorded optimization. Treat the result as
an engineering demonstration, not evidence of experimentally improved
solubility.
