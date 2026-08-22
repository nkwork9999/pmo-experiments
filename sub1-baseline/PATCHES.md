# Compatibility and integration notes

- Official source: `wenhao-gao/mol_opt`, commit `2da631be85af8d10a2bb43f2de76a03171166190`.
- The repository is a shallow partial clone with a sparse checkout of `data`,
  `graph_ga`, `smiles_ga`, `gpbo`, `reinvent`, `screening`, and shared utilities.
  This avoids downloading unrelated multi-GB pretrained assets. No tracked
  official source file was modified.
- PyTDC 1.1.15 imports `pkg_resources`, removed by setuptools 81+. The local
  environment therefore pins `setuptools<81` (installed version 80.10.2).
- The official optimizers' oracle wrapper was not used because its budget check
  can admit one call beyond the cap and it does not emit the contract's trace.
  The method kernels are called through the local contract wrapper instead.
- Environment was previously ephemeral and unreproducible. Dependencies are now
  pinned in `pyproject.toml` and locked in `uv.lock`. Always run through
  `.venv/bin/python`.
- scikit-learn is pinned to 1.2.2. Newer versions silently return 0.0 for the
  GSK3B and JNK3 oracles. `tests/test_oracle_sanity.py` guards against this.
- The official SMILES GA imports NLTK for its context-free grammar, although
  NLTK was missing from the implementation plan's dependency list. It is now
  pinned through `pyproject.toml` so the official mutation code is reproducible.
- GPBO is the plan's scikit-learn CPU fallback, not the official optimizer. The
  official code requires GPyTorch and BoTorch in a Python 3.7-era environment;
  adding those dependencies would violate the compact shared environment. This
  fallback selects candidates from the fixed ZINC library and does not generate
  new molecules.
- The shared-harness SP-GA port was checked on GSK3B, seed 0, budget 1000.
  Graph GA reached AUC Top-10 0.3425 in 80.9 s; SP-GA reached 0.4670 in
  437.2 s. The proposed method reproduced the improvement but was about 5.4x
  slower because it generates four times as many offspring and refits 64 trees.
