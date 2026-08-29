# Practical Molecular Optimization experiments

Reproducible CPU experiments for budget-aware molecular optimization. This
repository contains an initial five-oracle PMO study and a TDC AqSolDB-derived
custom solubility oracle.

## Initial public result

- 5 optimization methods × 5 PMO oracles × 10 random seeds = 250 runs
- 1,000 unique valid oracle calls per run
- Methods: random screening, Graph GA, SMILES GA, CPU GPBO fallback, and SP-GA
- All 250 runs completed without a budget violation or failed unit
- SP-GA improved over Graph GA on Celecoxib rediscovery and GSK3B under the
  paired exploratory bootstrap analysis

The full result table, plots, and custom-oracle experiment are in
[the Japanese technical article](articles/01_pmo_benchmark_and_custom_oracle.md).

## MolLIBRA-G reproduction and AqSolDB stability study

- [MolLIBRA-G independent reproduction: 3 tasks × 5 seeds](official-pmo/articles/mol_libra_g_five_seed_reproduction_ja.md)
- [Machine-readable five-seed summary](official-pmo/results/mol-libra-g-3tasks-5seeds/five_seed_summary.json)
- [AqSolDB diversity and output-stability follow-up](articles/02_mollibra_aqsoldb_stability.md)
- [Editable seven-page draw.io source](articles/diagrams/mollibra-aqsoldb/mollibra_aqsoldb_results.drawio)
- [2026 benchmark selection audit](docs/benchmark-selection-2026.md)

> Status: this is an initial, reduced-budget study. It is not yet a full
> official PMO submission. The official-format 23-oracle experiment is the next
> stage.

## Repository layout

- `sub1-baseline/`: shared budget harness, five optimization methods, tests,
  result summaries, and figures
- `sub2-custom-oracle/`: AqSolDB solubility model, applicability-domain logic,
  tests, and initial GA experiment
- `articles/`: detailed write-up
- `official-pmo/`: upstream-compatible adapters, MolLIBRA-G reproduction,
  five-seed summaries, and resumable runners
- `supplementary/aqsoldb-stability/`: machine-readable custom-oracle stability
  summaries and the frozen evaluation plan
- `docs/superpowers/plans/`: implementation plan and audit trail

## Reproduce the initial benchmark

Python 3.11 and `uv` are recommended.

```bash
cd sub1-baseline
uv sync
uv run pytest -q
./scripts/run_grid.sh 1000 "0 1 2 3 4 5 6 7 8 9" \
  "screening graph_ga smiles_ga gpbo sp_ga"
uv run python -m pmo_benchmark.plot
```

The PMO activity oracles require the files documented in
`sub1-baseline/PATCHES.md`. Those large downloaded model files are deliberately
not stored in Git.

## Reproduce the custom oracle

```bash
cd sub2-custom-oracle
uv sync
uv run pytest -q
```

See `sub2-custom-oracle/README.md` for the training and optimization commands.

## Important limitations

- Only 5 of the official 23 PMO tasks were used in the initial study.
- The oracle budget was 1,000 rather than the official 10,000-call setting.
- `gpbo` is a scikit-learn CPU fallback, not a reproduction of official GPBO.
- The custom solubility oracle is a predictive model, not experimental proof
  that generated molecules are soluble or synthesizable.

## License and upstream

The benchmark builds on the open-source
[PMO `mol_opt` project](https://github.com/wenhao-gao/mol_opt) and PyTDC.
Upstream components retain their original licenses. A repository-level license
will be added after the intended publication license is confirmed.
