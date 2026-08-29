# Official PMO adapter

This directory contains SP-GA and the independent MolLIBRA-G reproduction in
the layout required by the upstream
[`wenhao-gao/mol_opt`](https://github.com/wenhao-gao/mol_opt) contribution
guide.

## Install into an upstream checkout

Copy `main/sp_ga` into the upstream repository and add this branch to its root
`run.py` method dispatch:

```python
elif args.method == "sp_ga":
    from main.sp_ga.run import SP_GA_Optimizer as Optimizer
```

The upstream `BaseOptimizer` also imports `rd_filters`. If it is not already
installed, use the upstream project recommended package:

```bash
uv pip install --python .venv/bin/python \
  "git+https://github.com/PatWalters/rd_filters.git@11a3b31f5b3669834bb916d8ed4422e69e455211"
```

Then run one smoke test:

The current upstream root script hard-codes methods in its `__main__` block, so
invoke its public `main` function for a smoke test:

```bash
python -c "from run import main; main('sp_ga', 'qed')" \
  --oracles qed --seed 0 --max_oracle_calls 200 \
  --wandb disabled --n_jobs -1
```

The official experiment uses the 23 task names in `run_23_oracles.py`, five
seeds per task, and 10,000 oracle calls per seed. Each task/seed is launched as
an isolated subprocess and an existing result YAML is skipped, so the grid can
be safely resumed.

```bash
python official-pmo/run_23_oracles.py \
  --upstream sub1-baseline/external/mol_opt
```

## MolLIBRA-G paper reproduction

Read `REPRODUCIBILITY.md` before interpreting a score. The paper specifies the
search algorithm but omits several fingerprint and GP settings; all concrete
assumptions are listed there.

Create the isolated environment:

```bash
cd official-pmo
uv sync --group dev
```

The lock file fixes CLIP, MHNreact, `rd_filters`, BoTorch, PyTDC and
scikit-learn 1.2.2. The old scikit-learn version is required to load the public
TDC JNK3/GSK3B oracle pickles.

Copy `main/mol_libra_g` and `main/graph_ga_paired` into the upstream `main/`
directory. Then launch the first paired run:

```bash
uv run python run_mollibra_repro.py \
  --upstream ../sub1-baseline/external/mol_opt \
  --experiment-root ./experiments \
  --clamp-repo ../shared/external/clamp \
  --clamp-checkpoint ../shared/models/clamp_clip \
  --oracles jnk3 --seeds 0 --budget 1000
```

The launcher gives both methods the same persisted ten-molecule ZINC manifest.
MolLIBRA-G writes an atomic checkpoint every ten calls and records wall time,
CPU time, RSS, swap delta, both AUC calculations, critic weights and progress.
Completed units are skipped on rerun.

After JNK3 seed 0 completes, use the requested three-task, five-seed grid:

```bash
uv run python run_mollibra_repro.py \
  --upstream ../sub1-baseline/external/mol_opt \
  --experiment-root ./experiments \
  --clamp-repo ../shared/external/clamp \
  --clamp-checkpoint ../shared/models/clamp_clip \
  --oracles jnk3 gsk3b celecoxib_rediscovery \
  --seeds 0 1 2 3 4 --budget 1000
```
