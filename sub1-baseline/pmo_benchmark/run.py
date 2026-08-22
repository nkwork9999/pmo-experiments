from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from tdc import Oracle

from .metrics import auc_top_k
from .oracle import BudgetedOracle
from .population import initial_population, load_zinc

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "external" / "mol_opt"
ORACLES = ["qed", "drd2", "gsk3b", "jnk3", "celecoxib_rediscovery"]


def run_screening(oracle: BudgetedOracle, molecules: list[str], rng: np.random.Generator) -> None:
    for idx in rng.permutation(len(molecules)):
        if oracle.exhausted:
            return
        oracle(molecules[int(idx)])


def run_graph_ga(oracle: BudgetedOracle, molecules: list[str], rng: np.random.Generator) -> None:
    sys.path.insert(0, str(OFFICIAL))
    from joblib import Parallel, delayed
    from main.graph_ga.run import make_mating_pool, reproduce

    def seeded_reproduce(mating_pool: list, mutation_rate: float, child_seed: int):
        random.seed(child_seed)
        np.random.seed(child_seed)
        return reproduce(mating_pool, mutation_rate)

    population_size, offspring_size, mutation_rate = 100, 50, 0.01
    initial = rng.choice(molecules, population_size, replace=False).tolist()
    population = [m for s in initial if (m := Chem.MolFromSmiles(s)) is not None]
    scores = oracle.score_many([Chem.MolToSmiles(m) for m in population])
    stagnant = 0
    while not oracle.exhausted:
        before = oracle.n_calls
        mating_pool = make_mating_pool(population, scores, offspring_size)
        child_seeds = rng.integers(0, 2**31 - 1, size=offspring_size)
        children = Parallel(n_jobs=min(8, offspring_size), prefer="threads")(
            delayed(seeded_reproduce)(mating_pool, mutation_rate, int(s)) for s in child_seeds
        )
        candidates: dict[str, Chem.Mol] = {}
        for mol in population + children:
            if mol is None:
                continue
            try:
                Chem.SanitizeMol(mol)
                candidates[Chem.MolToSmiles(mol)] = mol
            except Exception:
                continue
        candidate_mols = list(candidates.values())
        candidate_scores = oracle.score_many([Chem.MolToSmiles(mol) for mol in candidate_mols])
        ranked = sorted(zip(candidate_scores, candidate_mols), key=lambda x: x[0], reverse=True)
        population = [m for _, m in ranked[:population_size]]
        scores = [s for s, _ in ranked[:population_size]]
        stagnant = stagnant + 1 if oracle.n_calls == before else 0
        if stagnant >= 5:
            # Re-seed half the population; this preserves GA evolution while
            # preventing duplicate-only generations from hanging below budget.
            fresh = rng.choice(molecules, population_size // 2, replace=False)
            population = population[: population_size // 2] + [Chem.MolFromSmiles(s) for s in fresh]
            scores = scores[: population_size // 2] + oracle.score_many(list(fresh))
            population = population[: len(scores)]
            stagnant = 0


def summarize(method: str, oracle_name: str, seed: int, budget: int, out_dir: Path, wall: float) -> dict:
    trace = pd.read_csv(out_dir / "trace.csv")
    scores = trace["score"].astype(float).tolist()
    top = sorted(scores, reverse=True)
    summary = {
        "method": method,
        "oracle": oracle_name,
        "seed": seed,
        "budget": budget,
        "auc_top10": auc_top_k(scores, budget, 10),
        "top1": top[0] if top else 0.0,
        "top10_mean": float(np.mean(top[:10])) if top else 0.0,
        "n_calls": len(scores),
        "wall_sec": wall,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    contract_dir = out_dir.parent
    shutil.copy2(out_dir / "trace.csv", contract_dir / "trace.csv")
    shutil.copy2(out_dir / "summary.json", contract_dir / "summary.json")
    return summary


def run_one(method: str, oracle_name: str, seed: int, budget: int, force: bool = False) -> dict:
    out_dir = ROOT / "results" / method / oracle_name / f"seed{seed}" / f"budget{budget}"
    # The budget suffix prevents the 10k run from overwriting the required 1k result.
    summary_path = out_dir / "summary.json"
    if summary_path.exists() and not force:
        return json.loads(summary_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    molecules = load_zinc()
    evaluator = Oracle(name=oracle_name)
    start = time.perf_counter()
    with BudgetedOracle(evaluator, budget, out_dir / "trace.csv") as oracle:
        if method == "screening":
            run_screening(oracle, molecules, rng)
        elif method == "graph_ga":
            run_graph_ga(oracle, molecules, rng)
        else:
            raise ValueError(f"unsupported method: {method}")
    return summarize(method, oracle_name, seed, budget, out_dir, time.perf_counter() - start)


def rebuild_summary() -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in (ROOT / "results").glob("*/*/seed*/budget*/summary.json")]
    columns = ["method", "oracle", "seed", "budget", "auc_top10", "top1", "top10_mean", "n_calls", "wall_sec"]
    frame = pd.DataFrame(rows, columns=columns).sort_values(["budget", "oracle", "method", "seed"])
    frame.to_csv(ROOT / "results" / "summary_all.csv", index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["screening", "graph_ga"])
    parser.add_argument("--oracles", nargs="+", default=ORACLES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--budgets", nargs="+", type=int, default=[1000])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    rdBase.DisableLog("rdApp.error")
    for budget in args.budgets:
        for oracle_name in args.oracles:
            for method in args.methods:
                for seed in args.seeds:
                    print(json.dumps(run_one(method, oracle_name, seed, budget, args.force)))
                    rebuild_summary()


if __name__ == "__main__":
    main()
