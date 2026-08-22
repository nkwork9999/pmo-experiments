from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import rdBase
from tdc import Oracle

from .metrics import auc_top_k
from .methods import available, get_method
from .oracle import BudgetedOracle

ROOT = Path(__file__).resolve().parents[1]
ORACLES = ["qed", "drd2", "gsk3b", "jnk3", "celecoxib_rediscovery"]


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
    evaluator = Oracle(name=oracle_name)
    start = time.perf_counter()
    with BudgetedOracle(evaluator, budget, out_dir / "trace.csv") as oracle:
        get_method(method)(oracle, seed)
    return summarize(method, oracle_name, seed, budget, out_dir, time.perf_counter() - start)


def rebuild_summary() -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in (ROOT / "results").glob("*/*/seed*/budget*/summary.json")]
    columns = ["method", "oracle", "seed", "budget", "auc_top10", "top1", "top10_mean", "n_calls", "wall_sec"]
    frame = pd.DataFrame(rows, columns=columns).sort_values(["budget", "oracle", "method", "seed"])
    frame.to_csv(ROOT / "results" / "summary_all.csv", index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=available())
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
