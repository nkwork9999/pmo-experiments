"""Resumable launcher for the official 23-oracle PMO grid."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ORACLES = [
    "jnk3",
    "gsk3b",
    "celecoxib_rediscovery",
    "troglitazone_rediscovery",
    "thiothixene_rediscovery",
    "albuterol_similarity",
    "mestranol_similarity",
    "isomers_c7h8n2o2",
    "isomers_c9h10n2o2pf2cl",
    "median1",
    "median2",
    "osimertinib_mpo",
    "fexofenadine_mpo",
    "ranolazine_mpo",
    "perindopril_mpo",
    "amlodipine_mpo",
    "sitagliptin_mpo",
    "zaleplon_mpo",
    "valsartan_smarts",
    "deco_hop",
    "scaffold_hop",
    "qed",
    "drd2",
]
SEEDS = [0, 1, 2, 3, 5]


def _is_complete(path: Path, budget: int) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        payload = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError):
        return False
    if not isinstance(payload, dict) or len(payload) != budget:
        return False
    call_indices = [value[1] for value in payload.values()]
    return sorted(call_indices) == list(range(1, budget + 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=10_000)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--oracles", nargs="+", default=ORACLES)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    output = upstream / "main" / "sp_ga" / "results"
    output.mkdir(parents=True, exist_ok=True)

    failures: list[tuple[str, int, int]] = []
    for oracle in args.oracles:
        for seed in args.seeds:
            result = output / f"results_sp_ga_{oracle}_{seed}.yaml"
            if _is_complete(result, args.budget):
                print(f"SKIP {oracle} seed={seed}: {result.name}", flush=True)
                continue
            command = [
                sys.executable,
                "-c",
                "from run import main; main('sp_ga', 'qed')",
                "--oracles",
                oracle,
                "--seed",
                str(seed),
                "--max_oracle_calls",
                str(args.budget),
                "--n_jobs",
                str(args.n_jobs),
                "--wandb",
                "disabled",
            ]
            print(f"RUN  {oracle} seed={seed}", flush=True)
            completed = subprocess.run(command, cwd=upstream, check=False)
            if completed.returncode != 0:
                failures.append((oracle, seed, completed.returncode))
                print(
                    f"FAIL {oracle} seed={seed} rc={completed.returncode}",
                    flush=True,
                )
    if failures:
        raise SystemExit(f"failed units: {failures}")


if __name__ == "__main__":
    main()
