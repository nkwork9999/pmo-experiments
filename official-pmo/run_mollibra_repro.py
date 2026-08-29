"""Resumable paired MolLIBRA-G / GraphGA experiment launcher."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import yaml
from rdkit import Chem
from tdc import Oracle
from tdc.generation import MolGen

TASK_DESCRIPTIONS = {
    "jnk3": "Inhibition of c-Jun N-terminal kinase 3",
    "gsk3b": "Inhibition of glycogen synthase kinase-3-beta",
    "celecoxib_rediscovery": "Inhibition of cyclooxygenase-2",
}

METHODS = ("graph_ga_paired", "mol_libra_g")


def _canonical(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, canonical=True)


def initial_manifest(path: Path, seed: int, size: int = 10) -> Path:
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("seed") != seed or len(payload.get("smiles", [])) != size:
            raise ValueError(f"existing initial manifest is incompatible: {path}")
        return path
    frame = MolGen(name="ZINC").get_data()
    source = frame["smiles"].tolist()
    rng = np.random.default_rng(seed)
    selected: list[str] = []
    seen: set[str] = set()
    for index in rng.permutation(len(source)):
        smiles = _canonical(source[int(index)])
        if smiles is None or smiles in seen:
            continue
        seen.add(smiles)
        selected.append(smiles)
        if len(selected) == size:
            break
    if len(selected) != size:
        raise RuntimeError("could not sample enough unique valid ZINC molecules")
    payload = {
        "seed": seed,
        "size": size,
        "source": "PyTDC MolGen(name='ZINC')",
        "smiles": selected,
        "smiles_sha256": hashlib.sha256(
            "\n".join(selected).encode("utf-8")
        ).hexdigest(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _load_method(upstream: Path, method: str):
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    if method == "mol_libra_g":
        from main.mol_libra_g.run import MolLIBRA_G_Optimizer

        return MolLIBRA_G_Optimizer
    if method == "graph_ga_paired":
        from main.graph_ga_paired.run import PairedGraphGAOptimizer

        return PairedGraphGAOptimizer
    raise ValueError(method)


def _config(
    upstream: Path,
    method: str,
    oracle_name: str,
    seed: int,
    budget: int,
    initial_path: Path,
    run_dir: Path,
    clamp_repo: Path,
    clamp_checkpoint: Path,
) -> dict:
    path = upstream / "main" / method / "hparams_default.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config.update(
        {
            "budget": budget,
            "oracle_name": oracle_name,
            "task_description": TASK_DESCRIPTIONS[oracle_name],
            "initial_smiles_path": str(initial_path.resolve()),
            "checkpoint_path": str((run_dir / "state.pkl").resolve()),
            "progress_path": str((run_dir / "progress.jsonl").resolve()),
            "resource_path": str((run_dir / "resources.json").resolve()),
            "clamp_repo": str(clamp_repo.resolve()),
            "clamp_checkpoint_dir": str(clamp_checkpoint.resolve()),
        }
    )
    return config


def _args(run_dir: Path, budget: int):
    return argparse.Namespace(
        n_jobs=1,
        smi_file=None,
        max_oracle_calls=budget,
        freq_log=100,
        output_dir=str(run_dir.resolve()),
        log_results=False,
        pickle_directory=None,
    )


def run_unit(
    upstream: Path,
    experiment_root: Path,
    method: str,
    oracle_name: str,
    seed: int,
    budget: int,
    clamp_repo: Path,
    clamp_checkpoint: Path,
) -> None:
    initial_path = initial_manifest(
        experiment_root / "initial" / f"seed_{seed}.json", seed
    )
    run_dir = (
        experiment_root
        / "runs"
        / method
        / oracle_name
        / f"seed_{seed}"
        / f"budget_{budget}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    config = _config(
        upstream,
        method,
        oracle_name,
        seed,
        budget,
        initial_path,
        run_dir,
        clamp_repo,
        clamp_checkpoint,
    )
    config_path = run_dir / "run_config.json"
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    resource_path = run_dir / "resources.json"
    if resource_path.exists():
        resources = json.loads(resource_path.read_text(encoding="utf-8"))
        if resources.get("status") == "complete" and resources.get(
            "oracle_calls"
        ) == budget:
            print(f"SKIP complete {method} {oracle_name} seed={seed}", flush=True)
            return

    optimizer_class = _load_method(upstream, method)
    optimizer = optimizer_class(args=_args(run_dir, budget))
    # Upstream PMO declares Oracle(mol_buffer={}), so separate Oracle instances
    # otherwise share one mutable dictionary inside a long-lived launcher.
    # Always detach the run before the first evaluator call.
    optimizer.oracle.mol_buffer = {}
    optimizer.oracle.last_log = 0
    if len(optimizer.oracle) != 0:
        raise RuntimeError("PMO oracle buffer isolation failed")
    evaluator = Oracle(name=oracle_name)
    print(
        f"RUN {method} oracle={oracle_name} seed={seed} budget={budget}",
        flush=True,
    )
    optimizer.optimize(evaluator, config, seed=seed)


def write_comparison(experiment_root: Path, budget: int) -> Path:
    rows: list[dict] = []
    runs_root = experiment_root / "runs"
    if runs_root.exists():
        for path in runs_root.glob(f"*/*/seed_*/budget_{budget}/resources.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("status") == "complete":
                rows.append(payload)
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        grouped.setdefault((row["method"], row["oracle"]), []).append(
            float(row["top10_auc_pmo"])
        )
    summary = []
    for (method, oracle_name), values in sorted(grouped.items()):
        summary.append(
            {
                "method": method,
                "oracle": oracle_name,
                "n": len(values),
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "values": values,
            }
        )
    output = experiment_root / f"comparison_budget_{budget}.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--clamp-repo", type=Path, required=True)
    parser.add_argument("--clamp-checkpoint", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument(
        "--oracles", nargs="+", choices=tuple(TASK_DESCRIPTIONS), default=("jnk3",)
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=(0,))
    parser.add_argument("--budget", type=int, default=1000)
    args = parser.parse_args()

    upstream = args.upstream.resolve()
    for method in args.methods:
        if not (upstream / "main" / method / "run.py").exists():
            raise FileNotFoundError(
                f"install official-pmo/main/{method} into upstream first"
            )
    for oracle_name in args.oracles:
        for seed in args.seeds:
            for method in args.methods:
                run_unit(
                    upstream=upstream,
                    experiment_root=args.experiment_root.resolve(),
                    method=method,
                    oracle_name=oracle_name,
                    seed=seed,
                    budget=args.budget,
                    clamp_repo=args.clamp_repo.resolve(),
                    clamp_checkpoint=args.clamp_checkpoint.resolve(),
                )
                write_comparison(args.experiment_root.resolve(), args.budget)


if __name__ == "__main__":
    main()
