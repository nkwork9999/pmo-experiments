"""Aggregate the paired five-seed MolLIBRA-G reproduction study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics


TASKS = ("jnk3", "gsk3b", "celecoxib_rediscovery")
METHODS = ("graph_ga_paired", "mol_libra_g")
SEEDS = tuple(range(5))

# MolLIBRA arXiv:2602.07002v1, Table 1, PMO-1K Top-10 AUC, n=5.
# graph_ga_paired is a fairness control and is not an exact reproduction of the
# historical Graph GA column; the values are retained only as context.
PAPER = {
    "graph_ga_paired": {
        "jnk3": (0.301, 0.071),
        "gsk3b": (0.523, 0.047),
        "celecoxib_rediscovery": (0.424, 0.049),
    },
    "mol_libra_g": {
        "jnk3": (0.376, 0.156),
        "gsk3b": (0.520, 0.056),
        "celecoxib_rediscovery": (0.418, 0.029),
    },
}


def reconstructed_progress_wall(path: Path) -> float | None:
    """Return a lower-bound wall time summed across append-only resume segments."""
    if not path.exists():
        return None
    maxima: list[float] = []
    segment_max = 0.0
    previous = -1.0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = float(json.loads(line)["wall_seconds"])
        if previous >= 0.0 and value < previous:
            maxima.append(segment_max)
            segment_max = 0.0
        segment_max = max(segment_max, value)
        previous = value
    if previous >= 0.0:
        maxima.append(segment_max)
    return sum(maxima) if maxima else None


def load_run(root: Path, method: str, task: str, seed: int) -> dict | None:
    run_dir = root / "runs" / method / task / f"seed_{seed}" / "budget_1000"
    resource_path = run_dir / "resources.json"
    if not resource_path.exists():
        return None
    payload = json.loads(resource_path.read_text(encoding="utf-8"))
    if payload.get("status") != "complete" or payload.get("oracle_calls") != 1000:
        return None
    wall = float(payload["wall_seconds"])
    wall_source = "resources_exact"
    if method == "mol_libra_g":
        reconstructed = reconstructed_progress_wall(run_dir / "progress.jsonl")
        if reconstructed is not None and reconstructed > wall:
            wall = reconstructed
            wall_source = "progress_segments_lower_bound"
    return {
        "method": method,
        "task": task,
        "seed": seed,
        "score": float(payload["top10_auc_pmo"]),
        "wall_seconds": wall,
        "wall_source": wall_source,
        "cpu_seconds_last_segment": float(payload["cpu_seconds"]),
        "peak_rss_bytes": int(payload["peak_rss_bytes"]),
        "resource_path": str(resource_path),
    }


def aggregate(root: Path, allow_partial: bool = False) -> dict:
    runs: list[dict] = []
    missing: list[dict] = []
    for method in METHODS:
        for task in TASKS:
            for seed in SEEDS:
                run = load_run(root, method, task, seed)
                if run is None:
                    missing.append({"method": method, "task": task, "seed": seed})
                else:
                    runs.append(run)
    if missing and not allow_partial:
        raise RuntimeError(f"incomplete experiment matrix: {missing}")

    groups: list[dict] = []
    for method in METHODS:
        for task in TASKS:
            selected = [r for r in runs if r["method"] == method and r["task"] == task]
            values = [r["score"] for r in selected]
            if not values:
                continue
            mean = statistics.fmean(values)
            sample_std = statistics.stdev(values) if len(values) > 1 else None
            paper_mean, paper_std = PAPER[method][task]
            lower, upper = paper_mean - paper_std, paper_mean + paper_std
            groups.append(
                {
                    "method": method,
                    "task": task,
                    "n": len(values),
                    "values": values,
                    "mean": mean,
                    "sample_std": sample_std,
                    "paper_mean": paper_mean,
                    "paper_std": paper_std,
                    "paper_one_sd_interval": [lower, upper],
                    "mean_within_paper_one_sd": lower <= mean <= upper,
                    "mean_minus_paper_mean": mean - paper_mean,
                    "wall_seconds_sum": sum(r["wall_seconds"] for r in selected),
                    "wall_seconds_mean": statistics.fmean(r["wall_seconds"] for r in selected),
                    "peak_rss_bytes_max": max(r["peak_rss_bytes"] for r in selected),
                }
            )

    paired: list[dict] = []
    for task in TASKS:
        differences = []
        for seed in SEEDS:
            scores = {
                r["method"]: r["score"]
                for r in runs
                if r["task"] == task and r["seed"] == seed
            }
            if set(scores) == set(METHODS):
                differences.append(scores["mol_libra_g"] - scores["graph_ga_paired"])
        if differences:
            paired.append(
                {
                    "task": task,
                    "n": len(differences),
                    "mol_libra_minus_graph_ga": differences,
                    "mean_difference": statistics.fmean(differences),
                    "sample_std_difference": (
                        statistics.stdev(differences) if len(differences) > 1 else None
                    ),
                    "mol_libra_wins": sum(value > 0 for value in differences),
                }
            )
    return {
        "schema_version": 1,
        "criterion": "local five-seed mean lies within paper mean plus/minus one paper SD",
        "paper_source": "https://arxiv.org/html/2602.07002#S5.T1",
        "complete": not missing,
        "missing": missing,
        "runs": runs,
        "groups": groups,
        "paired": paired,
        "caveats": [
            "graph_ga_paired is a same-initialization fairness control, not the paper's historical Graph GA implementation",
            "mol_libra_g is a paper-faithful independent implementation because author-omitted settings are unavailable",
            "wall time reconstructed from progress segments is a lower bound when a run was interrupted between log points",
        ],
    }


def markdown(summary: dict) -> str:
    lines = [
        "# MolLIBRA-G five-seed summary",
        "",
        f"Complete matrix: **{summary['complete']}**",
        "",
        "| Method | Task | n | Local mean ± SD | Paper mean ± SD | In paper ±1 SD? | Max RSS GiB | Wall h |",
        "|---|---|---:|---:|---:|:---:|---:|---:|",
    ]
    for row in summary["groups"]:
        local_sd = "—" if row["sample_std"] is None else f"{row['sample_std']:.4f}"
        lines.append(
            f"| {row['method']} | {row['task']} | {row['n']} | "
            f"{row['mean']:.4f} ± {local_sd} | "
            f"{row['paper_mean']:.3f} ± {row['paper_std']:.3f} | "
            f"{'yes' if row['mean_within_paper_one_sd'] else 'no'} | "
            f"{row['peak_rss_bytes_max'] / 2**30:.2f} | "
            f"{row['wall_seconds_sum'] / 3600:.2f} |"
        )
    lines.extend(["", "## Paired MolLIBRA-G minus Graph GA", ""])
    for row in summary["paired"]:
        sd = "—" if row["sample_std_difference"] is None else f"{row['sample_std_difference']:.4f}"
        lines.append(
            f"- {row['task']}: {row['mean_difference']:.4f} ± {sd}; "
            f"wins {row['mol_libra_wins']}/{row['n']}"
        )
    lines.extend(["", "## Caveats", ""])
    lines.extend(f"- {item}" for item in summary["caveats"])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    summary = aggregate(args.experiment_root.resolve(), args.allow_partial)
    json_path = args.experiment_root / "five_seed_summary.json"
    md_path = args.experiment_root / "five_seed_summary.md"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(markdown(summary), encoding="utf-8")
    print(json_path)
    print(md_path)


if __name__ == "__main__":
    main()
