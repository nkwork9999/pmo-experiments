from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, Descriptors
from tdc.single_pred import ADME

from src.ga import auc_top10, optimize
from src.model import CustomPropertyOracle, train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="Solubility_AqSolDB")
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    root = Path(__file__).resolve().parents[1]
    frame = ADME(name=args.dataset).get_data()
    if len(frame) < 1000:
        raise ValueError(f"{args.dataset} has only {len(frame)} rows; at least 1000 required")
    model, metrics = train_model(frame["Drug"].tolist(), frame["Y"].tolist())
    artifacts = root / "artifacts"
    artifacts.mkdir(exist_ok=True)
    (artifacts / "cv_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    summaries = []
    all_ranked = []
    oracle_name = args.dataset.lower()
    for seed in args.seeds:
        oracle = CustomPropertyOracle(model, args.budget)
        scores, wall_sec = optimize(oracle, model.train_smiles, seed)
        out = root / "results" / "naive_ga" / oracle_name / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        oracle.write_trace(out / "trace.csv")
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        top = ranked[:10]
        summary = {
            "method": "naive_ga", "oracle": oracle_name, "seed": seed,
            "budget": args.budget, "auc_top10": auc_top10(oracle.trace, args.budget),
            "top1": top[0][1], "top10_mean": sum(x[1] for x in top) / len(top),
            "n_calls": oracle.n_calls, "wall_sec": wall_sec,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        summaries.append(summary)
        for rank, (smiles, score) in enumerate(top, 1):
            mol = Chem.MolFromSmiles(smiles)
            all_ranked.append({
                "seed": seed, "rank": rank, "smiles": smiles, "score": score,
                "max_train_similarity": model.max_similarity(smiles),
                "mol_wt": Descriptors.MolWt(mol), "logp": Descriptors.MolLogP(mol),
                "heavy_atoms": Descriptors.HeavyAtomCount(mol),
            })
    results = root / "results"
    results.mkdir(exist_ok=True)
    summary_path = results / "summary_all.csv"
    new_rows = pd.DataFrame(summaries)
    if summary_path.exists():
        previous = pd.read_csv(summary_path)
        keys = set(zip(new_rows.method, new_rows.oracle, new_rows.seed, new_rows.budget))
        keep = [
            (row.method, row.oracle, row.seed, row.budget) not in keys
            for row in previous.itertuples()
        ]
        new_rows = pd.concat([previous.loc[keep], new_rows], ignore_index=True)
    new_rows.to_csv(summary_path, index=False)
    ranked_frame = pd.DataFrame(all_ranked)
    ranked_frame.to_csv(artifacts / "top_molecules.csv", index=False)
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    unique = ranked_frame.drop_duplicates("smiles").sort_values("score", ascending=False).head(12)
    mols = [Chem.MolFromSmiles(s) for s in unique.smiles]
    legends = [f"score={r.score:.2f} sim={r.max_train_similarity:.2f}" for r in unique.itertuples()]
    Draw.MolsToGridImage(mols, molsPerRow=3, subImgSize=(350, 250), legends=legends).save(figures / "top_molecules.png")
    print(json.dumps({"dataset": args.dataset, "cv": metrics, "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
