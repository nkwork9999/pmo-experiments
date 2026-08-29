"""Paired GraphGA control using the exact MolLIBRA-G initialization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from main.optimizer import BaseOptimizer
from main.mol_libra_g.graph_ops import generate_offspring
from main.mol_libra_g.metrics import callwise_top10_auc, pmo_top_auc
from main.mol_libra_g.resources import ResourceMonitor


class PairedGraphGAOptimizer(BaseOptimizer):
    def __init__(self, args=None):
        super().__init__(args)
        self.model_name = "graph_ga_paired"

    def _optimize(self, oracle, config):
        self.oracle.assign_evaluator(oracle)
        initial_payload = json.loads(
            Path(config["initial_smiles_path"]).read_text(encoding="utf-8")
        )
        initial = initial_payload["smiles"]
        if len(initial) != int(config["n_init"]):
            raise ValueError("paired initial manifest length mismatch")
        monitor = ResourceMonitor(config["resource_path"]).start()
        rng = np.random.default_rng(self.seed)
        scores = [float(item) for item in self.oracle(initial)]
        smiles = list(initial)
        status = "failed"
        final_metrics: dict = {}
        try:
            while len(smiles) < int(config["budget"]):
                children = generate_offspring(
                    scored_smiles=smiles,
                    scored_scores=scores,
                    current_candidates=[],
                    n_elite=int(config["n_elite"]),
                    n_pairs=int(config["n_pairs"]),
                    n_siblings=int(config["n_siblings"]),
                    mutation_rate=float(config["mutation_rate"]),
                    rng=rng,
                )
                remaining = int(config["budget"]) - len(smiles)
                children = children[:remaining]
                if not children:
                    raise RuntimeError("paired GraphGA produced no novel children")
                child_scores = [float(item) for item in self.oracle(children)]
                smiles.extend(children)
                scores.extend(child_scores)
                if len(smiles) % int(config["progress_every"]) == 0 or len(
                    smiles
                ) == int(config["budget"]):
                    print(
                        f"PAIRED-GA {config['oracle_name']} seed={self.seed} "
                        f"calls={len(smiles)} pmo_auc={pmo_top_auc(scores):.4f}",
                        flush=True,
                    )
            final_metrics = {
                "oracle_calls": len(smiles),
                "top10_auc_callwise": callwise_top10_auc(scores),
                "top10_auc_pmo": pmo_top_auc(scores),
            }
            status = "complete"
        finally:
            monitor.stop(
                {
                    "status": status,
                    "method": self.model_name,
                    "oracle": config["oracle_name"],
                    "seed": int(self.seed),
                    **final_metrics,
                }
            )
