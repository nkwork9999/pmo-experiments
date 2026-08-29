"""MolLIBRA-G optimizer adapter for the upstream PMO API."""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
import warnings

import numpy as np
import torch
from scipy.stats import ConstantInputWarning, spearmanr

from main.optimizer import BaseOptimizer

from .checkpoint import load_checkpoint, save_checkpoint
from .clamp_critic import ClampCritic
from .core import pre_evaluate, update_gp_weights
from .fingerprints import FingerprintBank, FingerprintConfig
from .gp import fit_predict_critics
from .graph_ops import generate_offspring
from .metrics import callwise_top10_auc, pmo_top_auc
from .resources import ResourceMonitor


def _load_initial_smiles(path: str | Path, expected: int) -> list[str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    smiles = payload["smiles"] if isinstance(payload, dict) else payload
    if len(smiles) != expected or len(set(smiles)) != expected:
        raise ValueError(f"initial manifest must contain {expected} unique molecules")
    return list(smiles)


def _append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


class MolLIBRA_G_Optimizer(BaseOptimizer):
    def __init__(self, args=None):
        super().__init__(args)
        self.model_name = "mol_libra_g"

    def _checkpoint_state(
        self,
        scored_smiles: list[str],
        scored_scores: list[float],
        candidate_pool: list[str],
        gp_weights: np.ndarray,
        rng: np.random.Generator,
        signature: dict,
    ) -> dict:
        return {
            "signature": signature,
            "scored_smiles": scored_smiles,
            "scored_scores": scored_scores,
            "candidate_pool": candidate_pool,
            "gp_weights": gp_weights,
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "local_rng_state": rng.bit_generator.state,
        }

    def _restore(
        self, payload: dict, rng: np.random.Generator, signature: dict
    ) -> tuple[list[str], list[float], list[str], np.ndarray]:
        if payload["signature"] != signature:
            raise ValueError("checkpoint configuration does not match this run")
        scored_smiles = list(payload["scored_smiles"])
        scored_scores = [float(item) for item in payload["scored_scores"]]
        self.oracle.mol_buffer = {
            smiles: [score, index]
            for index, (smiles, score) in enumerate(
                zip(scored_smiles, scored_scores), start=1
            )
        }
        self.oracle.last_log = len(scored_smiles) // self.oracle.freq_log * self.oracle.freq_log
        random.setstate(payload["python_random_state"])
        np.random.set_state(payload["numpy_random_state"])
        torch.set_rng_state(payload["torch_random_state"])
        rng.bit_generator.state = payload["local_rng_state"]
        return (
            scored_smiles,
            scored_scores,
            list(payload["candidate_pool"]),
            np.asarray(payload["gp_weights"], dtype=float),
        )

    def _optimize(self, oracle, config):
        self.oracle.assign_evaluator(oracle)
        if int(config["n_batch"]) != 1:
            raise ValueError("paper reproduction currently requires n_batch=1")
        if int(config["budget"]) != int(self.oracle.max_oracle_calls):
            raise ValueError("config budget and PMO oracle budget differ")

        output_dir = Path(self.args.output_dir)
        checkpoint_path = Path(config["checkpoint_path"])
        progress_path = Path(config["progress_path"])
        resource_path = Path(config["resource_path"])
        signature = {
            key: config[key]
            for key in (
                "budget",
                "n_init",
                "n_elite",
                "n_pairs",
                "n_siblings",
                "n_batch",
                "n_cand",
                "mutation_rate",
                "fingerprint_size",
                "gp_maxiter",
                "task_description",
            )
        }
        signature["seed"] = int(self.seed)
        signature["oracle"] = str(config["oracle_name"])
        output_dir.mkdir(parents=True, exist_ok=True)
        monitor = ResourceMonitor(resource_path).start()
        status = "failed"
        scored_smiles: list[str] = []
        scored_scores: list[float] = []
        candidate_pool: list[str] = []
        gp_weights = np.full(6, 1.0 / 6.0, dtype=float)
        rng = np.random.default_rng(self.seed)
        final_metrics: dict = {}

        try:
            checkpoint = load_checkpoint(checkpoint_path)
            if checkpoint is None:
                initial = _load_initial_smiles(
                    config["initial_smiles_path"], int(config["n_init"])
                )
                scored_scores = [float(item) for item in self.oracle(initial)]
                scored_smiles = list(initial)
            else:
                (
                    scored_smiles,
                    scored_scores,
                    candidate_pool,
                    gp_weights,
                ) = self._restore(checkpoint, rng, signature)
                print(
                    f"RESUME {config['oracle_name']} seed={self.seed} "
                    f"calls={len(scored_smiles)}",
                    flush=True,
                )

            critic = ClampCritic(
                task_description=config["task_description"],
                clamp_repo=config["clamp_repo"],
                checkpoint_dir=config["clamp_checkpoint_dir"],
                batch_size=int(config["clamp_batch_size"]),
                cache_size=max(int(config["cache_size"]), 20000),
                device="cpu",
            )
            bank = FingerprintBank(
                FingerprintConfig(
                    size=int(config["fingerprint_size"]),
                    cache_size=int(config["cache_size"]),
                )
            )

            while len(scored_smiles) < int(config["budget"]):
                iteration_started = time.perf_counter()
                offspring = generate_offspring(
                    scored_smiles=scored_smiles,
                    scored_scores=scored_scores,
                    current_candidates=candidate_pool,
                    n_elite=int(config["n_elite"]),
                    n_pairs=int(config["n_pairs"]),
                    n_siblings=int(config["n_siblings"]),
                    mutation_rate=float(config["mutation_rate"]),
                    rng=rng,
                )
                candidates = list(dict.fromkeys(candidate_pool + offspring))
                if not candidates:
                    raise RuntimeError("GraphGA produced no novel valid candidates")

                scored_clamp = critic.score(scored_smiles)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConstantInputWarning)
                    rho = float(spearmanr(scored_scores, scored_clamp).statistic)
                if not np.isfinite(rho):
                    rho = 0.0
                candidate_clamp = critic.score(candidates)
                predictions = fit_predict_critics(
                    bank=bank,
                    train_smiles=scored_smiles,
                    train_scores=scored_scores,
                    candidate_smiles=candidates,
                    maxiter=int(config["gp_maxiter"]),
                )
                ranked, critic_order = pre_evaluate(
                    candidates=candidates,
                    clamp_scores=candidate_clamp,
                    rho=rho,
                    predictions=predictions,
                    gp_weights=gp_weights,
                    rng=rng,
                )
                selected = ranked[0]
                selected_index = candidates.index(selected)
                selected_score = float(self.oracle([selected])[0])
                gp_weights = update_gp_weights(
                    weights=gp_weights,
                    selected_index=selected_index,
                    observed_score=selected_score,
                    predictions=predictions,
                )
                scored_smiles.append(selected)
                scored_scores.append(selected_score)
                candidate_pool = ranked[1 : 1 + int(config["n_cand"])]

                calls = len(scored_smiles)
                if calls % int(config["progress_every"]) == 0 or calls == int(
                    config["budget"]
                ):
                    payload = {
                        "calls": calls,
                        "iteration_seconds": time.perf_counter() - iteration_started,
                        "offspring_count": len(offspring),
                        "candidate_count": len(candidates),
                        "candidate_pool_count": len(candidate_pool),
                        "rho": rho,
                        "selected_critic": critic_order[0],
                        "selected_smiles": selected,
                        "selected_score": selected_score,
                        "gp_weights": gp_weights.tolist(),
                        "top10_auc_callwise": callwise_top10_auc(scored_scores),
                        "top10_auc_pmo": pmo_top_auc(scored_scores),
                        "fingerprint_cache": bank.cache_info(),
                        "clamp_cache": critic.cached_count,
                        **monitor.snapshot(),
                    }
                    _append_jsonl(progress_path, payload)
                    print(
                        f"MOLLIBRA {config['oracle_name']} seed={self.seed} "
                        f"calls={calls} pmo_auc={payload['top10_auc_pmo']:.4f} "
                        f"rho={rho:.3f} iter={payload['iteration_seconds']:.1f}s "
                        f"rss={payload['current_rss_bytes']/2**30:.2f}GiB",
                        flush=True,
                    )

                if calls % int(config["checkpoint_every"]) == 0 or calls == int(
                    config["budget"]
                ):
                    save_checkpoint(
                        checkpoint_path,
                        self._checkpoint_state(
                            scored_smiles,
                            scored_scores,
                            candidate_pool,
                            gp_weights,
                            rng,
                            signature,
                        ),
                    )

            final_metrics = {
                "oracle_calls": len(scored_smiles),
                "top10_auc_callwise": callwise_top10_auc(scored_scores),
                "top10_auc_pmo": pmo_top_auc(scored_scores),
                "final_gp_weights": gp_weights.tolist(),
            }
            status = "complete"
        finally:
            if scored_smiles:
                save_checkpoint(
                    checkpoint_path,
                    self._checkpoint_state(
                        scored_smiles,
                        scored_scores,
                        candidate_pool,
                        gp_weights,
                        rng,
                        signature,
                    ),
                )
            monitor.stop(
                {
                    "status": status,
                    "method": self.model_name,
                    "oracle": config["oracle_name"],
                    "seed": int(self.seed),
                    **final_metrics,
                }
            )
