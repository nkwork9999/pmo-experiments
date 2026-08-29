from pathlib import Path

import numpy as np
import torch

from main.mol_libra_g.checkpoint import load_checkpoint, save_checkpoint
from main.mol_libra_g.core import pre_evaluate, update_gp_weights
from main.mol_libra_g.gp import CriticPredictions, TanimotoKernel
from main.mol_libra_g.metrics import callwise_top10_auc, pmo_top_auc


def predictions(ei):
    ei = np.asarray(ei, dtype=float)
    return CriticPredictions(
        names=("a", "b"),
        mean=np.asarray([[0.2, 0.8], [0.5, 0.1]]),
        variance=np.full((2, 2), 0.1),
        expected_improvement=ei,
    )


def test_tanimoto_kernel_matches_hand_calculation():
    kernel = TanimotoKernel()
    x = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.double)
    y = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.double)
    assert torch.allclose(
        kernel.forward(x, y), torch.tensor([[1 / 3]], dtype=torch.double)
    )


def test_pre_evaluate_uses_clamp_when_rho_is_one():
    ranked, critics = pre_evaluate(
        ["a", "b"],
        np.asarray([0.1, 0.9]),
        rho=1.0,
        predictions=predictions([[0.9, 0.1], [0.2, 0.8]]),
        gp_weights=np.asarray([0.5, 0.5]),
        rng=np.random.default_rng(0),
    )
    assert ranked == ["b", "a"]
    assert critics == [-1, -1]


def test_pre_evaluate_uses_selected_gp_when_clamp_disabled():
    ranked, critics = pre_evaluate(
        ["a", "b"],
        np.asarray([0.9, 0.1]),
        rho=-1.0,
        predictions=predictions([[0.1, 0.9], [0.8, 0.2]]),
        gp_weights=np.asarray([1.0, 0.0]),
        rng=np.random.default_rng(1),
    )
    assert ranked == ["b", "a"]
    assert critics == [0, 0]


def test_predictive_likelihood_favors_closer_gp():
    updated = update_gp_weights(
        np.asarray([0.5, 0.5]),
        selected_index=0,
        observed_score=0.21,
        predictions=predictions([[0.1, 0.2], [0.2, 0.1]]),
    )
    assert updated[0] > updated[1]
    assert np.isclose(updated.sum(), 1.0)


def test_metrics_are_bounded():
    scores = [0.1, 0.2, 0.3, 0.4]
    assert 0.1 <= callwise_top10_auc(scores) <= 0.4
    assert 0.1 <= pmo_top_auc(scores, freq_log=2) <= 0.4


def test_checkpoint_round_trip(tmp_path: Path):
    path = tmp_path / "state.pkl"
    save_checkpoint(path, {"signature": {"seed": 0}, "values": [1, 2]})
    payload = load_checkpoint(path)
    assert payload["signature"] == {"seed": 0}
    assert payload["values"] == [1, 2]
