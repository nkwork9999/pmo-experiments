import numpy as np
import pytest

from pmo_benchmark.metrics import auc_top_k, top_k_curve


def test_known_top2_curve_and_auc() -> None:
    # Hand calculation: curve = [0, 1, .75, .75, .75].  Trapezoids are
    # .5, .875, .75, .75; normalized sum = 2.875 / 4 = .71875.
    scores = [1.0, 0.5, 0.25]
    np.testing.assert_allclose(top_k_curve(scores, budget=4, k=2), [0, 1, .75, .75, .75])
    assert auc_top_k(scores, budget=4, k=2) == pytest.approx(0.71875)


def test_rejects_more_calls_than_budget() -> None:
    with pytest.raises(ValueError):
        top_k_curve([0.1, 0.2], budget=1)
