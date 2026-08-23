import pytest

from pmo_benchmark.stats import paired_bootstrap


def test_identical_series_show_no_difference():
    values = [0.1, 0.2, 0.3, 0.4, 0.5]
    result = paired_bootstrap(values, values, n_resamples=2000, seed=0)
    assert result["mean_diff"] == pytest.approx(0.0)
    assert result["ci_low"] <= 0.0 <= result["ci_high"]
    assert result["p_value"] > 0.5


def test_clear_improvement_is_detected():
    baseline = [0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19]
    proposed = [value + 0.20 for value in baseline]
    result = paired_bootstrap(baseline, proposed, n_resamples=2000, seed=0)
    assert result["mean_diff"] == pytest.approx(0.20, abs=1e-6)
    assert result["ci_low"] > 0.0
    assert result["p_value"] < 0.05


def test_noisy_tie_is_not_declared_significant():
    baseline = [0.30, 0.50, 0.20, 0.60, 0.40]
    proposed = [0.55, 0.25, 0.45, 0.35, 0.42]
    result = paired_bootstrap(baseline, proposed, n_resamples=2000, seed=0)
    assert result["ci_low"] < 0.0 < result["ci_high"]


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        paired_bootstrap([0.1, 0.2], [0.1], n_resamples=100, seed=0)
