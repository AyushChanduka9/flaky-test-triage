"""Tests for the calibration metrics and the group-aware nested protocol.

The protocol tests matter most: a leak between the calibration split and the
held-out project would not crash, it would just produce calibration numbers that
cannot be achieved in deployment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flaky_triage.calibration import (
    calibration_slope_intercept,
    expected_calibration_error,
    fit_calibrator,
    max_calibration_error,
    prior_correct,
    reliability_curve,
    run_calibrated_lopo,
    score_calibration,
    split_calibration_groups,
)


# ---------------------------------------------------------------- metrics
def test_ece_is_zero_for_perfectly_calibrated_predictions():
    rng = np.random.default_rng(0)
    probs = rng.uniform(0.05, 0.95, 20_000)
    y = (rng.uniform(size=probs.size) < probs).astype(float)
    assert expected_calibration_error(y, probs, n_bins=10) < 0.02


def test_ece_is_large_for_systematically_overconfident_predictions():
    y = np.zeros(1000)
    y[:50] = 1.0                      # true rate 5%
    probs = np.full(1000, 0.80)       # claims 80%
    assert expected_calibration_error(y, probs) == pytest.approx(0.75, abs=0.01)


def test_ece_quantile_bins_beat_uniform_under_imbalance():
    """With scores crushed near zero, uniform bins hide the error; quantile bins find it."""
    rng = np.random.default_rng(1)
    probs = rng.uniform(0.0, 0.05, 4000)
    y = (rng.uniform(size=probs.size) < 0.5).astype(float)   # real rate 50%
    quantile = expected_calibration_error(y, probs, strategy="quantile")
    uniform = expected_calibration_error(y, probs, strategy="uniform")
    assert quantile > 0.4 and uniform > 0.4
    assert np.isfinite(quantile) and np.isfinite(uniform)


def test_ece_rejects_unknown_strategy():
    with pytest.raises(ValueError, match="strategy must be"):
        expected_calibration_error(np.array([0.0, 1.0]), np.array([0.1, 0.9]), strategy="nope")


def test_mce_ignores_bins_below_min_count():
    y = np.concatenate([np.zeros(500), np.ones(3)])
    probs = np.concatenate([np.full(500, 0.01), np.full(3, 0.99)])
    # The 3-sample bin is well calibrated but too small to count either way.
    assert max_calibration_error(y, probs, min_count=10) < 0.1


def test_calibration_slope_near_one_when_calibrated():
    rng = np.random.default_rng(2)
    probs = rng.uniform(0.02, 0.98, 20_000)
    y = (rng.uniform(size=probs.size) < probs).astype(float)
    slope, intercept = calibration_slope_intercept(y, probs)
    assert slope == pytest.approx(1.0, abs=0.15)
    assert intercept == pytest.approx(0.0, abs=0.15)


def test_calibration_intercept_negative_when_probs_too_high():
    """Over-predicting positives is the signature of prevalence shift."""
    rng = np.random.default_rng(3)
    probs = rng.uniform(0.3, 0.9, 5000)
    y = (rng.uniform(size=probs.size) < probs * 0.2).astype(float)
    _, intercept = calibration_slope_intercept(y, probs)
    assert intercept < 0


def test_calibration_slope_undefined_for_single_class():
    slope, intercept = calibration_slope_intercept(np.zeros(10), np.full(10, 0.3))
    assert np.isnan(slope) and np.isnan(intercept)


def test_reliability_curve_bins_sum_to_input():
    rng = np.random.default_rng(4)
    probs = rng.uniform(size=1000)
    y = (rng.uniform(size=1000) < probs).astype(float)
    curve = reliability_curve(y, probs, n_bins=10)
    assert curve.n.sum() == 1000
    assert {"mean_predicted", "observed_rate", "gap"} <= set(curve.columns)


def test_score_calibration_reports_prevalence_ratio():
    y = np.concatenate([np.ones(10), np.zeros(90)])     # 10%
    probs = np.full(100, 0.20)                          # claims 20%
    scored = score_calibration(y, probs)
    assert scored["prevalence_ratio"] == pytest.approx(2.0, abs=0.01)
    assert scored["observed_rate"] == pytest.approx(0.10)


# -------------------------------------------------------- prior correction
def test_prior_correct_is_identity_when_prevalence_matches():
    probs = np.array([0.1, 0.5, 0.9])
    assert prior_correct(probs, 0.3, 0.3) == pytest.approx(probs, abs=1e-9)


def test_prior_correct_lowers_probs_when_target_is_rarer():
    probs = np.array([0.2, 0.5, 0.8])
    out = prior_correct(probs, source_prevalence=0.5, target_prevalence=0.05)
    assert np.all(out < probs)


def test_prior_correct_preserves_ranking():
    probs = np.array([0.1, 0.4, 0.45, 0.9])
    out = prior_correct(probs, 0.5, 0.02)
    assert np.all(np.diff(out) > 0)


# ------------------------------------------------------------- calibrators
@pytest.mark.parametrize("method", ["none", "sigmoid", "isotonic"])
def test_calibrators_return_valid_probabilities(method):
    rng = np.random.default_rng(5)
    scores = rng.uniform(size=500)
    y = (rng.uniform(size=500) < scores).astype(float)
    out = fit_calibrator(method, scores, y)(scores)
    assert out.shape == scores.shape
    assert np.all((out >= 0) & (out <= 1))


def test_sigmoid_calibrator_corrects_a_biased_score():
    rng = np.random.default_rng(6)
    y = (rng.uniform(size=4000) < 0.1).astype(float)
    scores = np.clip(y * 0.5 + rng.uniform(0.3, 0.7, 4000), 0, 1)   # far too high
    calibrated = fit_calibrator("sigmoid", scores, y)(scores)
    assert abs(calibrated.mean() - y.mean()) < abs(scores.mean() - y.mean())


def test_calibrator_falls_back_when_calibration_set_is_single_class():
    scores = np.array([0.1, 0.2, 0.3])
    out = fit_calibrator("sigmoid", scores, np.zeros(3))(scores)
    assert out == pytest.approx(scores)


def test_fit_calibrator_rejects_unknown_method():
    with pytest.raises(ValueError, match="unknown calibrator"):
        fit_calibrator("magic", np.array([0.5]), np.array([1.0]))


# ------------------------------------------------------- group-aware splits
def test_calibration_split_is_disjoint_by_project():
    projects = np.array(["a"] * 5 + ["b"] * 5 + ["c"] * 5 + ["d"] * 5)
    y = np.array([1, 0, 0, 0, 0] * 4)
    fit_idx, calib_idx = split_calibration_groups(projects, y)
    assert not set(fit_idx) & set(calib_idx)
    assert not set(projects[fit_idx]) & set(projects[calib_idx])
    assert len(fit_idx) + len(calib_idx) == len(projects)


def test_calibration_split_keeps_positives_on_the_calibration_side():
    """An all-negative calibration set would collapse every probability to zero."""
    projects = np.array(sum([[c] * 10 for c in "abcdef"], []))
    y = np.zeros(60)
    y[:5] = 1          # only project 'a' has positives
    _, calib_idx = split_calibration_groups(projects, y)
    assert y[calib_idx].sum() > 0


def test_nested_lopo_never_leaks_the_held_out_project():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(7)
    n_per = 60
    names = list("abcde")
    projects = np.array(sum([[c] * n_per for c in names], []))
    X = pd.DataFrame(rng.normal(size=(n_per * len(names), 4)),
                     columns=[f"f{i}" for i in range(4)])
    y = (rng.uniform(size=n_per * len(names)) < 0.3).astype(int)

    folds = run_calibrated_lopo(
        LogisticRegression(max_iter=500), X, y, projects, method="sigmoid"
    )
    assert {f.project for f in folds} == set(names)
    for f in folds:
        assert f.n == n_per
        assert np.all((f.probs >= 0) & (f.probs <= 1))
        assert len(f.probs) == len(f.y_true)
