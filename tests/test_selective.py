"""Tests for selective prediction.

The load-bearing property is that a *useful* abstention signal lowers risk on the
retained set while an *uninformative* one does not. If that distinction broke, the
whole stage would report success regardless of whether abstention worked.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flaky_triage.selective import (
    ABSTENTION_SIGNALS,
    aurc,
    brier_risk,
    confidence_signal,
    conformal_coverage_gap,
    ensemble_variance_signal,
    error_at_budget,
    novelty_signal,
    project_gate_curve,
    random_signal,
    risk_coverage_curve,
    run_selective_lopo,
    selective_risk_at,
)


# ------------------------------------------------------------------ risks
def test_brier_risk_is_zero_for_exact_predictions():
    y = np.array([0.0, 1.0, 1.0, 0.0])
    assert brier_risk(y, y) == pytest.approx(0.0)


def test_brier_risk_is_one_for_maximally_wrong_predictions():
    assert brier_risk(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)


def test_error_at_budget_is_zero_when_top_scores_are_all_positive():
    y = np.concatenate([np.ones(5), np.zeros(95)])
    probs = np.concatenate([np.full(5, 0.99), np.full(95, 0.01)])
    assert error_at_budget(y, probs, budget_frac=0.05) == pytest.approx(0.0)


def test_error_at_budget_is_one_when_top_scores_are_all_negative():
    y = np.concatenate([np.zeros(5), np.ones(95)])
    probs = np.concatenate([np.full(5, 0.99), np.full(95, 0.01)])
    assert error_at_budget(y, probs, budget_frac=0.05) == pytest.approx(1.0)


# --------------------------------------------------------- risk-coverage
def test_risk_falls_when_abstention_signal_is_informative():
    """A signal that marks exactly the wrong predictions must reduce risk."""
    rng = np.random.default_rng(0)
    n = 1000
    y = (rng.uniform(size=n) < 0.3).astype(float)
    probs = np.where(y == 1, 0.8, 0.2)
    wrong = rng.choice(n, size=200, replace=False)
    probs[wrong] = 1 - probs[wrong]          # corrupt 20%
    signal = np.zeros(n)
    signal[wrong] = 1.0                      # an oracle abstention signal

    curve = risk_coverage_curve(y, probs, signal)
    assert selective_risk_at(curve, 0.8) < selective_risk_at(curve, 1.0)


def test_risk_is_flat_for_an_uninformative_signal():
    rng = np.random.default_rng(1)
    n = 4000
    y = (rng.uniform(size=n) < 0.3).astype(float)
    probs = rng.uniform(size=n)
    curve = risk_coverage_curve(y, probs, random_signal(n))
    assert selective_risk_at(curve, 0.5) == pytest.approx(
        selective_risk_at(curve, 1.0), abs=0.03
    )


def test_risk_coverage_abstains_in_signal_order():
    y = np.array([1.0, 0.0, 0.0, 0.0])
    probs = np.array([0.9, 0.1, 0.1, 0.1])
    signal = np.array([0.0, 0.0, 0.0, 9.0])      # last one dropped first
    curve = risk_coverage_curve(y, probs, signal, coverages=(1.0, 0.75))
    assert curve.n_kept.tolist() == [4, 3]
    assert curve.n_abstained.tolist() == [0, 1]


def test_positive_retention_exposes_abstaining_on_positives():
    """Risk can fall purely because the positives were dropped."""
    y = np.concatenate([np.ones(10), np.zeros(90)])
    probs = np.full(100, 0.1)
    signal = np.concatenate([np.ones(10), np.zeros(90)])   # drop every positive first
    curve = risk_coverage_curve(y, probs, signal, coverages=(1.0, 0.9))
    assert curve.positive_retention.iloc[0] == pytest.approx(1.0)
    assert curve.positive_retention.iloc[1] == pytest.approx(0.0)
    # Risk improved, but the retained set contains none of what we care about.
    assert curve.risk.iloc[1] < curve.risk.iloc[0]


def test_risk_coverage_rejects_unknown_risk():
    with pytest.raises(ValueError, match="unknown risk"):
        risk_coverage_curve(np.array([1.0]), np.array([0.5]), np.array([0.0]), risk="nope")


def test_aurc_lower_for_better_curve():
    good = pd.DataFrame({"coverage": [1.0, 0.5], "risk": [0.2, 0.05]})
    bad = pd.DataFrame({"coverage": [1.0, 0.5], "risk": [0.2, 0.2]})
    assert aurc(good) < aurc(bad)


def test_aurc_handles_degenerate_curves():
    assert np.isnan(aurc(pd.DataFrame({"coverage": [], "risk": []})))
    single = pd.DataFrame({"coverage": [1.0], "risk": [0.3]})
    assert aurc(single) == pytest.approx(0.3)


# ----------------------------------------------------------------- signals
def test_confidence_signal_peaks_at_the_boundary():
    probs = np.array([0.01, 0.50, 0.99])
    signal = confidence_signal(probs, threshold=0.5)
    assert np.argmax(signal) == 1          # the 0.50 case is abstained first


def test_confidence_signal_defaults_to_the_median():
    probs = np.array([0.01, 0.02, 0.03, 0.90])
    signal = confidence_signal(probs)
    # Median is 0.025, so the two values straddling it are least confident.
    assert signal[3] < signal[1]


def test_ensemble_variance_is_zero_without_an_ensemble():
    from sklearn.linear_model import LogisticRegression

    X = pd.DataFrame(np.random.default_rng(2).normal(size=(10, 3)))
    model = LogisticRegression().fit(X, [0, 1] * 5)
    assert np.all(ensemble_variance_signal(model, X) == 0)


def test_ensemble_variance_is_higher_off_the_training_manifold():
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(3)
    X_train = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    y = (X_train.a > 0).astype(int)
    model = RandomForestClassifier(n_estimators=50, random_state=0).fit(X_train, y)

    near = pd.DataFrame(rng.normal(size=(100, 3)), columns=list("abc"))
    far = pd.DataFrame(rng.normal(size=(100, 3)) * 0.01, columns=list("abc"))
    # Points packed against the decision boundary should split the trees more.
    assert ensemble_variance_signal(model, far).mean() > ensemble_variance_signal(
        model, near
    ).mean()


def test_novelty_is_higher_for_shifted_data():
    rng = np.random.default_rng(4)
    X_train = pd.DataFrame(rng.normal(size=(400, 4)), columns=list("abcd"))
    same = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    shifted = pd.DataFrame(rng.normal(size=(200, 4)) + 6.0, columns=list("abcd"))
    assert novelty_signal(X_train, shifted).mean() > novelty_signal(X_train, same).mean()


# --------------------------------------------------------------- conformal
def _calibrated_sample(rng, n, prevalence=0.3):
    """Well-calibrated probabilities with labels drawn from them."""
    probs = rng.uniform(0.02, 0.98, n)
    probs = probs * (prevalence / probs.mean())
    probs = np.clip(probs, 0.01, 0.99)
    y = (rng.uniform(size=n) < probs).astype(int)
    return probs, y


def test_conformal_coverage_holds_without_shift():
    rng = np.random.default_rng(5)
    cp, cy = _calibrated_sample(rng, 4000)
    tp, ty = _calibrated_sample(rng, 4000)
    out = conformal_coverage_gap(cp, cy, tp, ty, alpha=0.1)
    assert out["empirical"] >= 0.85
    assert abs(out["gap"]) < 0.08


def test_conformal_coverage_breaks_under_label_shift():
    """Calibration says 'almost never positive'; the target is mostly positive."""
    rng = np.random.default_rng(6)
    n = 3000
    calib_probs = rng.uniform(0.01, 0.05, n)
    calib_y = np.zeros(n, dtype=int)                 # confidently negative, and correct
    test_probs = rng.uniform(0.01, 0.05, n)          # same low scores...
    test_y = np.ones(n, dtype=int)                   # ...but all actually positive
    out = conformal_coverage_gap(calib_probs, calib_y, test_probs, test_y, alpha=0.1)
    assert out["empirical"] < 0.5
    assert out["gap"] < -0.4


def test_conformal_reports_set_size():
    """A threshold near 1 covers everything by including both labels."""
    rng = np.random.default_rng(8)
    n = 2000
    calib_probs = rng.uniform(0.4, 0.6, n)
    calib_y = rng.integers(0, 2, n)                  # pure noise -> large threshold
    out = conformal_coverage_gap(calib_probs, calib_y, calib_probs, calib_y, alpha=0.1)
    assert out["mean_set_size"] > 1.5
    assert out["empirical"] > 0.9                    # trivially covered


def test_conformal_handles_empty_input():
    out = conformal_coverage_gap(np.array([]), np.array([]), np.array([0.5]), np.array([1]))
    assert np.isnan(out["empirical"])
    assert np.isnan(out["mean_set_size"])


# ------------------------------------------------------------------ gating
def test_project_gate_curve_drops_most_novel_first():
    per_project = pd.DataFrame(
        {
            "project": ["a", "b", "c"],
            "novelty": [0.1, 0.9, 0.5],
            "ece": [0.01, 0.50, 0.10],
            "prevalence": [0.03, 0.40, 0.08],
        }
    )
    gate = project_gate_curve(per_project, metric="ece")
    assert gate.projects_retained.tolist() == [3, 2, 1]
    # 'b' is both most novel and worst calibrated, so dropping it must help.
    assert gate.mean_ece.iloc[1] < gate.mean_ece.iloc[0]


def test_project_gate_curve_rejects_unknown_metric():
    per_project = pd.DataFrame({"novelty": [0.1], "ece": [0.2], "prevalence": [0.03]})
    with pytest.raises(ValueError, match="not in per-project table"):
        project_gate_curve(per_project, metric="missing")


# ---------------------------------------------------------------- protocol
def test_selective_lopo_produces_every_signal_without_leaking():
    rng = np.random.default_rng(7)
    n_per, names = 50, list("abcde")
    projects = np.array(sum([[c] * n_per for c in names], []))
    X = pd.DataFrame(rng.normal(size=(n_per * len(names), 4)), columns=list("wxyz"))
    y = (rng.uniform(size=n_per * len(names)) < 0.3).astype(int)

    folds = run_selective_lopo(X, y, projects)
    assert {f.project for f in folds} == set(names)
    for f in folds:
        assert set(f.signals) == set(ABSTENTION_SIGNALS)
        for name, values in f.signals.items():
            assert len(values) == len(f.y_true), name
            assert np.all(np.isfinite(values)), name
        assert np.all((f.probs >= 0) & (f.probs <= 1))
