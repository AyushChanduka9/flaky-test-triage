"""Probability calibration, and whether it survives a project shift.

Why calibration is load-bearing here
------------------------------------
The triage decision is a cost comparison: spend N reruns, interrupt the developer,
or abstain. That comparison needs ``P(flaky | features)`` to mean what it says.
A model can rank well (good PR-AUC) and still be badly calibrated -- scoring 0.9
on tests that are flaky 30% of the time -- which silently corrupts every
cost-based threshold built on top of it.

The hard part
-------------
Standard practice fits a calibrator (Platt / isotonic) on held-out data. But here
the deployment target is a *project the model has never seen*, whose flake rate
may be 0.02% or 35.9%. Two consequences:

1. The calibrator must never touch the held-out project -- in deployment you have
   no labels for a new project. So calibration data must come from *other*
   training projects, split by project. :func:`split_calibration_groups` does
   that; sklearn's ``CalibratedClassifierCV`` is not group-aware, so the nested
   protocol is implemented here directly.

2. Even a correctly-fitted calibrator inherits the *source* base rate. If the new
   project's prevalence differs, the probabilities are wrong no matter how clean
   the protocol. :func:`prior_correct` quantifies that component by applying an
   oracle prevalence correction -- not deployable (it needs the answer), but it
   separates "base-rate shift" from "the features genuinely mean something
   different here", which are different problems with different fixes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

CALIBRATORS = ("none", "sigmoid", "isotonic")

_EPS = 1e-12


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
    *,
    strategy: str = "quantile",
) -> float:
    """Average |confidence - accuracy| across bins, weighted by bin size.

    ``strategy="quantile"`` is the default because equal-width bins are nearly
    useless at a 3% base rate: almost every prediction lands in the first bin and
    the remaining nine are empty or near-empty.
    """
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    if len(y_true) == 0:
        return float("nan")

    if strategy == "quantile":
        edges = np.unique(np.quantile(probs, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 2:
            return float(abs(probs.mean() - y_true.mean()))
    elif strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        raise ValueError(f"strategy must be 'quantile' or 'uniform', got {strategy!r}")

    bin_ids = np.clip(np.digitize(probs, edges[1:-1], right=True), 0, len(edges) - 2)
    total = 0.0
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if not mask.any():
            continue
        total += mask.sum() * abs(probs[mask].mean() - y_true[mask].mean())
    return float(total / len(y_true))


def max_calibration_error(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10, *, min_count: int = 10
) -> float:
    """Worst-bin calibration gap, ignoring bins too small to estimate."""
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    if len(y_true) == 0:
        return float("nan")

    edges = np.unique(np.quantile(probs, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return float(abs(probs.mean() - y_true.mean()))

    bin_ids = np.clip(np.digitize(probs, edges[1:-1], right=True), 0, len(edges) - 2)
    worst = 0.0
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if mask.sum() < min_count:
            continue
        worst = max(worst, abs(probs[mask].mean() - y_true[mask].mean()))
    return float(worst)


def calibration_slope_intercept(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Regress outcomes on the log-odds of the predictions.

    The standard decomposition from clinical prediction modelling:

    * **slope 1.0, intercept 0.0** -- calibrated.
    * **slope < 1** -- predictions too extreme (over-confident at both ends).
    * **intercept < 0** -- predictions systematically too high, i.e. the model
      expects more positives than the target actually has. This is the signature
      of prevalence shift, which is exactly what moving to a new project causes.
    """
    y_true = np.asarray(y_true, dtype=float)
    probs = np.clip(np.asarray(probs, dtype=float), _EPS, 1 - _EPS)

    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan")

    logit = np.log(probs / (1 - probs)).reshape(-1, 1)
    if not np.isfinite(logit).all() or np.ptp(logit) == 0:
        return float("nan"), float("nan")

    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(logit, y_true)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def reliability_curve(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    """Per-bin predicted vs observed frequency, for plotting or inspection."""
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    edges = np.unique(np.quantile(probs, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return pd.DataFrame(
            [{"bin": 0, "n": len(probs), "mean_predicted": probs.mean(),
              "observed_rate": y_true.mean()}]
        )

    bin_ids = np.clip(np.digitize(probs, edges[1:-1], right=True), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if not mask.any():
            continue
        rows.append(
            {
                "bin": b,
                "n": int(mask.sum()),
                "mean_predicted": float(probs[mask].mean()),
                "observed_rate": float(y_true[mask].mean()),
                "gap": float(probs[mask].mean() - y_true[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def score_calibration(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """All calibration metrics for one fold."""
    slope, intercept = calibration_slope_intercept(y_true, probs)
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    return {
        "ece": expected_calibration_error(y_true, probs),
        "mce": max_calibration_error(y_true, probs),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "mean_predicted": float(probs.mean()),
        "observed_rate": float(y_true.mean()),
        # >1 means the model predicts more positives than exist in this project.
        "prevalence_ratio": float(probs.mean() / max(y_true.mean(), _EPS)),
    }


# --------------------------------------------------------------------------
# prevalence shift
# --------------------------------------------------------------------------
def prior_correct(
    probs: np.ndarray, source_prevalence: float, target_prevalence: float
) -> np.ndarray:
    """Shift probabilities from a source to a target base rate (Saerens-style).

    Adjusts the odds by the prevalence ratio, holding the likelihood ratio fixed:

        odds_target = odds_source * (pi_t / (1 - pi_t)) * ((1 - pi_s) / pi_s)

    Used here as an *oracle* -- ``target_prevalence`` comes from the held-out
    labels, which deployment would not have. Its purpose is diagnostic: how much
    of the miscalibration is pure base-rate shift, and how much is the features
    behaving differently in the new project?
    """
    probs = np.clip(np.asarray(probs, dtype=float), _EPS, 1 - _EPS)
    pi_s = float(np.clip(source_prevalence, _EPS, 1 - _EPS))
    pi_t = float(np.clip(target_prevalence, _EPS, 1 - _EPS))

    odds = probs / (1 - probs)
    adjusted = odds * (pi_t / (1 - pi_t)) * ((1 - pi_s) / pi_s)
    return adjusted / (1 + adjusted)


# --------------------------------------------------------------------------
# group-aware calibration
# --------------------------------------------------------------------------
def split_calibration_groups(
    projects: Sequence[str],
    y: np.ndarray,
    *,
    calibration_fraction: float = 0.3,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Split training rows into model-fitting and calibrator-fitting parts, by project.

    Projects are ordered by flake rate and assigned alternately, so the
    calibration side cannot end up as all-zero-prevalence projects -- which would
    make the fitted calibrator collapse every probability toward zero.
    """
    projects = np.asarray(projects)
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)

    unique = np.array(sorted(set(projects)))
    rates = np.array([y[projects == p].mean() for p in unique])
    order = np.argsort(-rates)
    ordered = unique[order]

    n_calib = max(1, int(round(len(ordered) * calibration_fraction)))
    stride = max(1, len(ordered) // n_calib)
    picked = list(ordered[::stride][:n_calib])

    # If the calibration side has no positives at all, the calibrator is useless;
    # pull in the highest-prevalence project instead.
    if y[np.isin(projects, picked)].sum() == 0:
        picked = [ordered[0], *[p for p in picked if p != ordered[0]]][:n_calib]
    rng.shuffle(picked)

    calib_mask = np.isin(projects, picked)
    return np.flatnonzero(~calib_mask), np.flatnonzero(calib_mask)


def fit_calibrator(method: str, scores: np.ndarray, y: np.ndarray):
    """Fit a 1-D probability calibrator. Returns a callable ``scores -> probs``.

    The method name is validated before any fallback path, so a typo raises
    instead of silently returning uncalibrated scores.
    """
    if method not in CALIBRATORS:
        raise ValueError(f"unknown calibrator {method!r}; choose from {CALIBRATORS}")

    def _identity(s):
        return np.clip(np.asarray(s, dtype=float), 0.0, 1.0)

    if method == "none":
        return _identity

    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(np.unique(y)) < 2:
        # Nothing to learn from a single-class calibration set.
        return _identity

    if method == "sigmoid":
        logit = np.log(np.clip(scores, _EPS, 1 - _EPS) / (1 - np.clip(scores, _EPS, 1 - _EPS)))
        lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
        lr.fit(logit.reshape(-1, 1), y)

        def _apply(s):
            s = np.clip(np.asarray(s, dtype=float), _EPS, 1 - _EPS)
            return lr.predict_proba(np.log(s / (1 - s)).reshape(-1, 1))[:, 1]

        return _apply

    # method == "isotonic"
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(scores, y)
    return lambda s: iso.predict(np.asarray(s, dtype=float))


@dataclass
class CalibratedFold:
    """One held-out project, scored before and after calibration."""

    project: str
    n: int
    positives: int
    source_prevalence: float
    probs: np.ndarray
    y_true: np.ndarray


def run_calibrated_lopo(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: np.ndarray,
    projects: Sequence[str],
    *,
    method: str = "sigmoid",
    calibration_fraction: float = 0.3,
) -> list[CalibratedFold]:
    """Leave-one-project-out with a nested, group-aware calibration split.

    Per fold: fit the model on one set of training projects, fit the calibrator on
    a *disjoint* set of training projects, then predict the held-out project. The
    held-out project contributes nothing to either fit.
    """
    from .evaluation import assert_no_project_leakage, leave_one_project_out

    projects = np.asarray(projects)
    y = np.asarray(y)
    folds: list[CalibratedFold] = []

    for train_idx, test_idx, held in leave_one_project_out(projects, y):
        assert_no_project_leakage(projects, train_idx, test_idx)

        fit_rel, calib_rel = split_calibration_groups(
            projects[train_idx], y[train_idx], calibration_fraction=calibration_fraction
        )
        fit_idx, calib_idx = train_idx[fit_rel], train_idx[calib_rel]
        assert_no_project_leakage(projects, fit_idx, calib_idx)
        assert_no_project_leakage(projects, fit_idx, test_idx)
        assert_no_project_leakage(projects, calib_idx, test_idx)

        model = clone(estimator)
        model.fit(X.iloc[fit_idx], y[fit_idx])

        calibrator = fit_calibrator(
            method, model.predict_proba(X.iloc[calib_idx])[:, 1], y[calib_idx]
        )
        probs = calibrator(model.predict_proba(X.iloc[test_idx])[:, 1])

        folds.append(
            CalibratedFold(
                project=held,
                n=len(test_idx),
                positives=int(y[test_idx].sum()),
                source_prevalence=float(y[fit_idx].mean()),
                probs=np.asarray(probs, dtype=float),
                y_true=y[test_idx].astype(float),
            )
        )

    return folds
