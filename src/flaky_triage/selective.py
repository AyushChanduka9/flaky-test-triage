"""Selective prediction: decline to predict rather than guess.

Motivation comes directly from the calibration stage. An oracle base-rate
correction recovered only 28% of the calibration error and made 6 of 23 projects
*worse*, so the residual is not a base-rate problem -- on projects where the model
has little signal, recalibrating just turns vague errors into confident ones.
The remaining lever is to not answer.

Two granularities, and they answer different questions:

**Per-test** (:func:`risk_coverage_curve`) -- "which individual predictions do I
suppress?" Standard selective prediction: rank by an abstention signal, drop the
least reliable, measure risk on what remains.

**Per-project** (:func:`project_gate_curve`) -- "is this project one I should run
the model on at all?" This is the one the calibration finding points at, since
the failure was organised by project, not scattered across tests.

Every abstention signal here is computable **without the held-out labels**, which
is the whole point -- a signal needing labels is not deployable. ``random`` is
included as the floor: an uninformative signal produces a flat risk-coverage
curve, so anything not beating ``random`` is noise.

A note on conformal prediction: its coverage guarantee assumes exchangeability
between calibration and test data. Holding out an entire project violates that by
construction, so a conformal guarantee computed on training projects would not
hold here. :func:`conformal_coverage_gap` measures how badly, rather than
reporting a guarantee that does not apply.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import IsolationForest, RandomForestClassifier

ABSTENTION_SIGNALS = ("random", "confidence", "ensemble_variance", "novelty")

_EPS = 1e-12

# numpy renamed trapz -> trapezoid in 2.0; support both so the repo runs on either.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


# --------------------------------------------------------------------------
# risk definitions
# --------------------------------------------------------------------------
def brier_risk(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Mean squared error of the probabilities.

    Used as the primary risk because it is threshold-free and a proper scoring
    rule. Misclassification rate -- the usual choice in the selective-prediction
    literature -- needs an operating threshold, and at a 3% base rate with
    uncalibrated scores almost nothing crosses 0.5, which makes the curve
    degenerate.
    """
    y_true = np.asarray(y_true, dtype=float)
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean((probs - y_true) ** 2))


def error_at_budget(y_true: np.ndarray, probs: np.ndarray, budget_frac: float = 0.05) -> float:
    """Decision-relevant risk: false-alarm rate among the top-scored tests.

    Mirrors how this would be deployed -- a CI system can afford to act on only a
    small fraction of tests, so what matters is how many of those alerts are wrong.
    """
    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    if len(y_true) == 0:
        return float("nan")
    k = max(1, int(round(len(probs) * budget_frac)))
    top = np.argsort(probs)[::-1][:k]
    return float(1.0 - y_true[top].mean())


RISK_FUNCTIONS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "brier": brier_risk,
    "error_at_budget": error_at_budget,
}


# --------------------------------------------------------------------------
# risk-coverage
# --------------------------------------------------------------------------
def risk_coverage_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    abstention_score: np.ndarray,
    *,
    risk: str = "brier",
    coverages: Sequence[float] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1),
) -> pd.DataFrame:
    """Risk on the retained subset as coverage falls.

    ``abstention_score`` is "how much I want to abstain" -- higher means drop
    first. At each coverage level the highest-scoring fraction is removed and the
    risk is recomputed on the remainder.
    """
    if risk not in RISK_FUNCTIONS:
        raise ValueError(f"unknown risk {risk!r}; choose from {sorted(RISK_FUNCTIONS)}")
    risk_fn = RISK_FUNCTIONS[risk]

    y_true = np.asarray(y_true, dtype=float)
    probs = np.asarray(probs, dtype=float)
    abstention_score = np.asarray(abstention_score, dtype=float)
    n = len(y_true)

    # Ascending: the samples we are most confident about come first.
    keep_order = np.argsort(abstention_score)

    total_positives = float(y_true.sum())
    rows = []
    for coverage in coverages:
        k = int(round(n * coverage))
        if k < 1:
            continue
        kept = keep_order[:k]
        kept_pos = float(y_true[kept].sum())
        rows.append(
            {
                "coverage": coverage,
                "n_kept": k,
                "n_abstained": n - k,
                "positives_kept": int(kept_pos),
                # The number that stops risk reduction being self-congratulatory:
                # abstaining mostly on positives lowers risk while destroying the
                # system's actual purpose, which is finding flaky tests.
                "positive_retention": kept_pos / total_positives if total_positives else float("nan"),
                "risk": risk_fn(y_true[kept], probs[kept]),
            }
        )
    return pd.DataFrame(rows)


def aurc(curve: pd.DataFrame) -> float:
    """Area under the risk-coverage curve (lower is better).

    Trapezoidal over coverage, normalised by the coverage range so curves
    evaluated at different grids stay comparable.
    """
    if curve.empty or curve.risk.isna().all():
        return float("nan")
    d = curve.dropna(subset=["risk"]).sort_values("coverage")
    if len(d) < 2:
        return float(d.risk.iloc[0])
    span = d.coverage.max() - d.coverage.min()
    if span <= 0:
        return float(d.risk.mean())
    return float(_trapezoid(d.risk.values, d.coverage.values) / span)


def selective_risk_at(curve: pd.DataFrame, coverage: float) -> float:
    """Risk at (or nearest to) a target coverage."""
    if curve.empty:
        return float("nan")
    idx = (curve.coverage - coverage).abs().idxmin()
    return float(curve.loc[idx, "risk"])


# --------------------------------------------------------------------------
# abstention signals (all label-free)
# --------------------------------------------------------------------------
def confidence_signal(probs: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """Abstain where the probability sits closest to the decision boundary.

    With no threshold given, the boundary is the score median -- a fixed 0.5 is
    meaningless when almost every score is below 0.1.
    """
    probs = np.asarray(probs, dtype=float)
    if threshold is None:
        threshold = float(np.median(probs))
    # Small distance from the boundary -> low confidence -> abstain first.
    return -np.abs(probs - threshold)


def ensemble_variance_signal(model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    """Disagreement among the trees of a fitted forest.

    A free epistemic-uncertainty estimate: where the trees disagree, the model is
    extrapolating. Returns zeros for estimators without an ensemble, so callers
    can treat it uniformly (and will see it match the ``random`` floor).
    """
    estimators = getattr(model, "estimators_", None)
    if not estimators:
        return np.zeros(len(X), dtype=float)
    # The individual trees were fitted on the forest's internal array, so they
    # carry no feature names; passing a DataFrame warns on every call.
    values = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
    per_tree = np.stack([t.predict_proba(values)[:, 1] for t in estimators])
    return per_tree.std(axis=0)


def novelty_signal(
    X_train: pd.DataFrame, X_test: pd.DataFrame, *, random_state: int = 0
) -> np.ndarray:
    """How unlike the training projects each held-out test looks.

    An isolation forest fitted on the training features; the negated score is
    high for points in sparse regions. This is the signal the calibration result
    argues for -- the failure was organised by project, and a new project's tests
    sit in different regions of feature space.
    """
    detector = IsolationForest(
        n_estimators=200, random_state=random_state, n_jobs=-1
    ).fit(X_train)
    return -detector.score_samples(X_test)


def random_signal(n: int, *, random_state: int = 0) -> np.ndarray:
    """Uninformative floor. Any real signal must beat this."""
    return np.random.default_rng(random_state).uniform(size=n)


# --------------------------------------------------------------------------
# conformal sanity check
# --------------------------------------------------------------------------
def conformal_coverage_gap(
    calib_probs: np.ndarray,
    calib_y: np.ndarray,
    test_probs: np.ndarray,
    test_y: np.ndarray,
    alpha: float = 0.1,
) -> dict[str, float]:
    """Empirical label coverage of a split-conformal prediction set under shift.

    Proper split conformal for binary classification:

    * nonconformity on calibration points is ``1 - P(true label)``;
    * the threshold ``q`` is the ``ceil((n+1)(1-alpha))/n`` quantile of those;
    * a test point's prediction set is every label with ``1 - P(label) <= q``;
    * coverage is the share of test points whose true label is in that set.

    Under exchangeability coverage should be ``>= 1-alpha``. Holding out a whole
    project breaks exchangeability by construction, so this reports a *measured*
    coverage rather than a guarantee. ``mean_set_size`` matters too: a set
    containing both labels is a guaranteed cover that says nothing, so coverage
    must always be read next to it.
    """
    out: dict[str, float] = {"target": 1 - alpha}
    calib_probs = np.asarray(calib_probs, dtype=float)
    calib_y = np.asarray(calib_y, dtype=int)
    test_probs = np.asarray(test_probs, dtype=float)
    test_y = np.asarray(test_y, dtype=int)

    if len(calib_probs) == 0 or len(test_probs) == 0:
        return {**out, "empirical": float("nan"), "gap": float("nan"),
                "mean_set_size": float("nan")}

    # P(true label) for each calibration point.
    p_true = np.where(calib_y == 1, calib_probs, 1.0 - calib_probs)
    scores = 1.0 - p_true

    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    q = float(np.quantile(scores, level))

    # Prediction set membership for each label.
    in_set_1 = (1.0 - test_probs) <= q
    in_set_0 = test_probs <= q
    covered = np.where(test_y == 1, in_set_1, in_set_0)
    set_size = in_set_0.astype(int) + in_set_1.astype(int)

    empirical = float(covered.mean())
    return {
        **out,
        "empirical": empirical,
        "gap": empirical - (1 - alpha),
        "mean_set_size": float(set_size.mean()),
        "threshold": q,
    }


# --------------------------------------------------------------------------
# per-project gating
# --------------------------------------------------------------------------
@dataclass
class GateResult:
    """Per-project trust scores and what gating on them achieves."""

    per_project: pd.DataFrame
    curve: pd.DataFrame

    def summary(self) -> str:
        return (
            f"gating by project novelty over {len(self.per_project)} projects; "
            f"Spearman(novelty, ECE) = {self.spearman:.3f}"
        )

    @property
    def spearman(self) -> float:
        d = self.per_project
        if len(d) < 3:
            return float("nan")
        return float(d.novelty.rank().corr(d.ece.rank()))


def project_gate_curve(per_project: pd.DataFrame, metric: str = "ece") -> pd.DataFrame:
    """Drop the most novel-looking projects one at a time; track the mean metric.

    Answers whether a label-free novelty score can identify, in advance, the
    projects the model should not be trusted on.
    """
    if metric not in per_project.columns:
        raise ValueError(f"{metric!r} not in per-project table")

    ordered = per_project.sort_values("novelty", ascending=False).reset_index(drop=True)
    rows = []
    for dropped in range(len(ordered)):
        retained = ordered.iloc[dropped:]
        if retained.empty:
            break
        rows.append(
            {
                "projects_dropped": dropped,
                "projects_retained": len(retained),
                "coverage": len(retained) / len(ordered),
                f"mean_{metric}": float(retained[metric].mean()),
                "mean_prevalence": float(retained.prevalence.mean()),
            }
        )
    return pd.DataFrame(rows)


@dataclass
class SelectiveFold:
    """One held-out project with calibrated probabilities and every signal."""

    project: str
    y_true: np.ndarray
    probs: np.ndarray
    signals: dict[str, np.ndarray]
    calib_probs: np.ndarray
    calib_y: np.ndarray
    source_prevalence: float


def run_selective_lopo(
    X: pd.DataFrame,
    y: np.ndarray,
    projects: Sequence[str],
    *,
    method: str = "sigmoid",
    calibration_fraction: float = 0.3,
    random_state: int = 0,
) -> list[SelectiveFold]:
    """Leave-one-project-out, collecting calibrated probabilities and abstention signals.

    Reuses the nested calibration protocol: the model is fitted on one set of
    training projects and the calibrator on a disjoint set, so the held-out
    project informs neither. Novelty is fitted on the model-fitting features
    only, for the same reason.
    """
    from .calibration import fit_calibrator, split_calibration_groups
    from .evaluation import assert_no_project_leakage, leave_one_project_out

    projects = np.asarray(projects)
    y = np.asarray(y)
    folds: list[SelectiveFold] = []

    for train_idx, test_idx, held in leave_one_project_out(projects, y):
        assert_no_project_leakage(projects, train_idx, test_idx)

        fit_rel, calib_rel = split_calibration_groups(
            projects[train_idx], y[train_idx], calibration_fraction=calibration_fraction
        )
        fit_idx, calib_idx = train_idx[fit_rel], train_idx[calib_rel]
        assert_no_project_leakage(projects, fit_idx, test_idx)
        assert_no_project_leakage(projects, calib_idx, test_idx)

        model = build_random_forest_for_abstention(random_state).fit(
            X.iloc[fit_idx], y[fit_idx]
        )
        raw_calib = model.predict_proba(X.iloc[calib_idx])[:, 1]
        calibrator = fit_calibrator(method, raw_calib, y[calib_idx])

        X_test = X.iloc[test_idx]
        probs = np.asarray(calibrator(model.predict_proba(X_test)[:, 1]), dtype=float)

        signals = {
            "random": random_signal(len(test_idx), random_state=random_state),
            "confidence": confidence_signal(probs),
            "ensemble_variance": ensemble_variance_signal(model, X_test),
            "novelty": novelty_signal(
                X.iloc[fit_idx], X_test, random_state=random_state
            ),
        }

        folds.append(
            SelectiveFold(
                project=held,
                y_true=y[test_idx].astype(float),
                probs=probs,
                signals=signals,
                calib_probs=np.asarray(calibrator(raw_calib), dtype=float),
                calib_y=y[calib_idx].astype(int),
                source_prevalence=float(y[fit_idx].mean()),
            )
        )

    return folds


def build_random_forest_for_abstention(random_state: int = 0) -> RandomForestClassifier:
    """The baseline forest, exposed so tree variance is available."""
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    )
