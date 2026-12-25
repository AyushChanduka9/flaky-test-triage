"""Evaluation protocol: leave-one-project-out, and the metrics that survive imbalance.

Why this module exists
----------------------
Published flaky-test classifiers reported F1 around 82%. Rahman, Dutta and Shi
(OOPSLA 2025) showed that number came from a flawed split plus an unrealistically
balanced dataset; once corrected, the same approach scored 56.62% and their
improved model reached 65.79%.

The flaw is that tests from one project share identifiers, helper methods and
idioms, so a random split lets the model memorise a project rather than learn
flakiness. Grouping by project is therefore not a nicety -- it is the difference
between a real result and an artefact. :func:`compare_protocols` reproduces that
gap on purpose, so the contrast is a measured output of this repo rather than a
claim borrowed from a paper.

Metric choice
-------------
At a ~3% positive rate, accuracy and ROC-AUC both flatter a model.
Average precision (PR-AUC) is the headline here, plus precision@k, because the
deployed decision is "which handful of tests do I spend attention on".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# splitting
# --------------------------------------------------------------------------
def leave_one_project_out(
    projects: Sequence[str],
    y: np.ndarray,
    *,
    min_positives: int = 1,
) -> Iterator[tuple[np.ndarray, np.ndarray, str]]:
    """Yield ``(train_idx, test_idx, held_out_project)`` per project.

    A fold is skipped when it cannot be scored:

    * fewer than ``min_positives`` positives in the test fold -- average
      precision is undefined without a positive;
    * no positives in the training fold -- nothing to learn;
    * a test fold that is **entirely positive** -- ranking is undefined with one
      class, ROC-AUC is NaN, and average precision is a trivial 1.0. Including
      such a fold silently inflates the mean, which it did for the
      order-dependent task until this check was added.
    """
    projects = np.asarray(projects)
    y = np.asarray(y)

    for project in sorted(set(projects)):
        test_mask = projects == project
        train_mask = ~test_mask
        n_pos = int(y[test_mask].sum())
        if n_pos < min_positives:
            log.debug("skipping %s: %d positives", project, n_pos)
            continue
        if n_pos == int(test_mask.sum()):
            log.debug("skipping %s: test fold is entirely positive", project)
            continue
        if y[train_mask].sum() < min_positives:
            log.debug("skipping %s: training fold has no positives", project)
            continue
        yield np.flatnonzero(train_mask), np.flatnonzero(test_mask), project


def assert_no_project_leakage(
    projects: Sequence[str], train_idx: np.ndarray, test_idx: np.ndarray
) -> None:
    """Fail loudly if any project appears on both sides of a split."""
    projects = np.asarray(projects)
    overlap = set(projects[train_idx]) & set(projects[test_idx])
    if overlap:
        raise AssertionError(f"project leakage across split: {sorted(overlap)}")


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Precision among the ``k`` highest-scored tests."""
    if k <= 0 or len(scores) == 0:
        return float("nan")
    k = min(k, len(scores))
    top = np.argsort(scores)[::-1][:k]
    return float(np.asarray(y_true)[top].mean())


def recall_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Share of all positives captured in the ``k`` highest-scored tests."""
    y_true = np.asarray(y_true)
    total = y_true.sum()
    if total == 0 or k <= 0 or len(scores) == 0:
        return float("nan")
    k = min(k, len(scores))
    top = np.argsort(scores)[::-1][:k]
    return float(y_true[top].sum() / total)


def score_fold(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Metrics for one evaluation fold."""
    y_true = np.asarray(y_true)
    prevalence = float(y_true.mean())
    out: dict[str, float] = {
        "n": float(len(y_true)),
        "positives": float(y_true.sum()),
        "prevalence": prevalence,
        # A random ranker scores AP == prevalence, so this is the honest floor.
        "baseline_ap": prevalence,
        "average_precision": float(average_precision_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, np.clip(scores, 0, 1))),
    }
    out["roc_auc"] = (
        float(roc_auc_score(y_true, scores)) if 0 < y_true.sum() < len(y_true) else float("nan")
    )
    # Lift over a random ranker: <=1 means the model adds nothing.
    out["ap_lift"] = out["average_precision"] / prevalence if prevalence > 0 else float("nan")
    for k in (10, 25, 50):
        out[f"precision_at_{k}"] = precision_at_k(y_true, scores, k)
        out[f"recall_at_{k}"] = recall_at_k(y_true, scores, k)
    return out


# --------------------------------------------------------------------------
# protocol runners
# --------------------------------------------------------------------------
@dataclass
class ProtocolResult:
    """Per-fold scores plus their aggregate."""

    name: str
    folds: pd.DataFrame = field(default_factory=pd.DataFrame)

    def aggregate(self) -> pd.Series:
        numeric = self.folds.select_dtypes("number")
        return numeric.mean().rename(self.name)

    def summary(self) -> str:
        agg = self.aggregate()
        ap = agg.get("average_precision", float("nan"))
        auc = agg.get("roc_auc", float("nan"))
        std = self.folds.average_precision.std() if "average_precision" in self.folds else 0.0
        return (
            f"{self.name:<28} PR-AUC {ap:.3f} +- {std:.3f} | "
            f"ROC-AUC {auc:.3f} | lift {agg.get('ap_lift', float('nan')):.1f}x | "
            f"{len(self.folds)} folds"
        )


def run_leave_one_project_out(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: np.ndarray,
    projects: Sequence[str],
) -> ProtocolResult:
    """Fit a fresh clone per held-out project and score it."""
    rows = []
    for train_idx, test_idx, project in leave_one_project_out(projects, y):
        assert_no_project_leakage(projects, train_idx, test_idx)
        model = clone(estimator)
        model.fit(X.iloc[train_idx], y[train_idx])
        scores = model.predict_proba(X.iloc[test_idx])[:, 1]
        row = {"fold": project}
        row.update(score_fold(y[test_idx], scores))
        rows.append(row)
    return ProtocolResult("leave-one-project-out", pd.DataFrame(rows))


def run_random_cv(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    n_splits: int = 5,
    random_state: int = 0,
) -> ProtocolResult:
    """Stratified random k-fold -- included only as the *naive* comparison.

    This is the protocol that inflates published numbers. It is here so the gap
    against leave-one-project-out can be measured, not because it is valid.
    """
    rows = []
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for i, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
        model = clone(estimator)
        model.fit(X.iloc[train_idx], y[train_idx])
        scores = model.predict_proba(X.iloc[test_idx])[:, 1]
        row = {"fold": f"fold{i}"}
        row.update(score_fold(y[test_idx], scores))
        rows.append(row)
    return ProtocolResult("random k-fold (naive)", pd.DataFrame(rows))


def compare_protocols(
    estimator: BaseEstimator,
    X: pd.DataFrame,
    y: np.ndarray,
    projects: Sequence[str],
) -> tuple[ProtocolResult, ProtocolResult]:
    """Run both protocols so the generalisation gap is an output, not a claim."""
    naive = run_random_cv(estimator, X, y)
    honest = run_leave_one_project_out(estimator, X, y, projects)
    return naive, honest
