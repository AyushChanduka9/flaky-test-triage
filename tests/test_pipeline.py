"""Tests for the parts that are easy to get silently wrong.

The leakage and split tests matter most: a bug there would not crash, it would
just produce a flattering number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flaky_triage.evaluation import (
    assert_no_project_leakage,
    leave_one_project_out,
    precision_at_k,
    recall_at_k,
    score_fold,
)
from flaky_triage.features import build_matrix
from flaky_triage.labels import attach_labels, audit_labels, rerun_detection_curve


@pytest.fixture
def frame() -> pd.DataFrame:
    """A tiny stand-in with the same column contract as the real join."""
    return pd.DataFrame(
        {
            "project": ["a", "a", "b", "b", "c", "c"],
            "testClassName": list("TUVWXY"),
            "testMethodName": ["m"] * 6,
            "test_key": [f"{c.lower()}#m" for c in "TUVWXY"],
            "flaky": [1, 0, 0, 0, 1, 0],
            "flaky_source": ["IDFlakies", None, None, None, "DeFlaker", None],
            "IsFlaky": [0, 1, 1, 0, 1, 0],
            "FirstFailingRunID": [-1, 3, 250, -1, 7000, -1],
            "testLength": [10, 20, 30, 40, 50, 60],
            "numAsserts": [1, 2, 3, 4, 5, 6],
            "ExecutionTime": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "constant_col": [1, 1, 1, 1, 1, 1],
        }
    )


# ---------------------------------------------------------------- labels
def test_attach_labels_builds_all_four(frame):
    out = attach_labels(frame)
    assert out.label_rerun.tolist() == [0, 1, 1, 0, 1, 0]
    assert out.label_tool.tolist() == [1, 0, 0, 0, 1, 0]
    assert out.label_union.tolist() == [1, 1, 1, 0, 1, 0]
    assert out.label_agreed.tolist() == [0, 0, 0, 0, 1, 0]


def test_audit_counts_disagreement_both_ways(frame):
    audit = audit_labels(attach_labels(frame))
    assert audit.both_flaky == 1       # X
    assert audit.rerun_only == 2       # U, V
    assert audit.tool_only == 1        # T
    assert audit.neither == 2          # W, Y
    assert 0.0 <= audit.jaccard_positive <= 1.0


def test_kappa_below_raw_agreement_under_imbalance():
    """Raw agreement flatters; kappa must not."""
    n = 1000
    df = pd.DataFrame(
        {
            "label_rerun": [1] * 10 + [0] * (n - 10),
            "label_tool": [0] * 10 + [0] * (n - 10),
        }
    )
    audit = audit_labels(df)
    assert audit.raw_agreement > 0.98
    assert audit.cohen_kappa <= 0.0


def test_rerun_curve_counts_only_observed_failures(frame):
    curve = rerun_detection_curve(attach_labels(frame), budgets=(1, 10, 500))
    assert curve.total_flaky.iloc[0] == 3           # U, V, X have FirstFailingRunID >= 0
    assert curve.loc[curve.rerun_budget == 10, "caught"].item() == 1   # only U (run 3)
    assert curve.loc[curve.rerun_budget == 500, "caught"].item() == 2  # U and V


# -------------------------------------------------------------- features
def test_build_matrix_excludes_labels_and_identifiers(frame):
    X = build_matrix(attach_labels(frame))
    forbidden = {"flaky", "flaky_source", "IsFlaky", "FirstFailingRunID", "project", "test_key"}
    assert not forbidden & set(X.columns)
    assert "testLength" in X.columns


def test_build_matrix_drops_constant_columns(frame):
    X = build_matrix(attach_labels(frame))
    assert "constant_col" not in X.columns


def test_build_matrix_rejects_unknown_group(frame):
    with pytest.raises(ValueError, match="unknown feature groups"):
        build_matrix(attach_labels(frame), groups=("nope",))


# ----------------------------------------------------------------- splits
def test_lopo_never_shares_a_project_across_the_split():
    projects = np.array(["a", "a", "b", "b", "c", "c"])
    y = np.array([1, 0, 1, 0, 1, 0])
    folds = list(leave_one_project_out(projects, y))
    assert len(folds) == 3
    for train_idx, test_idx, held in folds:
        assert set(projects[test_idx]) == {held}
        assert held not in set(projects[train_idx])
        assert not set(train_idx) & set(test_idx)


def test_lopo_skips_projects_with_no_positives():
    """A project with no positive examples cannot be scored, so it is skipped.

    'c' carries positives so the remaining training folds stay valid; otherwise
    every fold would be skipped for lack of training positives instead.
    """
    projects = np.array(["a", "a", "b", "b", "c", "c"])
    y = np.array([1, 0, 0, 0, 1, 1])          # b has no positives
    held_out = [held for _, _, held in leave_one_project_out(projects, y)]
    assert held_out == ["a", "c"]
    assert "b" not in held_out


def test_lopo_skips_when_training_fold_has_no_positives():
    projects = np.array(["a", "a", "b", "b"])
    y = np.array([1, 0, 0, 0])          # only 'a' has positives, so nothing is scoreable
    assert list(leave_one_project_out(projects, y)) == []


def test_leakage_assertion_fires():
    projects = np.array(["a", "a", "b"])
    with pytest.raises(AssertionError, match="project leakage"):
        assert_no_project_leakage(projects, np.array([0]), np.array([1]))


# ---------------------------------------------------------------- metrics
def test_precision_and_recall_at_k():
    y = np.array([1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert precision_at_k(y, scores, 2) == 1.0
    assert recall_at_k(y, scores, 2) == 1.0
    assert precision_at_k(y, scores, 4) == 0.5


def test_score_fold_reports_baseline_and_lift():
    y = np.array([1] + [0] * 99)
    perfect = np.array([1.0] + [0.0] * 99)
    scored = score_fold(y, perfect)
    assert scored["prevalence"] == pytest.approx(0.01)
    assert scored["baseline_ap"] == pytest.approx(0.01)
    assert scored["average_precision"] == pytest.approx(1.0)
    assert scored["ap_lift"] == pytest.approx(100.0)
