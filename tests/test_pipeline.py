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
from flaky_triage.features import ALL_FEATURES, build_matrix
from flaky_triage.labels import attach_labels, audit_labels, rerun_detection_curve


@pytest.fixture
def frame() -> pd.DataFrame:
    """A tiny stand-in carrying every declared feature, as the real join does."""
    n = 6
    data: dict[str, object] = {
        "project": ["a", "a", "b", "b", "c", "c"],
        "testClassName": list("TUVWXY"),
        "testMethodName": ["m"] * n,
        "test_key": [f"{c.lower()}#m" for c in "TUVWXY"],
        "flaky": [1, 0, 0, 0, 1, 0],
        "flaky_source": ["IDFlakies", None, None, None, "DeFlaker", None],
        "IsFlaky": [0, 1, 1, 0, 1, 0],
        "FirstFailingRunID": [-1, 3, 250, -1, 7000, -1],
    }
    for i, column in enumerate(ALL_FEATURES):
        # Vary each feature so none is dropped as constant.
        data[column] = [(i + 1) * (j + 1) for j in range(n)]
    data["test-run-war"] = [1] * n          # one deliberately constant feature
    return pd.DataFrame(data)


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
    assert "test-run-war" not in X.columns


def test_build_matrix_rejects_unknown_group(frame):
    with pytest.raises(ValueError, match="unknown feature groups"):
        build_matrix(attach_labels(frame), groups=("nope",))


def test_build_matrix_ignores_columns_added_downstream(frame):
    """Regression: an added column must never become a feature.

    A denylist-based build_matrix once admitted `mech_od` -- the label of the
    mechanism task -- as a feature, which produced a perfect 1.000 on every
    held-out project. An allowlist makes new columns inert by default.
    """
    base = build_matrix(attach_labels(frame))

    polluted = attach_labels(frame)
    polluted["mech_od"] = [1, 0, 1, 0, 1, 0]
    polluted["idoft_covered"] = True
    polluted["some_future_column"] = range(len(polluted))

    after = build_matrix(polluted)
    assert list(after.columns) == list(base.columns)
    assert not {"mech_od", "idoft_covered", "some_future_column"} & set(after.columns)


def test_build_matrix_fails_loudly_on_missing_features(frame):
    """Better to raise than to quietly train on whatever happens to be present."""
    truncated = attach_labels(frame).drop(columns=["ExecutionTime"])
    with pytest.raises(ValueError, match="missing feature columns"):
        build_matrix(truncated)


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
    projects = np.array(["a", "a", "b", "b", "c", "c", "c"])
    y = np.array([1, 0, 0, 0, 1, 1, 0])       # b has no positives
    held_out = [held for _, _, held in leave_one_project_out(projects, y)]
    assert held_out == ["a", "c"]
    assert "b" not in held_out


def test_lopo_skips_an_entirely_positive_fold():
    """Ranking is undefined with one class; AP would be a trivial 1.0.

    Regression: an all-positive project inflated the order-dependent task's mean
    average precision before this was skipped.
    """
    projects = np.array(["a", "a", "b", "b"])
    y = np.array([1, 0, 1, 1])                # b is entirely positive
    held_out = [held for _, _, held in leave_one_project_out(projects, y)]
    assert held_out == ["a"]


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
