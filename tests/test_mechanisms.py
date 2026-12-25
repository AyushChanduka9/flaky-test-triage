"""Tests for mechanism labelling.

The category mapping is the risky part: ``UD`` means "category unknown" in the
IDoFT documentation, so treating it as a mechanism would quietly invent labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flaky_triage.mechanisms import (
    ENVIRONMENT_DEPENDENT,
    KNOWN_REPO_RENAMES,
    ORDER_DEPENDENT,
    ORDER_INDEPENDENT,
    UNKNOWN_CATEGORY,
    classify_category,
    feature_importance_divergence,
    mechanism_labels,
    od_classification_subset,
    spearman_of_importances,
    transfer_matrix,
)


# ------------------------------------------------------- category mapping
@pytest.mark.parametrize("category", sorted(ORDER_DEPENDENT))
def test_order_dependent_categories_flag_od(category):
    assert classify_category(category)["mech_od"] is True


@pytest.mark.parametrize("category", sorted(ORDER_INDEPENDENT))
def test_order_independent_categories_flag_nod(category):
    flags = classify_category(category)
    assert flags["mech_nod"] is True
    assert flags["mech_od"] is False


@pytest.mark.parametrize("category", sorted(ENVIRONMENT_DEPENDENT))
def test_environment_categories_are_neither_od_nor_nod(category):
    flags = classify_category(category)
    assert flags["mech_env"] is True
    assert flags["mech_od"] is False
    assert flags["mech_nod"] is False


def test_ud_is_unknown_not_a_mechanism():
    """IDoFT says 'use UD if you do not know the category' -- it must not be scored."""
    flags = classify_category("UD")
    assert flags["mech_unknown"] is True
    assert flags["mech_od"] is False
    assert flags["mech_nod"] is False
    assert flags["mech_env"] is False


def test_compound_categories_set_every_applicable_flag():
    flags = classify_category("NDOD;TD")
    assert flags["mech_od"] is True        # NDOD is order-dependent
    assert flags["mech_env"] is True       # TD is time-dependent
    assert flags["mech_nod"] is False


def test_compound_category_can_be_both_od_and_nod():
    flags = classify_category("NIO;OD-Vic")
    assert flags["mech_od"] is True
    assert flags["mech_nod"] is True


def test_unseen_category_sets_no_flags():
    flags = classify_category("TOTALLY-NEW")
    assert not any(flags.values())


def test_missing_category_sets_no_flags():
    assert not any(classify_category(float("nan")).values())


def test_category_families_do_not_overlap():
    families = [ORDER_DEPENDENT, ORDER_INDEPENDENT, ENVIRONMENT_DEPENDENT, UNKNOWN_CATEGORY]
    for i, a in enumerate(families):
        for b in families[i + 1:]:
            assert not (a & b), f"{a & b} appears in two families"


def test_known_renames_are_recorded():
    assert KNOWN_REPO_RENAMES["incubator-dubbo"] == "dubbo"
    assert KNOWN_REPO_RENAMES["elastic-job-lite"] == "shardingsphere-elasticjob"


# -------------------------------------------------------- task construction
@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "project": ["a", "a", "b", "b", "c"],
            "idoft_covered": [True, True, True, False, True],
            "mech_od": [True, False, True, False, False],
            "mech_nod": [False, True, False, False, False],
            "mech_env": [False, False, False, False, False],
            "mech_unknown": [False, False, False, False, True],
            "idoft_category": ["OD", "NOD", "OD-Vic", None, "UD"],
        }
    )


def test_od_subset_keeps_only_covered_with_known_category(frame):
    subset = od_classification_subset(frame)
    assert len(subset) == 3                      # drops the uncovered row and the UD row
    assert subset.idoft_covered.all()
    assert not subset.mech_unknown.any()


def test_mechanism_labels_are_binary_od(frame):
    subset = od_classification_subset(frame)
    assert mechanism_labels(subset).tolist() == [1, 0, 1]


def test_od_subset_does_not_mutate_input(frame):
    before = frame.copy()
    od_classification_subset(frame)
    pd.testing.assert_frame_equal(frame, before)


# ------------------------------------------------------------- comparison
def test_spearman_of_importances_detects_agreement():
    a = pd.Series({"f1": 0.5, "f2": 0.3, "f3": 0.2, "f4": 0.1})
    assert spearman_of_importances(a, a) == pytest.approx(1.0)
    assert spearman_of_importances(a, a[::-1].set_axis(a.index)) == pytest.approx(-1.0)


def test_spearman_handles_too_few_features():
    a = pd.Series({"f1": 1.0, "f2": 0.0})
    assert np.isnan(spearman_of_importances(a, a))


def test_importance_divergence_reports_rank_shift():
    a = pd.Series({"f1": 0.9, "f2": 0.1, "f3": 0.05})
    b = pd.Series({"f1": 0.05, "f2": 0.1, "f3": 0.9})
    div = feature_importance_divergence(a, b, top_n=3)
    assert div.index[0] == "f1"
    assert div.loc["f1", "rank_shift"] == pytest.approx(2.0)


def test_transfer_matrix_shape_and_labels():
    scores = {
        ("NOD", "NOD"): 0.72,
        ("NOD", "OD"): 0.51,
        ("OD", "OD"): 0.66,
        ("OD", "NOD"): 0.49,
    }
    matrix = transfer_matrix(scores)
    assert matrix.shape == (2, 2)
    assert list(matrix.index) == ["trained on NOD", "trained on OD"]
    assert matrix.loc["trained on NOD", "eval on OD"] == pytest.approx(0.51)


def test_transfer_matrix_tolerates_missing_cells():
    matrix = transfer_matrix({("NOD", "OD"): 0.5})
    assert matrix.shape == (1, 1)
