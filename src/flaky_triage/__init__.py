"""Cost-aware flaky test triage.

Predict which failing tests are flaky without rerunning them, evaluated under a
protocol that does not flatter the model.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .baseline import BASELINES, make_baseline
from .calibration import (
    CALIBRATORS,
    calibration_slope_intercept,
    expected_calibration_error,
    fit_calibrator,
    prior_correct,
    reliability_curve,
    run_calibrated_lopo,
    score_calibration,
)
from .data import DataError, JoinReport, load_joined, load_raw
from .evaluation import (
    compare_protocols,
    leave_one_project_out,
    run_leave_one_project_out,
    run_random_cv,
)
from .features import FEATURE_GROUPS, build_matrix
from .labels import attach_labels, audit_labels, rerun_detection_curve, select_label
from .mechanisms import (
    MechanismCoverage,
    MechanismError,
    attach_mechanisms,
    classify_category,
    download_idoft,
    mechanism_labels,
    od_classification_subset,
)
from .selective import (
    ABSTENTION_SIGNALS,
    RISK_FUNCTIONS,
    aurc,
    conformal_coverage_gap,
    project_gate_curve,
    risk_coverage_curve,
    run_selective_lopo,
    selective_risk_at,
)

__all__ = [
    "ABSTENTION_SIGNALS",
    "BASELINES",
    "CALIBRATORS",
    "DataError",
    "FEATURE_GROUPS",
    "JoinReport",
    "MechanismCoverage",
    "MechanismError",
    "RISK_FUNCTIONS",
    "attach_labels",
    "attach_mechanisms",
    "audit_labels",
    "aurc",
    "build_matrix",
    "calibration_slope_intercept",
    "classify_category",
    "compare_protocols",
    "conformal_coverage_gap",
    "download_idoft",
    "expected_calibration_error",
    "fit_calibrator",
    "leave_one_project_out",
    "load_joined",
    "load_raw",
    "make_baseline",
    "mechanism_labels",
    "od_classification_subset",
    "prior_correct",
    "project_gate_curve",
    "reliability_curve",
    "rerun_detection_curve",
    "risk_coverage_curve",
    "run_calibrated_lopo",
    "run_leave_one_project_out",
    "run_random_cv",
    "run_selective_lopo",
    "score_calibration",
    "select_label",
    "selective_risk_at",
]


def load_dataset(label: str = "rerun", raw_dir=None):
    """Convenience loader: returns ``(X, y, projects, frame, join_report)``."""
    frame, report = load_joined(raw_dir)
    frame = attach_labels(frame)
    y = select_label(frame, label)
    X = build_matrix(frame)
    return X, y.to_numpy(), frame.project.to_numpy(), frame, report
