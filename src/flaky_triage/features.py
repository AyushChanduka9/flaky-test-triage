"""Feature matrix construction.

The feature set ships with the dataset and falls into four groups:

* **test smells** (8 binary flags) -- assertion roulette, conditional test logic,
  eager test, fire-and-forget, indirect testing, mystery guest, resource
  optimism, test-run war.
* **size / shape** -- test length, assertion count, covered lines.
* **execution** -- execution time, project lines and classes covered.
* **churn** -- h-index of modifications per covered line over 8 history windows.

The only real trap is leakage: ``flaky_source`` and the various rerun counters
describe the *outcome* and would hand the model the answer. :func:`build_matrix`
drops them by name via the config allowlists rather than by position.
"""

from __future__ import annotations

import pandas as pd

from .config import ID_COLUMNS, LABEL_COLUMNS

SMELL_FEATURES = (
    "assertion-roulette",
    "conditional-test-logic",
    "eager-test",
    "fire-and-forget",
    "indirect-testing",
    "mystery-guest",
    "resource-optimism",
    "test-run-war",
)

SIZE_FEATURES = ("testLength", "numAsserts", "numCoveredLines")

EXECUTION_FEATURES = (
    "ExecutionTime",
    "projectSourceLinesCovered",
    "projectSourceClassesCovered",
    "num_third_party_libs",
)

CHURN_FEATURES = tuple(
    f"hIndexModificationsPerCoveredLine_window{w}"
    for w in (5, 10, 25, 50, 75, 100, 500, 10000)
)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "smells": SMELL_FEATURES,
    "size": SIZE_FEATURES,
    "execution": EXECUTION_FEATURES,
    "churn": CHURN_FEATURES,
}


def build_matrix(
    frame: pd.DataFrame,
    *,
    groups: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Return the numeric feature matrix, with identifiers and labels excluded.

    ``groups`` restricts to named feature groups (useful for ablations); by
    default every non-identifier, non-label numeric column is used.
    """
    if groups is not None:
        unknown = set(groups) - set(FEATURE_GROUPS)
        if unknown:
            raise ValueError(f"unknown feature groups: {sorted(unknown)}")
        wanted = [c for g in groups for c in FEATURE_GROUPS[g]]
        missing = [c for c in wanted if c not in frame.columns]
        if missing:
            raise ValueError(f"missing feature columns: {missing}")
    else:
        wanted = [c for c in frame.columns if c not in ID_COLUMNS | LABEL_COLUMNS]

    X = frame[wanted].apply(pd.to_numeric, errors="coerce")

    # Drop anything non-numeric or constant: a constant column carries no signal
    # and makes tree importances harder to read.
    X = X.loc[:, X.notna().any()]
    constant = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    X = X.drop(columns=constant)

    leaked = (ID_COLUMNS | LABEL_COLUMNS) & set(X.columns)
    if leaked:
        raise AssertionError(f"label/identifier columns leaked into features: {sorted(leaked)}")

    return X.fillna(0.0)
