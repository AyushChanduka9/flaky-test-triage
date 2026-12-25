"""Feature matrix construction.

The feature set ships with the dataset and falls into four groups:

* **test smells** (8 binary flags) -- assertion roulette, conditional test logic,
  eager test, fire-and-forget, indirect testing, mystery guest, resource
  optimism, test-run war.
* **size / shape** -- test length, assertion count, covered lines.
* **execution** -- execution time, project lines and classes covered.
* **churn** -- h-index of modifications per covered line over 8 history windows.

The only real trap is leakage, and this module learned it the hard way. An earlier
version selected "every numeric column that is not a known identifier or label",
a denylist. When the mechanism stage later added ``mech_od`` to the frame, that
column -- the label itself -- was silently admitted as a feature, and the OD model
scored a perfect 1.000 on every held-out project. Nothing failed; the number just
looked impossible.

So :func:`build_matrix` is now an **allowlist**: only columns declared in
:data:`FEATURE_GROUPS` are ever used. A new column added anywhere downstream is
excluded by default rather than included by default. The denylist assertion is
kept as a second line of defence, not the first.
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


#: Every column this project is willing to treat as a feature.
ALL_FEATURES: tuple[str, ...] = tuple(
    c for group in FEATURE_GROUPS.values() for c in group
)


def build_matrix(
    frame: pd.DataFrame,
    *,
    groups: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Return the numeric feature matrix, built from an explicit allowlist.

    ``groups`` restricts to named feature groups (useful for ablations); by
    default every group in :data:`FEATURE_GROUPS` is used. Columns outside those
    groups are never included, whatever else the frame happens to carry.
    """
    selected = tuple(FEATURE_GROUPS) if groups is None else groups
    unknown = set(selected) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups: {sorted(unknown)}")

    wanted = [c for g in selected for c in FEATURE_GROUPS[g]]
    missing = [c for c in wanted if c not in frame.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")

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
