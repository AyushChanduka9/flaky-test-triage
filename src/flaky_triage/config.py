"""Paths and data-source constants.

The dataset is the replication package for FlakeFlagger (Alshammari et al., ICSE 2021),
archived on Zenodo under CC-BY-4.0:

    Flaky Test Dataset to Accompany "FlakeFlagger: Predicting Flakiness Without
    Rerunning Tests" -- https://doi.org/10.5281/zenodo.4450723

We deliberately download only the three small CSVs (~10 MB total). The record also
contains ~35 GB of per-project coverage tarballs which this project does not use.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
REPORTS_DIR = PROJECT_ROOT / "reports"

ZENODO_RECORD = "4450723"
ZENODO_BASE = f"https://zenodo.org/records/{ZENODO_RECORD}/files"

# filename -> approximate size in bytes, used to report download size up front
DATA_FILES: dict[str, int] = {
    "test_features.csv": 6_870_159,
    "test_results.csv": 3_516_114,
    "Project_Info.csv": 1_200,
}

#: Columns that identify a row but must never be used as model features.
ID_COLUMNS = frozenset(
    {
        "test_name",
        "project",
        "project_results",
        "testClassName",
        "testMethodName",
        "test_key",
        "Test",
        "Project",
    }
)

#: Label columns, excluded from features so they cannot leak into the model.
LABEL_COLUMNS = frozenset(
    {
        "flaky",
        "flaky_source",
        "IsFlaky",
        "NumFailingRuns",
        "NumPassingRuns",
        "FirstFailingRunID",
        "FirstPassingRunID",
        "UniqueFailingExceptionTypes",
        "label_rerun",
        "label_tool",
        "label_union",
        "label_agreed",
    }
)

#: Total reruns performed per test in the original FlakeFlagger study.
RERUNS_PER_TEST = 10_000
