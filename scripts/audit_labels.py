"""Audit the dataset before modelling anything.

Reports three things that shape every later decision:

1. the join between features and rerun results,
2. how far the two flakiness labels disagree, and
3. how many flaky tests a rerun budget would actually catch.

Usage:
    python scripts/audit_labels.py [--save]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# See download_data.py for why this is inlined rather than imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from flaky_triage import (  # noqa: E402
    attach_labels,
    audit_labels,
    load_joined,
    rerun_detection_curve,
)
from flaky_triage.config import REPORTS_DIR  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="write CSVs to reports/")
    args = parser.parse_args()

    frame, report = load_joined()
    frame = attach_labels(frame)

    print("=" * 72)
    print("1. JOIN")
    print("=" * 72)
    print(report.summary())

    print()
    print("=" * 72)
    print("2. LABEL DISAGREEMENT  (rerun-observed vs tool-detected)")
    print("=" * 72)
    audit = audit_labels(frame)
    print(audit.summary())
    print(
        "\nReading: the two sources overlap on only a small fraction of the tests either\n"
        "calls flaky. Tool-only tests are most likely order-dependent, which same-order\n"
        "reruns cannot catch by construction -- so this is a mechanism difference, not\n"
        "noise. Picking one label silently redefines the task."
    )

    print()
    print("=" * 72)
    print("3. WOULD RERUNNING WORK?  (rerun-flaky tests, by budget)")
    print("=" * 72)
    curve = rerun_detection_curve(frame)
    print(curve.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(
        "\nCaveat: a few FirstFailingRunID values exceed the documented 10,000 reruns,\n"
        "so the far tail is unreliable. Budgets <= 100 are unaffected."
    )

    print()
    print("=" * 72)
    print("4. PER-PROJECT PREVALENCE  (the distribution shift LOPO has to survive)")
    print("=" * 72)
    per_project = (
        frame.groupby("project")
        .agg(tests=("label_rerun", "size"), flaky=("label_rerun", "sum"))
        .assign(flaky_pct=lambda d: (100 * d.flaky / d.tests).round(2))
        .sort_values("flaky_pct", ascending=False)
    )
    print(per_project.to_string())
    spread = per_project.flaky_pct
    print(
        f"\nflake rate ranges {spread.min():.2f}% -> {spread.max():.2f}% across "
        f"{len(per_project)} projects; {int((per_project.flaky == 0).sum())} have none at all."
    )

    if args.save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        curve.to_csv(REPORTS_DIR / "rerun_detection_curve.csv", index=False)
        per_project.to_csv(REPORTS_DIR / "per_project_prevalence.csv")
        pd.DataFrame([audit.__dict__]).to_csv(REPORTS_DIR / "label_audit.csv", index=False)
        print(f"\nwrote 3 CSVs to {REPORTS_DIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
