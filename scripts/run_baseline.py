"""Run the baseline under both protocols and report the generalisation gap.

Usage:
    python scripts/run_baseline.py --model random_forest --label rerun [--save]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# See download_data.py for why this is inlined rather than imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flaky_triage import (  # noqa: E402
    attach_labels,
    build_matrix,
    compare_protocols,
    load_joined,
    make_baseline,
    select_label,
)
from flaky_triage.baseline import BASELINES  # noqa: E402
from flaky_triage.config import REPORTS_DIR  # noqa: E402
from flaky_triage.labels import LABEL_CHOICES  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="random_forest", choices=BASELINES)
    parser.add_argument("--label", default="rerun", choices=LABEL_CHOICES)
    parser.add_argument("--save", action="store_true", help="write per-fold CSVs to reports/")
    args = parser.parse_args()

    frame, join_report = load_joined()
    frame = attach_labels(frame)
    y = select_label(frame, args.label).to_numpy()
    X = build_matrix(frame)
    projects = frame.project.to_numpy()

    print(f"model   : {args.model}")
    print(f"label   : {args.label}")
    print(f"matrix  : {X.shape[0]:,} tests x {X.shape[1]} features")
    print(f"positives: {int(y.sum()):,} ({100 * y.mean():.2f}%)")
    print(f"projects: {len(set(projects))}\n")

    started = time.perf_counter()
    estimator = make_baseline(args.model)
    naive, honest = compare_protocols(estimator, X, y, projects)
    elapsed = time.perf_counter() - started

    print("=" * 72)
    print("PROTOCOL COMPARISON")
    print("=" * 72)
    print(naive.summary())
    print(honest.summary())

    naive_ap = naive.aggregate()["average_precision"]
    honest_ap = honest.aggregate()["average_precision"]
    if honest_ap > 0:
        print(
            f"\nPR-AUC falls {naive_ap / honest_ap:.1f}x when the split stops leaking projects "
            f"({naive_ap:.3f} -> {honest_ap:.3f})."
        )

    print()
    print("=" * 72)
    print("WHERE IT FAILS  (worst held-out projects by PR-AUC)")
    print("=" * 72)
    cols = ["fold", "n", "positives", "prevalence", "average_precision", "ap_lift", "roc_auc"]
    worst = honest.folds.sort_values("average_precision")[cols].head(8)
    print(worst.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    n_folds = len(honest.folds)
    worse_than_random = int((honest.folds.roc_auc < 0.5).sum())
    no_lift = int((honest.folds.ap_lift <= 1).sum())
    print(
        f"\n{worse_than_random} of {n_folds} held-out projects rank worse than chance "
        f"(ROC-AUC < 0.5); {no_lift} gain nothing over a random ranker (AP lift <= 1x)."
        f"\nAP lift is unstable on folds holding a single positive, so treat ROC-AUC as the"
        f"\nclearer signal there. Either way: this is the honest starting point for triage."
    )
    print(f"\nran in {elapsed:.1f}s on CPU")

    if args.save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        stem = f"{args.model}_{args.label}"
        honest.folds.to_csv(REPORTS_DIR / f"lopo_{stem}.csv", index=False)
        naive.folds.to_csv(REPORTS_DIR / f"randomcv_{stem}.csv", index=False)
        print(f"wrote per-fold CSVs to {REPORTS_DIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
