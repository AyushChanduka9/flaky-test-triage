"""Calibrate the baseline and test whether the calibration survives a project shift.

Usage:
    python scripts/run_calibration.py [--model random_forest] [--label rerun] [--save]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# See download_data.py for why this is inlined rather than imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from flaky_triage import (  # noqa: E402
    attach_labels,
    build_matrix,
    load_joined,
    make_baseline,
    select_label,
)
from flaky_triage.baseline import BASELINES  # noqa: E402
from flaky_triage.calibration import (  # noqa: E402
    CALIBRATORS,
    prior_correct,
    reliability_curve,
    run_calibrated_lopo,
    score_calibration,
)
from flaky_triage.config import REPORTS_DIR  # noqa: E402
from flaky_triage.labels import LABEL_CHOICES  # noqa: E402


def _fold_table(folds, *, oracle: bool = False) -> pd.DataFrame:
    rows = []
    for f in folds:
        probs = (
            prior_correct(f.probs, f.source_prevalence, float(f.y_true.mean()))
            if oracle
            else f.probs
        )
        row = {
            "project": f.project,
            "n": f.n,
            "positives": f.positives,
            "prevalence": float(f.y_true.mean()),
            "average_precision": float(average_precision_score(f.y_true, probs)),
        }
        row.update(score_calibration(f.y_true, probs))
        rows.append(row)
    return pd.DataFrame(rows)


def _summarise(name: str, table: pd.DataFrame) -> str:
    """One line per calibrator.

    Slope and intercept are reported as medians: a couple of folds produce
    extreme fits (a project where the model has almost no signal yields a
    near-vertical recalibration curve), and the mean is not robust to those.
    """
    return (
        f"{name:<22} PR-AUC {table.average_precision.mean():.3f} | "
        f"ECE {table.ece.mean():.4f} | "
        f"slope {table.calibration_slope.median(skipna=True):6.3f} | "
        f"intercept {table.calibration_intercept.median(skipna=True):7.3f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="random_forest", choices=BASELINES)
    parser.add_argument("--label", default="rerun", choices=LABEL_CHOICES)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    frame, _ = load_joined()
    frame = attach_labels(frame)
    y = select_label(frame, args.label).to_numpy()
    X = build_matrix(frame)
    projects = frame.project.to_numpy()

    print(f"model: {args.model} | label: {args.label}")
    print(f"{X.shape[0]:,} tests x {X.shape[1]} features | {int(y.sum()):,} positives "
          f"({100 * y.mean():.2f}%) | {len(set(projects))} projects\n")

    started = time.perf_counter()
    tables: dict[str, pd.DataFrame] = {}
    fold_sets = {}

    for method in CALIBRATORS:
        folds = run_calibrated_lopo(
            make_baseline(args.model), X, y, projects, method=method
        )
        fold_sets[method] = folds
        tables[method] = _fold_table(folds)

    print("=" * 78)
    print("CALIBRATION UNDER LEAVE-ONE-PROJECT-OUT")
    print("=" * 78)
    print("(ECE lower is better; perfect calibration is slope 1.000, intercept 0.000)")
    print("(slope/intercept are medians -- see _summarise for why)\n")
    for method in CALIBRATORS:
        print(_summarise(f"{method}", tables[method]))

    sig = tables["sigmoid"]
    print(
        f"\ncorr(held-out project flake rate, ECE) = "
        f"{sig.prevalence.corr(sig.ece):.3f}\n"
        f"Calibration error is almost entirely a function of how far the new project's\n"
        f"flake rate sits from the ~3% rate the model trained on. Mean predicted\n"
        f"probability spans only {sig.mean_predicted.min():.3f}-{sig.mean_predicted.max():.3f} "
        f"across folds, while true prevalence spans\n"
        f"{sig.prevalence.min():.4f}-{sig.prevalence.max():.4f} -- the output range cannot "
        f"track the real variation."
    )

    # ---- oracle prevalence correction -------------------------------------
    oracle = _fold_table(fold_sets["sigmoid"], oracle=True)
    print()
    print("=" * 78)
    print("DECOMPOSITION: how much is just base-rate shift?")
    print("=" * 78)
    print(_summarise("sigmoid", tables["sigmoid"]))
    print(_summarise("+ oracle prevalence", oracle))
    before, after = tables["sigmoid"].ece.mean(), oracle.ece.mean()
    if before > 0:
        merged = sig[["project", "prevalence", "ece"]].merge(
            oracle[["project", "ece"]], on="project", suffixes=("_sig", "_oracle")
        )
        helped = int((merged.ece_oracle < merged.ece_sig).sum())
        print(
            f"\nAn oracle base-rate correction removes {100 * (1 - after / before):.0f}% of the "
            f"calibration error ({before:.4f} -> {after:.4f})\nwhile leaving ranking untouched "
            f"(PR-AUC {tables['sigmoid'].average_precision.mean():.3f} -> "
            f"{oracle.average_precision.mean():.3f}), since it is monotone.\n"
            f"\nBut it helps only {helped} of {len(merged)} projects and makes "
            f"{len(merged) - helped} *worse*. Knowing the true base\nrate is necessary and not "
            f"sufficient: on projects where the model has little signal,\nshifting probabilities "
            f"upward just produces confident errors. That is the case for\nabstention rather than "
            f"more recalibration."
        )

    # ---- worst folds ------------------------------------------------------
    print()
    print("=" * 78)
    print("WORST-CALIBRATED PROJECTS  (sigmoid, by ECE)")
    print("=" * 78)
    cols = ["project", "n", "positives", "prevalence", "mean_predicted",
            "observed_rate", "prevalence_ratio", "ece"]
    print(
        tables["sigmoid"].sort_values("ece", ascending=False)[cols]
        .head(8)
        .to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )

    # ---- pooled reliability ----------------------------------------------
    pooled_y = np.concatenate([f.y_true for f in fold_sets["sigmoid"]])
    pooled_p = np.concatenate([f.probs for f in fold_sets["sigmoid"]])
    print()
    print("=" * 78)
    print("POOLED RELIABILITY CURVE  (sigmoid, all held-out projects)")
    print("=" * 78)
    curve = reliability_curve(pooled_y, pooled_p)
    print(curve.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print(f"\nran in {time.perf_counter() - started:.1f}s on CPU")

    if args.save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        for method, table in tables.items():
            table.to_csv(REPORTS_DIR / f"calibration_{method}_{args.model}.csv", index=False)
        oracle.to_csv(REPORTS_DIR / f"calibration_oracle_{args.model}.csv", index=False)
        curve.to_csv(REPORTS_DIR / f"reliability_{args.model}.csv", index=False)
        print(f"wrote calibration CSVs to {REPORTS_DIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
