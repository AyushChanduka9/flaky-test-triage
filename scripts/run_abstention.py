"""Selective prediction: compare abstention signals, then gate whole projects.

Usage:
    python scripts/run_abstention.py [--label rerun] [--risk brier] [--save]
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

from flaky_triage import (  # noqa: E402
    attach_labels,
    build_matrix,
    load_joined,
    select_label,
)
from flaky_triage.calibration import expected_calibration_error  # noqa: E402
from flaky_triage.config import REPORTS_DIR  # noqa: E402
from flaky_triage.labels import LABEL_CHOICES  # noqa: E402
from flaky_triage.selective import (  # noqa: E402
    ABSTENTION_SIGNALS,
    RISK_FUNCTIONS,
    aurc,
    conformal_coverage_gap,
    project_gate_curve,
    risk_coverage_curve,
    run_selective_lopo,
    selective_risk_at,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="rerun", choices=LABEL_CHOICES)
    parser.add_argument("--risk", default="brier", choices=sorted(RISK_FUNCTIONS))
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    frame, _ = load_joined()
    frame = attach_labels(frame)
    y = select_label(frame, args.label).to_numpy()
    X = build_matrix(frame)
    projects = frame.project.to_numpy()

    print(f"label: {args.label} | risk: {args.risk}")
    print(f"{X.shape[0]:,} tests x {X.shape[1]} features | {int(y.sum()):,} positives "
          f"({100 * y.mean():.2f}%)\n")

    started = time.perf_counter()
    folds = run_selective_lopo(X, y, projects)

    pooled_y = np.concatenate([f.y_true for f in folds])
    pooled_p = np.concatenate([f.probs for f in folds])
    pooled_signals = {
        s: np.concatenate([f.signals[s] for f in folds]) for s in ABSTENTION_SIGNALS
    }

    # ---- per-test risk-coverage ------------------------------------------
    print("=" * 78)
    print("PER-TEST SELECTIVE PREDICTION  (pooled across held-out projects)")
    print("=" * 78)
    print(f"{'signal':<20}{'AURC':>9}{'risk@100%':>12}{'risk@70%':>11}"
          f"{'risk@50%':>11}{'vs random':>11}")
    print("-" * 78)

    curves: dict[str, pd.DataFrame] = {}
    scores: dict[str, float] = {}
    for signal in ABSTENTION_SIGNALS:
        curve = risk_coverage_curve(pooled_y, pooled_p, pooled_signals[signal], risk=args.risk)
        curves[signal] = curve
        scores[signal] = aurc(curve)

    floor = scores["random"]
    for signal in ABSTENTION_SIGNALS:
        curve = curves[signal]
        delta = 100 * (1 - scores[signal] / floor) if floor else float("nan")
        marker = "" if signal == "random" else f"{delta:+9.1f}%"
        print(
            f"{signal:<20}{scores[signal]:>9.5f}"
            f"{selective_risk_at(curve, 1.0):>12.5f}"
            f"{selective_risk_at(curve, 0.7):>11.5f}"
            f"{selective_risk_at(curve, 0.5):>11.5f}"
            f"{marker:>11}"
        )
    print("\n('vs random' is AURC reduction against the uninformative floor;")
    print(" a signal at or near 0% is not telling us anything.)")

    best = min((s for s in ABSTENTION_SIGNALS if s != "random"), key=lambda s: scores[s])
    print(f"\nbest signal: {best}")
    print(curves[best].to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    # The trade-off that a risk-only reading would hide.
    at70 = curves[best].loc[curves[best].coverage == 0.7]
    at50 = curves[best].loc[curves[best].coverage == 0.5]
    if not at70.empty and not at50.empty:
        print(
            f"\nRead 'positive_retention' alongside risk. At 70% coverage the retained set\n"
            f"still holds {at70.positive_retention.item():.1%} of all flaky tests; at 50% "
            f"coverage, {at50.positive_retention.item():.1%}.\n"
            f"Risk falls partly because abstention removes the hard positive cases -- which is\n"
            f"the system abstaining on the very tests it exists to find. Risk reduction alone\n"
            f"is not evidence the policy is useful; the cost model decides that."
        )

    # ---- conformal sanity check ------------------------------------------
    print()
    print("=" * 78)
    print("CONFORMAL COVERAGE UNDER PROJECT SHIFT  (target 90%)")
    print("=" * 78)
    gaps = [
        {
            "project": f.project,
            **conformal_coverage_gap(f.calib_probs, f.calib_y, f.probs, f.y_true, alpha=0.1),
        }
        for f in folds
    ]
    gap_df = pd.DataFrame(gaps)
    print(f"mean empirical coverage: {gap_df.empirical.mean():.3f}  (target 0.900)")
    print(f"mean gap               : {gap_df.gap.mean():+.3f}")
    print(f"mean set size          : {gap_df.mean_set_size.mean():.3f}  (1.0 = informative, "
          f"2.0 = says nothing)")
    print(f"projects below target  : {int((gap_df.empirical < 0.9).sum())} of {len(gap_df)}")
    print()
    print(
        gap_df.sort_values("empirical")[
            ["project", "empirical", "gap", "mean_set_size"]
        ].head(6).to_string(index=False, float_format=lambda v: f"{v:.3f}")
    )
    print(
        "\nExchangeability fails by construction here -- the shift IS the project boundary --\n"
        "so this is a measured coverage, not a guarantee. Coverage must be read next to set\n"
        "size: a set containing both labels covers trivially while saying nothing."
    )

    # ---- per-project gating ----------------------------------------------
    per_project = pd.DataFrame(
        [
            {
                "project": f.project,
                "n": len(f.y_true),
                "prevalence": float(f.y_true.mean()),
                "ece": expected_calibration_error(f.y_true, f.probs),
                "novelty": float(np.mean(f.signals["novelty"])),
                "mean_variance": float(np.mean(f.signals["ensemble_variance"])),
            }
            for f in folds
        ]
    )
    spearman = per_project.novelty.rank().corr(per_project.ece.rank())

    print()
    print("=" * 78)
    print("PER-PROJECT GATING  (can a label-free score flag bad projects in advance?)")
    print("=" * 78)
    print(f"Spearman(mean novelty, ECE)       = {spearman:+.3f}")
    print(
        f"Spearman(mean tree variance, ECE) = "
        f"{per_project.mean_variance.rank().corr(per_project.ece.rank()):+.3f}"
    )

    gate = project_gate_curve(per_project, metric="ece")
    print()
    print(gate.head(8).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    base_ece = gate.loc[gate.projects_dropped == 0, "mean_ece"].item()
    if len(gate) > 3:
        after = gate.loc[gate.projects_dropped == 3, "mean_ece"].item()
        print(
            f"\nDropping the 3 most novel-looking projects moves mean ECE "
            f"{base_ece:.4f} -> {after:.4f}, a {100 * (1 - after / base_ece):.0f}% reduction,\n"
            f"chosen without looking at any held-out label."
        )

    print(f"\nran in {time.perf_counter() - started:.1f}s on CPU")

    if args.save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        for signal, curve in curves.items():
            curve.to_csv(REPORTS_DIR / f"riskcov_{signal}_{args.risk}.csv", index=False)
        per_project.to_csv(REPORTS_DIR / "project_gate_scores.csv", index=False)
        gate.to_csv(REPORTS_DIR / "project_gate_curve.csv", index=False)
        gap_df.to_csv(REPORTS_DIR / "conformal_coverage.csv", index=False)
        print(f"wrote abstention CSVs to {REPORTS_DIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
