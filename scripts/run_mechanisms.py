"""Model order-dependent and non-order-dependent flakiness as two problems.

Usage:
    python scripts/run_mechanisms.py [--save]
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
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from flaky_triage import (  # noqa: E402
    attach_labels,
    build_matrix,
    load_joined,
    make_baseline,
    select_label,
)
from flaky_triage.config import REPORTS_DIR  # noqa: E402
from flaky_triage.evaluation import leave_one_project_out  # noqa: E402
from flaky_triage.mechanisms import (  # noqa: E402
    attach_mechanisms,
    feature_importance_divergence,
    mechanism_labels,
    od_classification_subset,
    spearman_of_importances,
    transfer_matrix,
)


def _lopo_scores(X, y, projects, *, label: str) -> pd.DataFrame:
    """Leave-one-project-out ranking scores for a single task."""
    rows = []
    importances = []
    for train_idx, test_idx, held in leave_one_project_out(projects, y):
        model = make_baseline("random_forest").fit(X.iloc[train_idx], y[train_idx])
        scores = model.predict_proba(X.iloc[test_idx])[:, 1]
        importances.append(pd.Series(model.feature_importances_, index=X.columns))
        rows.append(
            {
                "task": label,
                "project": held,
                "n": len(test_idx),
                "positives": int(y[test_idx].sum()),
                "prevalence": float(y[test_idx].mean()),
                "average_precision": float(average_precision_score(y[test_idx], scores)),
                "roc_auc": float(roc_auc_score(y[test_idx], scores))
                if 0 < y[test_idx].sum() < len(test_idx)
                else float("nan"),
            }
        )
    table = pd.DataFrame(rows)
    mean_importance = (
        pd.concat(importances, axis=1).mean(axis=1) if importances else pd.Series(dtype=float)
    )
    return table, mean_importance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    frame, _ = load_joined()
    frame = attach_labels(frame)
    frame, coverage = attach_mechanisms(frame)

    print("=" * 78)
    print("1. WHAT IDoFT ADDS")
    print("=" * 78)
    print(coverage.summary())

    started = time.perf_counter()

    # ---- task A: NOD detection (rerun labels, all projects) --------------
    X_all = build_matrix(frame)
    y_nod = select_label(frame, "rerun").to_numpy()
    proj_all = frame.project.to_numpy()
    nod_table, nod_importance = _lopo_scores(X_all, y_nod, proj_all, label="NOD")

    # ---- task B: OD classification (IDoFT-covered, known category) -------
    od_frame = od_classification_subset(frame)
    # build_matrix drops constant columns, and in a ~400-row subset more features
    # are constant than in the full frame. Reindex rather than select, so the two
    # tasks share a column space and importances stay comparable.
    X_od = build_matrix(od_frame).reindex(columns=X_all.columns, fill_value=0.0)
    y_od = mechanism_labels(od_frame).to_numpy()
    proj_od = od_frame.project.to_numpy()

    print()
    print("=" * 78)
    print("2. THE TWO TASKS")
    print("=" * 78)
    print(f"NOD detection    : {len(X_all):,} tests, {int(y_nod.sum()):,} positives "
          f"({100 * y_nod.mean():.2f}%), {len(set(proj_all))} projects")
    print(f"OD classification: {len(X_od):,} tests, {int(y_od.sum()):,} positives "
          f"({100 * y_od.mean():.1f}%), {len(set(proj_od))} projects")
    print(
        "\nThe OD task is 'given a test IDoFT confirmed flaky, is the mechanism\n"
        "order-dependent?' -- both classes are verified. Treating every uncovered test\n"
        "as non-OD would be positive-unlabelled learning, since IDoFT is not a census."
    )

    od_table, od_importance = _lopo_scores(X_od, y_od, proj_od, label="OD")

    print()
    print("=" * 78)
    print("3. PER-TASK PERFORMANCE  (leave-one-project-out)")
    print("=" * 78)
    print("PR-AUC must be read against the base rate: a random ranker scores AP equal")
    print("to prevalence, so 'lift' is what says whether the model adds anything.\n")
    for name, table in (("NOD detection", nod_table), ("OD classification", od_table)):
        if table.empty:
            print(f"{name:<20} no scoreable folds")
            continue
        base = table.prevalence.mean()
        ap = table.average_precision.mean()
        print(
            f"{name:<20} PR-AUC {ap:.3f} | base rate {base:.3f} | "
            f"lift {ap / base if base else float('nan'):.2f}x | "
            f"ROC-AUC {table.roc_auc.mean(skipna=True):.3f} | {len(table)} folds"
        )
    print()
    print(od_table[["project", "n", "positives", "prevalence", "average_precision", "roc_auc"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- task C: cross-mechanism transfer --------------------------------
    print()
    print("=" * 78)
    print("4. CROSS-MECHANISM TRANSFER  (ROC-AUC; 0.500 = no transfer)")
    print("=" * 78)
    print("Each cell holds out the evaluation project, so no fold trains on the tests")
    print("it is scored against.\n")

    scores: dict[tuple[str, str], float] = {}
    od_projects = sorted(set(proj_od[y_od == 1]))

    # NOD-trained -> OD labels, and OD-trained -> OD labels, on the same folds.
    nod_on_od, od_on_od = [], []
    for held in od_projects:
        te = proj_od == held
        if y_od[te].sum() == 0 or y_od[te].sum() == te.sum():
            continue

        # NOD model: trained on other projects' rerun labels only.
        tr_all = proj_all != held
        if y_nod[tr_all].sum() == 0:
            continue
        nod_model = make_baseline("random_forest").fit(X_all[tr_all], y_nod[tr_all])
        nod_on_od.append(roc_auc_score(y_od[te], nod_model.predict_proba(X_od[te])[:, 1]))

        # OD model: trained on other projects' OD labels.
        tr_od = ~te
        if 0 < y_od[tr_od].sum() < tr_od.sum():
            od_model = make_baseline("random_forest").fit(X_od[tr_od], y_od[tr_od])
            od_on_od.append(roc_auc_score(y_od[te], od_model.predict_proba(X_od[te])[:, 1]))

    # OD-trained -> NOD labels, on projects the OD model never saw.
    od_on_nod = []
    for held in sorted(set(proj_all)):
        te_all = proj_all == held
        tr_od = proj_od != held
        if y_nod[te_all].sum() == 0 or y_nod[te_all].sum() == te_all.sum():
            continue
        if not (0 < y_od[tr_od].sum() < tr_od.sum()):
            continue
        od_model = make_baseline("random_forest").fit(X_od[tr_od], y_od[tr_od])
        od_on_nod.append(roc_auc_score(y_nod[te_all], od_model.predict_proba(X_all[te_all])[:, 1]))

    if nod_on_od:
        scores[("NOD", "OD")] = float(np.mean(nod_on_od))
    if od_on_od:
        scores[("OD", "OD")] = float(np.mean(od_on_od))
    if od_on_nod:
        scores[("OD", "NOD")] = float(np.mean(od_on_nod))
    if not nod_table.empty:
        scores[("NOD", "NOD")] = float(nod_table.roc_auc.mean(skipna=True))

    print(transfer_matrix(scores).to_string(float_format=lambda v: f"{v:.3f}"))

    same = [scores.get(("NOD", "NOD")), scores.get(("OD", "OD"))]
    cross = [scores.get(("NOD", "OD")), scores.get(("OD", "NOD"))]
    same = [s for s in same if s is not None]
    cross = [s for s in cross if s is not None]
    if same and cross:
        print(
            f"\nmatched mechanism: {np.mean(same):.3f}   "
            f"crossed mechanism: {np.mean(cross):.3f}"
        )
        print(
            "A model trained on one mechanism ranking the other near 0.500 is direct\n"
            "evidence these are two problems sharing a name, not one task."
        )

    # ---- task D: do different features matter? ---------------------------
    print()
    print("=" * 78)
    print("5. DO THE MECHANISMS USE DIFFERENT FEATURES?")
    print("=" * 78)
    rho = spearman_of_importances(nod_importance, od_importance)
    print(f"Spearman(NOD importances, OD importances) = {rho:+.3f}")
    od_auc = od_table.roc_auc.mean(skipna=True) if not od_table.empty else float("nan")
    print(
        f"\nCaveat: the OD importances come from a model at ROC-AUC {od_auc:.3f}. Feature\n"
        "rankings read off a model that barely ranks are weak evidence, so treat the\n"
        "agreement below as shared *confounding* (both mechanisms favour big, slow,\n"
        "heavily-covered tests) rather than shared mechanism signal.\n"
    )
    div = feature_importance_divergence(nod_importance, od_importance, top_n=10)
    print(
        div.rename(columns={"importance_a": "NOD", "importance_b": "OD"})
        .to_string(float_format=lambda v: f"{v:.4f}")
    )

    print(f"\nran in {time.perf_counter() - started:.1f}s on CPU")

    if args.save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        pd.concat([nod_table, od_table]).to_csv(
            REPORTS_DIR / "mechanism_per_task.csv", index=False
        )
        transfer_matrix(scores).to_csv(REPORTS_DIR / "mechanism_transfer.csv")
        pd.concat(
            [nod_importance.rename("NOD"), od_importance.rename("OD")], axis=1
        ).to_csv(REPORTS_DIR / "mechanism_importances.csv")
        print(f"wrote mechanism CSVs to {REPORTS_DIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
