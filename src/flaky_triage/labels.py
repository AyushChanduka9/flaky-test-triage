"""Label definitions and the disagreement between them.

The FlakeFlagger release ships two independent flakiness labels, and they
disagree on roughly 900 tests. They are not redundant -- they detect different
*mechanisms* of flakiness:

``label_rerun``
    From ``test_results.csv``: the test was observed both passing and failing
    across 10,000 reruns *in the original test order*. This catches
    non-order-dependent (NOD) flakiness -- concurrency, timing, randomness.

``label_tool``
    From ``test_features.csv`` (``flaky_source`` is iDFlakies or DeFlaker).
    iDFlakies detects *order-dependent* (OD) flakiness by permuting test order.
    Same-order reruns can never catch an OD test, no matter how many you run.

So a test labelled flaky by tooling that never failed in 10,000 reruns is not a
labelling error -- it is most likely order-dependent. Treating either label as
"the" ground truth silently redefines the task. We expose all three options and
force the caller to choose.

Reference: Lam et al., "iDFlakies: A Framework for Detecting and Partially
Classifying Flaky Tests" (ICST 2019).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

#: Selectable label definitions.
LABEL_CHOICES = ("rerun", "tool", "union", "agreed")

DEFAULT_LABEL = "rerun"


def attach_labels(joined: pd.DataFrame) -> pd.DataFrame:
    """Add the four candidate label columns to a joined frame."""
    out = joined.copy()
    out["label_rerun"] = out["IsFlaky"].fillna(0).astype(int)
    out["label_tool"] = out["flaky"].fillna(0).astype(int)
    out["label_union"] = (out.label_rerun | out.label_tool).astype(int)
    out["label_agreed"] = (out.label_rerun & out.label_tool).astype(int)
    return out


def select_label(frame: pd.DataFrame, choice: str = DEFAULT_LABEL) -> pd.Series:
    """Return the chosen label column as ``y``.

    ``agreed`` keeps only tests both sources call flaky; it is the most precise
    and the most pessimistic, and it shrinks the positive class severely.
    """
    if choice not in LABEL_CHOICES:
        raise ValueError(f"label must be one of {LABEL_CHOICES}, got {choice!r}")
    return frame[f"label_{choice}"].rename("y")


# --------------------------------------------------------------------------
# audit
# --------------------------------------------------------------------------
@dataclass
class LabelAudit:
    """Cross-tabulation of the two label sources."""

    n: int
    both_flaky: int
    rerun_only: int
    tool_only: int
    neither: int

    @property
    def raw_agreement(self) -> float:
        return (self.both_flaky + self.neither) / self.n if self.n else 0.0

    @property
    def cohen_kappa(self) -> float:
        """Chance-corrected agreement.

        Raw agreement is misleading at a ~3% base rate: a model calling
        everything non-flaky already "agrees" ~97% of the time. Kappa corrects
        for that and is the number worth reporting.
        """
        a, b, c, d = self.both_flaky, self.rerun_only, self.tool_only, self.neither
        n = self.n
        if n == 0:
            return 0.0
        po = (a + d) / n
        p_yes = ((a + b) / n) * ((a + c) / n)
        p_no = ((c + d) / n) * ((b + d) / n)
        pe = p_yes + p_no
        return (po - pe) / (1 - pe) if pe < 1 else 0.0

    @property
    def jaccard_positive(self) -> float:
        """Overlap of the two *positive* sets -- the number that actually matters."""
        union = self.both_flaky + self.rerun_only + self.tool_only
        return self.both_flaky / union if union else 0.0

    def summary(self) -> str:
        return (
            f"tests compared        : {self.n:,}\n"
            f"flaky by both sources : {self.both_flaky:,}\n"
            f"rerun-only (NOD-like) : {self.rerun_only:,}\n"
            f"tool-only  (OD-like)  : {self.tool_only:,}\n"
            f"flaky by neither      : {self.neither:,}\n"
            f"\n"
            f"raw agreement         : {self.raw_agreement:6.2%}  <- inflated by class imbalance\n"
            f"Cohen's kappa         : {self.cohen_kappa:6.3f}  <- chance-corrected\n"
            f"Jaccard on positives  : {self.jaccard_positive:6.2%}  <- overlap of the flaky sets"
        )


def audit_labels(frame: pd.DataFrame) -> LabelAudit:
    """Compare the two label sources on a frame produced by :func:`attach_labels`."""
    rerun = frame.label_rerun.astype(bool)
    tool = frame.label_tool.astype(bool)
    return LabelAudit(
        n=len(frame),
        both_flaky=int((rerun & tool).sum()),
        rerun_only=int((rerun & ~tool).sum()),
        tool_only=int((~rerun & tool).sum()),
        neither=int((~rerun & ~tool).sum()),
    )


def rerun_detection_curve(
    frame: pd.DataFrame,
    budgets: tuple[int, ...] = (1, 2, 5, 10, 25, 50, 100, 500, 1000),
) -> pd.DataFrame:
    """How many rerun-flaky tests a given rerun budget would actually catch.

    Uses ``FirstFailingRunID`` -- the first run index at which the test failed.
    This is the empirical answer to "why not just rerun the test?".

    Caveat worth stating in any write-up: a few ``FirstFailingRunID`` values
    exceed the documented 10,000 reruns, so the far tail of this distribution is
    unreliable. Small budgets (<=100), which is where the practical argument
    lives, are unaffected.
    """
    flaky = frame[frame.label_rerun == 1]
    first = pd.to_numeric(flaky.FirstFailingRunID, errors="coerce")
    first = first[first >= 0]

    rows = [
        {
            "rerun_budget": b,
            "caught": int((first <= b).sum()),
            "total_flaky": len(first),
            "pct_caught": 100 * float((first <= b).mean()) if len(first) else 0.0,
        }
        for b in budgets
    ]
    return pd.DataFrame(rows)
