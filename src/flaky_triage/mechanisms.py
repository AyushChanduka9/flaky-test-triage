"""Order-dependent vs non-order-dependent flakiness, as two separate problems.

The label audit showed FlakeFlagger's two label sources barely agree
(Cohen's kappa 0.110) and suggested they detect different *mechanisms*. That was
an inference. This module replaces it with explicit third-party labels from
IDoFT, the International Dataset of Flaky Tests, which records a detected
mechanism per test.

Why the mechanisms must be modelled apart
-----------------------------------------
Joining IDoFT onto FlakeFlagger gives a direct answer:

===============================  =========  =========
IDoFT order-dependent            not rerun  rerun
                                 flaky      flaky
===============================  =========  =========
no                                  25,131        773
yes                                    178         52
===============================  =========  =========

**178 of 230 order-dependent tests never failed once in 10,000 same-order
reruns.** That is not a labelling disagreement, it is a structural blind spot:
rerunning in a fixed order cannot expose a failure that requires a different
order. A model trained on rerun-derived labels is therefore trained on NOD
flakiness only, and its silence about OD tests is by construction, not by error.

Category semantics
------------------
Taken from the IDoFT readme, not guessed. The important trap is ``UD``: the
documentation says to "use ``UD`` if you do not know the category", so those rows
are *unlabelled*, not a mechanism, and are excluded rather than scored.

Joining
-------
IDoFT keys on the fully-qualified ``package.Class.method`` name. Two caveats,
both verified rather than assumed:

* Only 2 of IDoFT's 8,985 test keys appear under more than one repository, and
  neither occurs in the joined subset -- so joining on test name does not mix
  projects.
* Repository names drift. ``incubator-dubbo`` became ``dubbo`` and
  ``elastic-job-lite`` became ``shardingsphere-elasticjob``; both account for
  real matches and are whitelisted in :data:`KNOWN_REPO_RENAMES` rather than
  silently accepted.
"""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_DIR

log = logging.getLogger(__name__)

IDOFT_BASE = "https://raw.githubusercontent.com/TestingResearchIllinois/idoft/main"

#: Java datasets only; the Python one covers no FlakeFlagger project.
IDOFT_FILES = ("pr-data.csv", "gr-data.csv")

TEST_NAME_COLUMN = "Fully-Qualified Test Name (packageName.ClassName.methodName)"

#: Failure depends on the order tests run in.
ORDER_DEPENDENT = frozenset({"OD", "OD-Brit", "OD-Vic", "NDOD"})

#: Non-deterministic but order-independent.
ORDER_INDEPENDENT = frozenset({"NOD", "NDOI", "NIO"})

#: Known mechanisms that are neither cleanly OD nor NOD.
ENVIRONMENT_DEPENDENT = frozenset({"ID", "ID-HtF", "OSD", "TD", "TZD"})

#: Explicitly "category unknown" -- excluded from every mechanism comparison.
UNKNOWN_CATEGORY = frozenset({"UD"})

#: Repositories renamed between the two datasets' snapshots.
KNOWN_REPO_RENAMES: dict[str, str] = {
    "incubator-dubbo": "dubbo",
    "elastic-job-lite": "shardingsphere-elasticjob",
}


class MechanismError(RuntimeError):
    """Raised when the IDoFT data is missing or fails a structural check."""


# --------------------------------------------------------------------------
# download / load
# --------------------------------------------------------------------------
def download_idoft(dest: Path | None = None, force: bool = False) -> list[Path]:
    """Fetch IDoFT's Java CSVs (~1 MB) into ``data/raw``."""
    dest = dest or RAW_DIR
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in IDOFT_FILES:
        target = dest / f"idoft-{name}"
        if target.exists() and not force:
            paths.append(target)
            continue
        tmp = target.with_suffix(target.suffix + ".part")
        try:
            urllib.request.urlretrieve(f"{IDOFT_BASE}/{name}", tmp)  # noqa: S310
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
        log.info("saved %s (%.2f MB)", target.name, target.stat().st_size / 1e6)
        paths.append(target)
    return paths


def _repo_from_url(urls: pd.Series) -> pd.Series:
    return urls.astype(str).str.rstrip("/").str.rsplit("/", n=1).str[-1].str.lower()


def classify_category(category: object) -> dict[str, bool]:
    """Map one IDoFT ``Category`` cell to mechanism-family flags.

    Compound categories are semicolon-separated (``NDOD;TD``), so a test can
    belong to more than one family and each flag is independent.
    """
    parts = {p.strip() for p in str(category).split(";") if p.strip()}
    return {
        "mech_od": bool(parts & ORDER_DEPENDENT),
        "mech_nod": bool(parts & ORDER_INDEPENDENT),
        "mech_env": bool(parts & ENVIRONMENT_DEPENDENT),
        "mech_unknown": bool(parts & UNKNOWN_CATEGORY),
    }


def load_idoft(raw_dir: Path | None = None) -> pd.DataFrame:
    """Load IDoFT with a join key and mechanism flags."""
    raw_dir = raw_dir or RAW_DIR
    frames = []
    for name in IDOFT_FILES:
        path = raw_dir / f"idoft-{name}"
        if not path.exists():
            raise MechanismError(
                f"missing {path.name}. Run: python scripts/download_idoft.py"
            )
        frames.append(pd.read_csv(path))

    idoft = pd.concat(frames, ignore_index=True)
    idoft["test_fqn"] = idoft[TEST_NAME_COLUMN].astype(str).str.lower().str.strip()
    idoft["idoft_repo"] = _repo_from_url(idoft["Project URL"])

    flags = pd.DataFrame(
        [classify_category(c) for c in idoft.Category], index=idoft.index
    )
    idoft = pd.concat([idoft, flags], axis=1)

    # A key used by two repositories would make a name-only join unsafe.
    ambiguous = idoft.groupby("test_fqn").idoft_repo.nunique()
    idoft["key_ambiguous"] = idoft.test_fqn.isin(set(ambiguous[ambiguous > 1].index))
    return idoft


# --------------------------------------------------------------------------
# join
# --------------------------------------------------------------------------
@dataclass
class MechanismCoverage:
    """What IDoFT adds to the FlakeFlagger frame."""

    n_tests: int
    n_covered: int
    n_od: int
    n_nod: int
    n_env: int
    n_unknown: int
    n_ambiguous_dropped: int
    od_invisible_to_reruns: int
    od_and_rerun_flaky: int
    projects_with_od: int

    @property
    def od_blind_spot(self) -> float:
        total = self.od_invisible_to_reruns + self.od_and_rerun_flaky
        return self.od_invisible_to_reruns / total if total else float("nan")

    def summary(self) -> str:
        return (
            f"FlakeFlagger tests        : {self.n_tests:,}\n"
            f"covered by IDoFT          : {self.n_covered:,}\n"
            f"  order-dependent (OD)    : {self.n_od:,}  across "
            f"{self.projects_with_od} projects\n"
            f"  order-independent (NOD) : {self.n_nod:,}\n"
            f"  environment/impl        : {self.n_env:,}\n"
            f"  UD = unknown, excluded  : {self.n_unknown:,}\n"
            f"  ambiguous keys dropped  : {self.n_ambiguous_dropped:,}\n"
            f"\n"
            f"OD tests never caught by 10,000 same-order reruns: "
            f"{self.od_invisible_to_reruns:,} of "
            f"{self.od_invisible_to_reruns + self.od_and_rerun_flaky:,} "
            f"({self.od_blind_spot:.1%})\n"
            f"Rerunning in a fixed order cannot expose order-dependent failure, so a\n"
            f"model trained on rerun labels is a NOD model whatever we call it."
        )


def attach_mechanisms(
    frame: pd.DataFrame, raw_dir: Path | None = None
) -> tuple[pd.DataFrame, MechanismCoverage]:
    """Add mechanism flags to a joined FlakeFlagger frame.

    Adds ``mech_od``, ``mech_nod``, ``mech_env``, ``mech_unknown``,
    ``idoft_covered`` and ``idoft_category``. Tests absent from IDoFT get all
    flags ``False`` and ``idoft_covered`` ``False`` -- absence is *not* evidence
    the test is order-independent, which is why only covered tests are ever used
    for the OD task.
    """
    idoft = load_idoft(raw_dir)

    out = frame.copy()
    out["test_fqn"] = (
        out.testClassName.astype(str) + "." + out.testMethodName.astype(str)
    ).str.lower().str.strip()

    usable = idoft[~idoft.key_ambiguous]
    n_ambiguous = int(
        out.test_fqn.isin(set(idoft[idoft.key_ambiguous].test_fqn)).sum()
    )

    cols = ["test_fqn", "Category", "mech_od", "mech_nod", "mech_env", "mech_unknown"]
    merged = out.merge(
        usable[cols].drop_duplicates("test_fqn").rename(columns={"Category": "idoft_category"}),
        on="test_fqn",
        how="left",
        validate="one_to_one",
    )

    flag_cols = ["mech_od", "mech_nod", "mech_env", "mech_unknown"]
    for col in flag_cols:
        # Cast before filling: the merge introduces object dtype for unmatched
        # rows, and filling an object column is deprecated in pandas 2.x.
        merged[col] = merged[col].astype("boolean").fillna(False).astype(bool)
    merged["idoft_covered"] = merged.idoft_category.notna()

    rerun = merged.get("label_rerun", merged.get("IsFlaky"))
    rerun = pd.Series(rerun, index=merged.index).fillna(0).astype(int)

    coverage = MechanismCoverage(
        n_tests=len(merged),
        n_covered=int(merged.idoft_covered.sum()),
        n_od=int(merged.mech_od.sum()),
        n_nod=int(merged.mech_nod.sum()),
        n_env=int(merged.mech_env.sum()),
        n_unknown=int(merged.mech_unknown.sum()),
        n_ambiguous_dropped=n_ambiguous,
        od_invisible_to_reruns=int((merged.mech_od & (rerun == 0)).sum()),
        od_and_rerun_flaky=int((merged.mech_od & (rerun == 1)).sum()),
        projects_with_od=int(merged.loc[merged.mech_od, "project"].nunique()),
    )
    return merged, coverage


# --------------------------------------------------------------------------
# task construction
# --------------------------------------------------------------------------
def od_classification_subset(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows for the OD task: IDoFT-covered tests with a known category.

    Framed as *mechanism classification* rather than detection: given a test
    IDoFT has already confirmed flaky, is the mechanism order-dependent? Both
    classes are then verified labels. The alternative -- treating every
    uncovered test as non-OD -- would be positive-unlabelled learning, since
    IDoFT is not an exhaustive census of any project.
    """
    subset = frame[frame.idoft_covered & ~frame.mech_unknown]
    return subset.copy()


def mechanism_labels(frame: pd.DataFrame) -> pd.Series:
    """Binary OD label for :func:`od_classification_subset` rows."""
    return frame.mech_od.astype(int).rename("y_od")


def feature_importance_divergence(
    importance_a: pd.Series, importance_b: pd.Series, top_n: int = 10
) -> pd.DataFrame:
    """Side-by-side feature rankings for two models, with rank movement.

    If the two mechanisms were one problem, the rankings would broadly agree.
    """
    a = importance_a.rename("importance_a")
    b = importance_b.reindex(a.index).rename("importance_b")
    table = pd.concat([a, b], axis=1)
    table["rank_a"] = table.importance_a.rank(ascending=False)
    table["rank_b"] = table.importance_b.rank(ascending=False)
    table["rank_shift"] = (table.rank_a - table.rank_b).abs()
    return table.sort_values("importance_a", ascending=False).head(top_n)


def spearman_of_importances(a: pd.Series, b: pd.Series) -> float:
    """Rank correlation between two feature-importance vectors."""
    common = a.index.intersection(b.index)
    if len(common) < 3:
        return float("nan")
    return float(a[common].rank().corr(b[common].rank()))


def transfer_matrix(scores: dict[tuple[str, str], float]) -> pd.DataFrame:
    """Shape ``{(trained_on, evaluated_on): metric}`` into a readable matrix."""
    rows = sorted({k[0] for k in scores})
    cols = sorted({k[1] for k in scores})
    return pd.DataFrame(
        [[scores.get((r, c), np.nan) for c in cols] for r in rows],
        index=[f"trained on {r}" for r in rows],
        columns=[f"eval on {c}" for c in cols],
    )
