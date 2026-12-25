"""Download, join and validate the FlakeFlagger dataset.

Two facts about this dataset drive the whole module and are easy to get wrong:

1. ``test_features.csv`` and ``test_results.csv`` use *different project names*
   ("logback" vs "qos-ch-logback"), so they cannot be joined on project.
   They are joined on ``testClassName#testMethodName``, which we verify is
   globally unique -- no key in either file appears under more than one project,
   so the join cannot silently cross project boundaries.

2. The two files carry *different flakiness labels* produced by different
   detection mechanisms. See :mod:`flaky_triage.labels`. We keep both and make
   the choice explicit rather than picking one silently.
"""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .config import DATA_FILES, RAW_DIR, ZENODO_BASE

log = logging.getLogger(__name__)


class DataError(RuntimeError):
    """Raised when the dataset is missing or fails a structural check."""


# --------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------
def download(dest: Path | None = None, force: bool = False) -> list[Path]:
    """Fetch the three CSVs from Zenodo into ``dest`` (default ``data/raw``).

    Returns the list of local paths. Existing files are kept unless ``force``.
    """
    dest = dest or RAW_DIR
    dest.mkdir(parents=True, exist_ok=True)
    paths = []

    for name in DATA_FILES:
        target = dest / name
        if target.exists() and not force:
            log.info("have %s (%.1f MB)", name, target.stat().st_size / 1e6)
            paths.append(target)
            continue

        url = f"{ZENODO_BASE}/{name}"
        log.info("downloading %s -> %s", url, target)
        tmp = target.with_suffix(target.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed https URL
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
        log.info("saved %s (%.1f MB)", name, target.stat().st_size / 1e6)
        paths.append(target)

    return paths


# --------------------------------------------------------------------------
# join diagnostics
# --------------------------------------------------------------------------
@dataclass
class JoinReport:
    """What the feature/result join actually did, so it can be asserted on."""

    n_features: int = 0
    n_results: int = 0
    n_joined: int = 0
    duplicate_keys_features: int = 0
    duplicate_keys_results: int = 0
    colliding_keys: int = 0
    features_only_projects: list[str] = field(default_factory=list)
    results_only_projects: list[str] = field(default_factory=list)

    def summary(self) -> str:
        pct = 100 * self.n_joined / self.n_features if self.n_features else 0.0
        return (
            f"joined {self.n_joined:,} of {self.n_features:,} feature rows ({pct:.1f}%) "
            f"against {self.n_results:,} result rows\n"
            f"  duplicate keys dropped: {self.duplicate_keys_results} (results), "
            f"{self.duplicate_keys_features} (features)\n"
            f"  cross-project key collisions: {self.colliding_keys}\n"
            f"  projects only in features: {self.features_only_projects or 'none'}\n"
            f"  projects only in results:  {self.results_only_projects or 'none'}"
        )


def _test_key(class_name: pd.Series, method_name: pd.Series) -> pd.Series:
    return (class_name.astype(str) + "#" + method_name.astype(str)).str.lower().str.strip()


# --------------------------------------------------------------------------
# load
# --------------------------------------------------------------------------
def load_raw(raw_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the two CSVs, returning ``(features, results)`` with a ``test_key``."""
    raw_dir = raw_dir or RAW_DIR
    feat_path = raw_dir / "test_features.csv"
    res_path = raw_dir / "test_results.csv"

    missing = [p.name for p in (feat_path, res_path) if not p.exists()]
    if missing:
        raise DataError(
            f"missing {missing} in {raw_dir}. Run: python scripts/download_data.py"
        )

    features = pd.read_csv(feat_path, index_col=0)
    results = pd.read_csv(res_path)

    features["test_key"] = _test_key(features.testClassName, features.testMethodName)
    results["test_key"] = results.Test.astype(str).str.lower().str.strip()
    return features, results


def load_joined(
    raw_dir: Path | None = None,
    *,
    strict: bool = True,
) -> tuple[pd.DataFrame, JoinReport]:
    """Join features to rerun results on ``test_key``.

    With ``strict`` (default) a cross-project key collision raises, since that
    would mean the join had mixed tests from different projects together.
    """
    features, results = load_raw(raw_dir)
    report = JoinReport(n_features=len(features), n_results=len(results))

    # A key must never span projects, or joining on it would cross projects.
    report.colliding_keys = int(
        (features.groupby("test_key").project.nunique() > 1).sum()
        + (results.groupby("test_key").Project.nunique() > 1).sum()
    )
    if report.colliding_keys and strict:
        raise DataError(
            f"{report.colliding_keys} test keys span multiple projects; "
            "joining on test_key would mix projects"
        )

    report.duplicate_keys_features = int(features.test_key.duplicated().sum())
    report.duplicate_keys_results = int(results.test_key.duplicated().sum())

    features = features.drop_duplicates("test_key", keep="first")
    results = results.drop_duplicates("test_key", keep="first")

    joined = features.merge(
        results.rename(columns={"Project": "project_results"}),
        on="test_key",
        how="inner",
        validate="one_to_one",
    )
    report.n_joined = len(joined)

    feat_projects = set(features.project)
    joined_feat_projects = set(joined.project)
    report.features_only_projects = sorted(feat_projects - joined_feat_projects)
    report.results_only_projects = sorted(
        set(results.Project) - set(joined.project_results)
    )

    if joined.empty:
        raise DataError("join produced no rows -- check the test_key construction")

    return joined, report
