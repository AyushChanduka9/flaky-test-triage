"""Download the three FlakeFlagger CSVs from Zenodo into ``data/raw``.

Usage:
    python scripts/download_data.py [--force]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Make src/ importable on a fresh clone. Inlined rather than imported from a
# helper module because `python -I` drops the script's own directory from
# sys.path, which would make a helper import fail.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flaky_triage.config import DATA_FILES, RAW_DIR, ZENODO_BASE  # noqa: E402
from flaky_triage.data import download  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    total_mb = sum(DATA_FILES.values()) / 1e6
    print(f"source : {ZENODO_BASE}")
    print(f"license: CC-BY-4.0 (FlakeFlagger, doi:10.5281/zenodo.4450723)")
    print(f"files  : {', '.join(DATA_FILES)}  (~{total_mb:.1f} MB total)")
    print(f"dest   : {RAW_DIR}\n")

    paths = download(force=args.force)

    print("\nready:")
    for p in paths:
        print(f"  {p.name:<22} {p.stat().st_size / 1e6:7.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
