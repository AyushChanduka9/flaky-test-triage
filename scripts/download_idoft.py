"""Download IDoFT's Java flaky-test datasets (mechanism labels) into data/raw.

Usage:
    python scripts/download_idoft.py [--force]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# See download_data.py for why this is inlined rather than imported.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flaky_triage.config import RAW_DIR  # noqa: E402
from flaky_triage.mechanisms import IDOFT_BASE, IDOFT_FILES, download_idoft  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(f"source : {IDOFT_BASE}")
    print("project: IDoFT (International Dataset of Flaky Tests), UIUC")
    print(f"files  : {', '.join(IDOFT_FILES)}  (~1 MB total)")
    print(f"dest   : {RAW_DIR}\n")

    for path in download_idoft(force=args.force):
        print(f"  {path.name:<24} {path.stat().st_size / 1e6:6.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
