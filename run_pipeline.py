"""
run_pipeline.py – One-command orchestrator for the full data-engineering pipeline
=================================================================================
    python run_pipeline.py                  # full pipeline
    python run_pipeline.py --skip-download  # clean + validate only (use existing raw/)
    python run_pipeline.py --ids 2 3        # only datasets 2 and 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the project root is on sys.path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_collector import collect_all
from src.data_cleaner import clean_all
from src.data_validator import validate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full AD data pipeline")
    parser.add_argument("--ids", nargs="*", type=int,
                        help="Catalog rank numbers to process")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip download step, use existing raw/ files")
    parser.add_argument("--force", action="store_true",
                        help="Re-download existing files")
    args = parser.parse_args()

    print("=" * 70)
    print("  ANAEROBIC DIGESTION – DATA ENGINEERING PIPELINE")
    print("=" * 70)

    # Step 1: Collect
    if not args.skip_download:
        print("\n\n▶  STEP 1 / 3 — DATA COLLECTION")
        print("─" * 40)
        collect_all(ids=args.ids, force=args.force)
    else:
        print("\n\n⏭  STEP 1 / 3 — DATA COLLECTION (skipped)")

    # Step 2: Clean
    print("\n\n▶  STEP 2 / 3 — DATA CLEANING & MAPPING")
    print("─" * 40)
    combined = clean_all(ids=args.ids)

    # Step 3: Validate
    print("\n\n▶  STEP 3 / 3 — DATA VALIDATION")
    print("─" * 40)
    processed_path = ROOT / "data" / "processed" / "combined_ad_dataset.csv"
    if processed_path.exists():
        validate(processed_path)
    else:
        print("⚠  No combined dataset to validate.")

    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
