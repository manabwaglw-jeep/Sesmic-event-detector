"""
extract_instance_features.py
=============================
CLI entry point for the INSTANCE dataset feature extraction pipeline.

Reads the pre-existing split CSVs, loads waveforms one at a time from HDF5,
applies the standard preprocessing pipeline, and writes feature CSVs to:

    backend/data/processed/instance_features/
        ├── train_features.csv
        ├── val_features.csv
        └── test_features.csv

Usage
-----
    # Full extraction (smoke test runs first automatically)
    .venv/Scripts/python.exe backend/extract_instance_features.py

    # Smoke test only (1 EQ + 1 noise trace)
    .venv/Scripts/python.exe backend/extract_instance_features.py --smoke-only

    # Single partition
    .venv/Scripts/python.exe backend/extract_instance_features.py --partition train

    # Quiet (no progress output)
    .venv/Scripts/python.exe backend/extract_instance_features.py --quiet
"""

import argparse
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Make backend/ importable from the project root
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from app.ml.instance_features import InstanceFeatureExtractor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract waveform features from the INSTANCE seismic dataset."
    )
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        default=False,
        help="Run the smoke test on 1 EQ + 1 noise trace and exit.",
    )
    parser.add_argument(
        "--partition",
        choices=["train", "val", "test"],
        default=None,
        help="Process only a single partition instead of all three.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress per-trace progress output.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    verbose = not args.quiet

    print("\nEarthquake Guard - INSTANCE Feature Extractor")
    print("  Filter : 1.0 – 20.0 Hz (Butterworth order 4, zero-phase)")
    print("  Taper  : 5% cosine")
    print("  Features per trace: 44")

    extractor = InstanceFeatureExtractor()

    if args.smoke_only:
        extractor.smoke_test()
        return 0

    if args.partition:
        extractor.extract_partition(args.partition, verbose=verbose)
        return 0

    # Full extraction
    reports = extractor.extract_all(verbose=verbose)
    extractor.print_final_report(reports)
    return 0


if __name__ == "__main__":
    sys.exit(main())
