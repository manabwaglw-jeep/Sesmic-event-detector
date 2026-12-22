"""
split_dataset.py
================
CLI entry point for the INSTANCE dataset train/val/test splitter.

Computes a reproducible, leakage-free split and saves the resulting
CSV metadata files under:

    backend/data/processed/instance_splits/
        ├── train.csv
        ├── val.csv
        ├── test.csv
        └── split_manifest.json

Usage
-----
    # From the project root:
    .venv/Scripts/python.exe backend/split_dataset.py

    # Optionally override the random seed:
    .\.venv\Scripts\python.exe backend/split_dataset.py --seed 123

    # Optionally override split ratios:
    .\.venv\Scripts\python.exe backend/split_dataset.py --train 0.80 --val 0.10 --test 0.10
"""

import argparse
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Make the backend/ directory importable from the project root
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from app.ml.splitter import InstanceSplitter, RANDOM_SEED


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create reproducible train/val/test splits for the INSTANCE dataset."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed for reproducibility (default: {RANDOM_SEED}).",
    )
    parser.add_argument(
        "--train",
        type=float,
        default=0.70,
        help="Fraction of earthquake events for training (default: 0.70).",
    )
    parser.add_argument(
        "--val",
        type=float,
        default=0.15,
        help="Fraction of earthquake events for validation (default: 0.15).",
    )
    parser.add_argument(
        "--test",
        type=float,
        default=0.15,
        help="Fraction of earthquake events for testing (default: 0.15).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print("\nEarthquake Guard - Dataset Splitter")
    print(f"  Seed  : {args.seed}")
    print(f"  Train : {args.train:.0%}  |  Val : {args.val:.0%}  |  Test : {args.test:.0%}")

    splitter = InstanceSplitter(
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        random_seed=args.seed,
    )

    print("\nCreating splits (metadata only, no waveforms loaded)...")
    splits = splitter.create_splits()

    print("Saving CSV files...")
    saved = splitter.save_splits(splits)

    splitter.print_report(splits, saved_paths=saved)
    return 0


if __name__ == "__main__":
    sys.exit(main())
