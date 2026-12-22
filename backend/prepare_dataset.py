"""
prepare_dataset.py
==================
Command-line runner to extract machine-learning feature vectors from raw
seismic waveforms and produce the initial dataset:

    backend/data/processed/seismic_features.csv

Usage:
    cd backend
    python prepare_dataset.py

Optional arguments:
    python prepare_dataset.py --window-length 10.0 --freqmin 0.1 --freqmax 5.0
"""

import argparse
import sys
from pathlib import Path

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import pandas as pd
from app.ml.dataset import (
    DEFAULT_OUTPUT_CSV,
    DEFAULT_RAW_DIR,
    create_feature_dataset,
    find_raw_waveform_files,
)


def print_dataset_summary(df: pd.DataFrame, raw_files: list[Path], output_csv: Path) -> None:
    """Print formatted summary of the extracted feature dataset."""
    sep = "=" * 80
    print(f"\n{sep}")
    print("  EARTHQUAKE GUARD - ML DATASET PREPARATION SUMMARY")
    print(sep)
    print(f"  Source Raw Directory   : {DEFAULT_RAW_DIR.resolve()}")
    print(f"  Source Waveform Files  : {len(raw_files)} file(s)")
    for f in raw_files:
        print(f"    - {f.name} ({f.stat().st_size:,} bytes)")
    print(f"  Total Windows Generated: {len(df)}")
    print(f"  Output CSV File        : {output_csv.resolve()} ({output_csv.stat().st_size:,} bytes)")
    print("-" * 80)

    # 1. Feature columns list
    metadata_cols = {
        "source_file", "station_id", "window_id",
        "start_time", "end_time", "start_time_rel_s", "end_time_rel_s", "label"
    }
    feature_cols = [c for c in df.columns if c not in metadata_cols]

    print(f"  Extracted Features ({len(feature_cols)} total):")
    for i, col in enumerate(feature_cols, 1):
        print(f"    {i:2d}. {col}")
    print("-" * 80)

    # 2. First few rows
    print("\n[FIRST 5 ROWS (HEAD)]")
    display_cols = ["window_id", "start_time_rel_s", "rms", "peak_to_peak", "dominant_freq", "spectral_centroid", "crest_factor", "label"]
    available_display = [c for c in display_cols if c in df.columns]
    print(df[available_display].head().to_string(index=False))

    # 3. Basic statistics
    print(f"\n[BASIC FEATURE DESCRIPTIVE STATISTICS]")
    stats_cols = ["rms", "peak_to_peak", "dominant_freq", "spectral_centroid", "total_spectral_power", "zero_crossing_rate", "crest_factor"]
    available_stats = [c for c in stats_cols if c in df.columns]
    print(df[available_stats].describe().to_string())

    # 4. Critical Data Leakage Warning
    print(f"\n{sep}")
    print("  IMPORTANT NOTE ON DATA LEAKAGE PREVENTION")
    print(sep)
    print("  - The dataset assigns label = 'UNKNOWN' to all windows.")
    print("  - Even though this waveform contains the 2019 M7.1 Ridgecrest earthquake,")
    print("    early windows (0-120s) contain pre-event background noise, while later")
    print("    windows contain P-waves, S-waves, and surface waves.")
    print("  - In future ML training, train/validation/test splits MUST be grouped")
    print("    by 'source_file' / earthquake event, NEVER by randomly splitting")
    print("    adjacent windows from the same recording.")
    print(f"{sep}\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare ML feature dataset from raw seismic waveforms."
    )
    parser.add_argument(
        "--raw-dir",
        default=str(DEFAULT_RAW_DIR),
        help=f"Directory containing raw waveform files (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--output-csv",
        default=str(DEFAULT_OUTPUT_CSV),
        help=f"Destination CSV file path (default: {DEFAULT_OUTPUT_CSV})",
    )
    parser.add_argument(
        "--window-length",
        type=float,
        default=10.0,
        help="Window duration in seconds (default: 10.0)",
    )
    parser.add_argument(
        "--freqmin",
        type=float,
        default=0.1,
        help="Bandpass lower cutoff in Hz (default: 0.1)",
    )
    parser.add_argument(
        "--freqmax",
        type=float,
        default=5.0,
        help="Bandpass upper cutoff in Hz (default: 5.0)",
    )

    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    output_csv = Path(args.output_csv)

    raw_files = find_raw_waveform_files(raw_dir)
    if not raw_files:
        print(f"[ERROR] No raw waveform files found in: {raw_dir.resolve()}", file=sys.stderr)
        print("Please run 'python download_sample.py' first.", file=sys.stderr)
        return 1

    print(f"Found {len(raw_files)} waveform file(s) in {raw_dir.resolve()}")
    for f in raw_files:
        print(f"  - {f.name}")

    print(f"\nProcessing waveforms into {args.window_length}s windows and extracting features...")
    df = create_feature_dataset(
        raw_dir=raw_dir,
        output_csv=output_csv,
        window_length_s=args.window_length,
        freqmin=args.freqmin,
        freqmax=args.freqmax,
    )

    if df.empty:
        print("[ERROR] Feature extraction resulted in an empty DataFrame.", file=sys.stderr)
        return 1

    print_dataset_summary(df, raw_files, output_csv)
    print(f"SUCCESS: Feature dataset saved to {output_csv.resolve()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
