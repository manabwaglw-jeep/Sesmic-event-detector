"""
ml/splitter.py
==============
Event-level train / validation / test split for the INSTANCE dataset.

Design Decisions
----------------
1.  **No data leakage** — earthquake splits are grouped by `source_id`.
    Every trace from the same physical earthquake event lands in exactly ONE
    partition (train, validation, or test). This prevents the model from
    "memorising" an event it saw in training when evaluated on a test trace
    of the same event.

2.  **Noise split is independent** — noise traces carry no earthquake
    source_id so they are split at the trace level directly (random shuffle).

3.  **Lazy / metadata-only** — this module only reads and writes small CSV
    files (trace_name, source_id, label, split). Waveform arrays are NEVER
    loaded here.

4.  **Fixed random seed** — reproducibility is guaranteed by RANDOM_SEED.
    The seed is recorded in the manifest JSON so users know which seed
    produced which split.

5.  **Ratio validation** — ratios must sum to 1.0 (within floating-point
    tolerance) or a ValueError is raised immediately.

Usage (Python API)
------------------
    from app.ml.splitter import InstanceSplitter

    splitter = InstanceSplitter()
    splits = splitter.create_splits()
    splitter.save_splits(splits)
    splitter.print_report(splits)

Usage (CLI)
-----------
    python backend/split_dataset.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from app.ml.instance_loader import (
    load_events_metadata,
    load_noise_metadata,
    DEFAULT_EVENTS_METADATA,
    DEFAULT_NOISE_METADATA,
)

logger = logging.getLogger("ml.splitter")

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

# Reproducibility seed — used for both earthquake-event shuffle and noise shuffle.
RANDOM_SEED: int = 42

# Default split ratios (must sum to 1.0)
DEFAULT_TRAIN_RATIO: float = 0.70
DEFAULT_VAL_RATIO: float = 0.15
DEFAULT_TEST_RATIO: float = 0.15

# Output directory for the split CSVs (relative to the backend/ directory)
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_SPLITS_DIR = BACKEND_DIR / "data" / "processed" / "instance_splits"

# Output file names
SPLITS_FILE_MAP: dict[str, str] = {
    "train": "train.csv",
    "val":   "val.csv",
    "test":  "test.csv",
}
MANIFEST_FILE = "split_manifest.json"


# ---------------------------------------------------------------------------
# Core split logic
# ---------------------------------------------------------------------------

class InstanceSplitter:
    """
    Performs reproducible, leakage-free train/val/test splits on the INSTANCE
    dataset.

    Parameters
    ----------
    events_metadata_path : Path or str, optional
        Path to ``metadata_Instance_events_10k.csv``. Defaults to the standard
        location under ``backend/data/instance/metadata/``.
    noise_metadata_path : Path or str, optional
        Path to ``metadata_Instance_noise_1k.csv``.
    train_ratio : float
        Fraction of earthquake *events* (source_ids) to place in train.
    val_ratio : float
        Fraction of earthquake *events* to place in validation.
    test_ratio : float
        Fraction of earthquake *events* to place in test.
        Must satisfy ``train_ratio + val_ratio + test_ratio == 1.0``.
    random_seed : int
        Seed for NumPy's random number generator. Default is ``RANDOM_SEED``.
    output_dir : Path or str, optional
        Directory where split CSV files will be saved. Defaults to
        ``backend/data/processed/instance_splits/``.
    """

    def __init__(
        self,
        events_metadata_path: Union[str, Path] = DEFAULT_EVENTS_METADATA,
        noise_metadata_path: Union[str, Path] = DEFAULT_NOISE_METADATA,
        train_ratio: float = DEFAULT_TRAIN_RATIO,
        val_ratio: float = DEFAULT_VAL_RATIO,
        test_ratio: float = DEFAULT_TEST_RATIO,
        random_seed: int = RANDOM_SEED,
        output_dir: Union[str, Path] = DEFAULT_SPLITS_DIR,
    ) -> None:
        # Validate that ratios sum to 1.0
        ratio_sum = train_ratio + val_ratio + test_ratio
        if abs(ratio_sum - 1.0) > 1e-9:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must equal 1.0, "
                f"but got {ratio_sum:.10f}"
            )

        self.events_metadata_path = Path(events_metadata_path)
        self.noise_metadata_path = Path(noise_metadata_path)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed
        self.output_dir = Path(output_dir)

        # Internal state (populated by create_splits)
        self._events_df: Optional[pd.DataFrame] = None
        self._noise_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Metadata loading
    # ------------------------------------------------------------------

    def _load_metadata(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load events and noise metadata from CSV files.
        Results are cached; repeated calls return the same DataFrames.
        """
        if self._events_df is None:
            logger.info("Loading earthquake events metadata…")
            self._events_df = load_events_metadata(
                self.events_metadata_path, add_label=True
            )
        if self._noise_df is None:
            logger.info("Loading noise metadata…")
            self._noise_df = load_noise_metadata(
                self.noise_metadata_path, add_label=True
            )
        return self._events_df, self._noise_df

    # ------------------------------------------------------------------
    # Earthquake event-level split
    # ------------------------------------------------------------------

    def _split_earthquake_events(
        self, events_df: pd.DataFrame
    ) -> dict[str, pd.DataFrame]:
        """
        Split earthquake traces by grouping on `source_id`.

        Algorithm
        ---------
        1.  Collect all unique source_id values (300 events).
        2.  Shuffle them with the fixed random seed.
        3.  Slice into train / val / test using the configured ratios.
        4.  Map each trace back to its partition via a join on source_id.

        Returns
        -------
        dict with keys 'train', 'val', 'test', each holding a DataFrame of
        trace metadata with an added 'split' column.
        """
        # Step 1 — unique events
        all_source_ids = events_df["source_id"].unique()
        n_events = len(all_source_ids)

        # Step 2 — deterministic shuffle
        rng = np.random.default_rng(self.random_seed)
        shuffled_ids = all_source_ids.copy()
        rng.shuffle(shuffled_ids)

        # Step 3 — compute cutoff indices
        n_train = int(np.floor(n_events * self.train_ratio))
        n_val   = int(np.floor(n_events * self.val_ratio))
        # test gets whatever remains so totals are exact
        n_test  = n_events - n_train - n_val

        train_ids = set(shuffled_ids[:n_train])
        val_ids   = set(shuffled_ids[n_train : n_train + n_val])
        test_ids  = set(shuffled_ids[n_train + n_val :])

        # Step 4 — annotate every trace with its partition
        def _assign(row_source_id: str) -> str:
            if row_source_id in train_ids:
                return "train"
            if row_source_id in val_ids:
                return "val"
            return "test"

        labeled = events_df.copy()
        labeled["split"] = labeled["source_id"].map(_assign)

        splits: dict[str, pd.DataFrame] = {
            "train": labeled[labeled["split"] == "train"].reset_index(drop=True),
            "val":   labeled[labeled["split"] == "val"].reset_index(drop=True),
            "test":  labeled[labeled["split"] == "test"].reset_index(drop=True),
        }

        logger.info(
            "Earthquake split: %d train events | %d val events | %d test events",
            n_train, n_val, n_test,
        )
        return splits

    # ------------------------------------------------------------------
    # Noise trace-level split
    # ------------------------------------------------------------------

    def _split_noise_traces(
        self, noise_df: pd.DataFrame
    ) -> dict[str, pd.DataFrame]:
        """
        Split noise traces at the trace level (independent random shuffle).

        Noise does not come from identifiable earthquake events, so splitting
        at the trace level is appropriate. The same random seed is used for
        reproducibility, but the sequence is advanced past the earthquake
        shuffle by using a *different* key passed to the seeded generator.

        Returns
        -------
        dict with keys 'train', 'val', 'test'.
        """
        n_noise = len(noise_df)

        # Use seed + 1 so this shuffle is independent of the EQ event shuffle
        rng = np.random.default_rng(self.random_seed + 1)
        indices = np.arange(n_noise)
        rng.shuffle(indices)

        n_train = int(np.floor(n_noise * self.train_ratio))
        n_val   = int(np.floor(n_noise * self.val_ratio))
        n_test  = n_noise - n_train - n_val

        train_idx = indices[:n_train]
        val_idx   = indices[n_train : n_train + n_val]
        test_idx  = indices[n_train + n_val :]

        labeled = noise_df.copy()
        labeled["split"] = ""
        labeled.iloc[train_idx, labeled.columns.get_loc("split")] = "train"
        labeled.iloc[val_idx,   labeled.columns.get_loc("split")] = "val"
        labeled.iloc[test_idx,  labeled.columns.get_loc("split")] = "test"

        splits: dict[str, pd.DataFrame] = {
            "train": labeled[labeled["split"] == "train"].reset_index(drop=True),
            "val":   labeled[labeled["split"] == "val"].reset_index(drop=True),
            "test":  labeled[labeled["split"] == "test"].reset_index(drop=True),
        }

        logger.info(
            "Noise split: %d train | %d val | %d test traces",
            n_train, n_val, n_test,
        )
        return splits

    # ------------------------------------------------------------------
    # Leakage validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_no_leakage(eq_splits: dict[str, pd.DataFrame]) -> None:
        """
        Assert that no source_id appears in more than one earthquake split.

        Raises
        ------
        AssertionError
            If any source_id is shared between train, val, or test partitions.
        """
        train_ids = set(eq_splits["train"]["source_id"])
        val_ids   = set(eq_splits["val"]["source_id"])
        test_ids  = set(eq_splits["test"]["source_id"])

        tv  = train_ids & val_ids
        tt  = train_ids & test_ids
        vt  = val_ids   & test_ids

        overlaps = {
            "train ∩ val":  tv,
            "train ∩ test": tt,
            "val ∩ test":   vt,
        }
        leaks = {k: v for k, v in overlaps.items() if v}
        if leaks:
            detail = "; ".join(f"{k}: {len(v)} ids" for k, v in leaks.items())
            raise AssertionError(
                f"Data leakage detected in earthquake splits! {detail}"
            )

        logger.info("Leakage check PASSED — no source_id shared between any two splits.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def create_splits(self) -> dict[str, dict[str, pd.DataFrame]]:
        """
        Compute and return the train/val/test splits.

        Returns
        -------
        dict with structure::

            {
                "earthquake": {
                    "train": DataFrame,
                    "val":   DataFrame,
                    "test":  DataFrame,
                },
                "noise": {
                    "train": DataFrame,
                    "val":   DataFrame,
                    "test":  DataFrame,
                },
            }

        No CSV files are written. Call ``save_splits()`` to persist them.
        """
        events_df, noise_df = self._load_metadata()

        eq_splits   = self._split_earthquake_events(events_df)
        noise_splits = self._split_noise_traces(noise_df)

        # Validate leakage before returning
        self._validate_no_leakage(eq_splits)

        return {"earthquake": eq_splits, "noise": noise_splits}

    def save_splits(
        self,
        splits: dict[str, dict[str, pd.DataFrame]],
        output_dir: Optional[Union[str, Path]] = None,
    ) -> dict[str, Path]:
        """
        Persist split metadata as CSV files.

        Creates one CSV per partition:
          - ``train.csv``  — earthquake train traces + noise train traces
          - ``val.csv``    — earthquake val traces   + noise val traces
          - ``test.csv``   — earthquake test traces  + noise test traces

        Each CSV contains a `split` column and preserves the original
        metadata columns (including ``trace_name``, ``source_id``, ``label``).

        A ``split_manifest.json`` is also written, documenting all parameters
        used to generate this split (seed, ratios, counts).

        Parameters
        ----------
        splits : dict
            Output of ``create_splits()``.
        output_dir : Path or str, optional
            Override the instance-level output directory.

        Returns
        -------
        dict[str, Path]
            Mapping of partition name → absolute path of saved CSV.
        """
        out_dir = Path(output_dir) if output_dir else self.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        eq_splits    = splits["earthquake"]
        noise_splits = splits["noise"]

        # Find columns shared between eq and noise (metadata schemas differ)
        eq_sample    = eq_splits["train"]
        noise_sample = noise_splits["train"]
        shared_cols  = [c for c in eq_sample.columns if c in noise_sample.columns]

        # Columns to include in output CSVs
        # Always keep at minimum: trace_name, source_id, label, split
        core_cols = ["trace_name", "source_id", "label", "split"]
        # Verify they exist in shared columns (they always should)
        missing_core = [c for c in core_cols if c not in shared_cols]
        if missing_core:
            raise RuntimeError(
                f"Core columns missing from shared metadata: {missing_core}"
            )

        saved_paths: dict[str, Path] = {}
        counts: dict[str, dict] = {}

        for partition in ("train", "val", "test"):
            eq_part    = eq_splits[partition][shared_cols]
            noise_part = noise_splits[partition][shared_cols]

            combined = pd.concat(
                [eq_part, noise_part], ignore_index=True
            )

            file_path = out_dir / SPLITS_FILE_MAP[partition]
            combined.to_csv(file_path, index=False)
            saved_paths[partition] = file_path

            counts[partition] = {
                "eq_events":  eq_splits[partition]["source_id"].nunique(),
                "eq_traces":  len(eq_splits[partition]),
                "noise_traces": len(noise_splits[partition]),
                "total_traces": len(combined),
            }

            logger.info(
                "Saved %s.csv: %d eq traces + %d noise traces = %d total",
                partition, len(eq_part), len(noise_part), len(combined),
            )

        # Write split manifest
        manifest = {
            "random_seed": self.random_seed,
            "train_ratio": self.train_ratio,
            "val_ratio":   self.val_ratio,
            "test_ratio":  self.test_ratio,
            "counts": counts,
            "files": {k: str(v) for k, v in saved_paths.items()},
            "leakage_verified": True,
        }
        manifest_path = out_dir / MANIFEST_FILE
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        logger.info("Manifest saved: %s", manifest_path)
        return saved_paths

    def print_report(
        self,
        splits: dict[str, dict[str, pd.DataFrame]],
        saved_paths: Optional[dict[str, Path]] = None,
    ) -> None:
        """
        Print a human-readable validation report to stdout.

        Parameters
        ----------
        splits : dict
            Output of ``create_splits()``.
        saved_paths : dict, optional
            Mapping returned by ``save_splits()``. If provided, file paths
            are included in the report.
        """
        eq = splits["earthquake"]
        no = splits["noise"]

        sep = "=" * 70
        print(f"\n{sep}")
        print("  EARTHQUAKE GUARD - INSTANCE DATASET SPLIT REPORT")
        print(sep)

        print(f"\n  Random seed used : {self.random_seed}")
        print(f"  Train ratio      : {self.train_ratio:.0%}")
        print(f"  Val ratio        : {self.val_ratio:.0%}")
        print(f"  Test ratio       : {self.test_ratio:.0%}")

        # ---- Earthquake events ----
        print(f"\n  {'Partition':<10} {'EQ Events':>10} {'EQ Traces':>10}")
        print(f"  {'-'*34}")
        total_eq_events = 0
        total_eq_traces = 0
        for part in ("train", "val", "test"):
            n_ev = eq[part]["source_id"].nunique()
            n_tr = len(eq[part])
            total_eq_events += n_ev
            total_eq_traces += n_tr
            print(f"  {part:<10} {n_ev:>10,} {n_tr:>10,}")
        print(f"  {'TOTAL':<10} {total_eq_events:>10,} {total_eq_traces:>10,}")

        # ---- Noise traces ----
        print(f"\n  {'Partition':<10} {'Noise Traces':>12}")
        print(f"  {'-'*24}")
        total_noise = 0
        for part in ("train", "val", "test"):
            n_no = len(no[part])
            total_noise += n_no
            print(f"  {part:<10} {n_no:>12,}")
        print(f"  {'TOTAL':<10} {total_noise:>12,}")

        # ---- Leakage check ----
        train_ids = set(eq["train"]["source_id"])
        val_ids   = set(eq["val"]["source_id"])
        test_ids  = set(eq["test"]["source_id"])

        tv = train_ids & val_ids
        tt = train_ids & test_ids
        vt = val_ids   & test_ids

        print("\n  Leakage Check (source_id overlaps between earthquake splits):")
        print(f"    train & val  : {len(tv)} shared source_ids", end="")
        print(" [PASS]" if not tv else " [FAIL]")
        print(f"    train & test : {len(tt)} shared source_ids", end="")
        print(" [PASS]" if not tt else " [FAIL]")
        print(f"    val & test   : {len(vt)} shared source_ids", end="")
        print(" [PASS]" if not vt else " [FAIL]")

        # ---- Saved files ----
        if saved_paths:
            print("\n  Saved CSV files:")
            for part, path in saved_paths.items():
                print(f"    [{part}] {path}")
            manifest = saved_paths.get("train", self.output_dir).parent / MANIFEST_FILE
            print(f"    [manifest] {manifest}")

        print(f"\n{sep}\n")
