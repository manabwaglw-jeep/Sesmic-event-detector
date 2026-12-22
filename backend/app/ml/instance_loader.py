"""
ml/instance_loader.py
=====================
Data loader for the INSTANCE (Italian Seismic Dataset for Machine Learning)
sample dataset.

Dataset Specifications
----------------------
- Sampling rate: 100.0 Hz (sampling interval dt = 0.01 s)
- Waveform duration: 120.0 seconds (12,000 samples per channel)
- Channels: 3-component ground motion [E, N, Z] (East, North, Vertical)
- Shape: (3, 12000)
- Data type: int32 (digital counts)
- Events count: 10,000 waveforms from 300 unique earthquake source_ids
- Noise count: 1,000 waveforms of ambient seismic noise

Architecture Principles
-----------------------
1. Lazy On-Demand Loading:
   Waveforms are accessed individually by `trace_name` directly from HDF5
   datasets without loading all 11,000 waveforms (~1.6 GB) into system RAM.
2. Separation of Concerns:
   Earthquake and noise waveforms reside in separate HDF5 files and are
   managed by distinct loader classes (`InstanceEventsLoader` and `InstanceNoiseLoader`).
3. Safe Resource Management:
   All HDF5 file access supports the Python context-manager protocol (`with`)
   and explicit `.close()` methods to prevent resource leaks.
4. Data Leakage Prevention:
   Metadata includes `source_id` for earthquake events. Any future train/val/test
   splits must group by `source_id` (not random window shuffling) so that
   waveforms from the same physical earthquake do not cross partitions.
5. Strict Labels:
   - Earthquake = 1
   - Noise = 0
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Literal, Optional, Union

import h5py
import numpy as np
import pandas as pd

logger = logging.getLogger("ml.instance_loader")

# ---------------------------------------------------------------------------
# Physical constants & dataset specifications
# ---------------------------------------------------------------------------
SAMPLING_RATE_HZ: float = 100.0
SAMPLING_INTERVAL_S: float = 0.01
WAVEFORM_DURATION_S: float = 120.0
EXPECTED_NUM_SAMPLES: int = 12000
EXPECTED_NUM_CHANNELS: int = 3
EXPECTED_SHAPE: tuple[int, int] = (3, 12000)
COMPONENT_ORDER: tuple[str, str, str] = ("E", "N", "Z")
COMPONENT_INDEX_MAP: dict[str, int] = {"E": 0, "N": 1, "Z": 2}

# Default directory layout: backend/app/ml/instance_loader.py -> backend/
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_INSTANCE_DIR = BACKEND_DIR / "data" / "instance"
DEFAULT_DATA_DIR = DEFAULT_INSTANCE_DIR / "data"
DEFAULT_METADATA_DIR = DEFAULT_INSTANCE_DIR / "metadata"

DEFAULT_EVENTS_METADATA = DEFAULT_METADATA_DIR / "metadata_Instance_events_10k.csv"
DEFAULT_NOISE_METADATA = DEFAULT_METADATA_DIR / "metadata_Instance_noise_1k.csv"
DEFAULT_EVENTS_COUNTS_HDF5 = DEFAULT_DATA_DIR / "Instance_events_counts_10k.hdf5"
DEFAULT_EVENTS_GM_HDF5 = DEFAULT_DATA_DIR / "Instance_events_gm_10k.hdf5"
DEFAULT_NOISE_HDF5 = DEFAULT_DATA_DIR / "Instance_noise_1k.hdf5"


# ---------------------------------------------------------------------------
# Metadata loading functions
# ---------------------------------------------------------------------------

def load_events_metadata(
    metadata_path: Union[str, Path] = DEFAULT_EVENTS_METADATA,
    add_label: bool = True,
) -> pd.DataFrame:
    """
    Load the INSTANCE earthquake events metadata CSV.

    Parameters
    ----------
    metadata_path : str or Path
        Path to metadata_Instance_events_10k.csv.
    add_label : bool
        If True, adds column `label = 1` (integer) designating earthquake.

    Returns
    -------
    pd.DataFrame
        Events metadata with trace_name, source_id, station codes, and label.
    """
    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(f"Events metadata CSV not found at: {path.resolve()}")

    logger.info("Loading events metadata from: %s", path.name)
    df = pd.read_csv(path)

    if add_label:
        df["label"] = 1

    return df


def load_noise_metadata(
    metadata_path: Union[str, Path] = DEFAULT_NOISE_METADATA,
    add_label: bool = True,
) -> pd.DataFrame:
    """
    Load the INSTANCE background noise metadata CSV.

    Parameters
    ----------
    metadata_path : str or Path
        Path to metadata_Instance_noise_1k.csv.
    add_label : bool
        If True, adds column `label = 0` (integer) designating background noise.

    Returns
    -------
    pd.DataFrame
        Noise metadata with trace_name, source_id, station codes, and label.
    """
    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(f"Noise metadata CSV not found at: {path.resolve()}")

    logger.info("Loading noise metadata from: %s", path.name)
    df = pd.read_csv(path)

    if add_label:
        df["label"] = 0

    return df


def load_instance_metadata(
    events_metadata_path: Union[str, Path] = DEFAULT_EVENTS_METADATA,
    noise_metadata_path: Union[str, Path] = DEFAULT_NOISE_METADATA,
    add_label: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience helper to load both earthquake and noise metadata DataFrames.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (events_df, noise_df)
    """
    events_df = load_events_metadata(events_metadata_path, add_label=add_label)
    noise_df = load_noise_metadata(noise_metadata_path, add_label=add_label)
    return events_df, noise_df


# ---------------------------------------------------------------------------
# Base HDF5 Reader
# ---------------------------------------------------------------------------

class InstanceHDF5Reader:
    """
    Low-level reader for an individual INSTANCE HDF5 file.

    Provides on-demand access to single waveform arrays by `trace_name`
    without loading the complete dataset into memory. Supports the
    context manager protocol (`with`) and explicit `.close()`.

    Parameters
    ----------
    hdf5_path : str or Path
        Path to the target HDF5 file.
    """

    def __init__(self, hdf5_path: Union[str, Path]) -> None:
        self.hdf5_path = Path(hdf5_path)
        self._file: Optional[h5py.File] = None
        self._data_group: Optional[h5py.Group] = None

    def open(self) -> "InstanceHDF5Reader":
        """Open the HDF5 file in read-only mode if not already open."""
        if not self.hdf5_path.exists():
            raise FileNotFoundError(f"HDF5 file not found: {self.hdf5_path.resolve()}")

        if self._file is None:
            logger.debug("Opening HDF5 file: %s", self.hdf5_path.name)
            self._file = h5py.File(str(self.hdf5_path), mode="r")
            if "data" not in self._file:
                raise KeyError(
                    f"Invalid INSTANCE HDF5 file format: missing 'data' group in {self.hdf5_path.name}"
                )
            self._data_group = self._file["data"]
        return self

    def close(self) -> None:
        """Safely close the underlying HDF5 file handle."""
        if self._file is not None:
            logger.debug("Closing HDF5 file: %s", self.hdf5_path.name)
            try:
                self._file.close()
            finally:
                self._file = None
                self._data_group = None

    def __enter__(self) -> "InstanceHDF5Reader":
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def is_open(self) -> bool:
        """Return True if the underlying HDF5 file is currently open."""
        return self._file is not None

    def _ensure_open(self) -> h5py.Group:
        """Ensure file is open and return the 'data' group."""
        if self._file is None or self._data_group is None:
            self.open()
        return self._data_group  # type: ignore

    def has_trace(self, trace_name: str) -> bool:
        """
        Check if a given trace_name exists in the HDF5 file without loading data.
        """
        group = self._ensure_open()
        return trace_name in group

    def get_all_trace_names(self) -> set[str]:
        """
        Retrieve all trace names present in the HDF5 file.
        Only reads the key index; does NOT load waveform arrays.
        """
        group = self._ensure_open()
        return set(group.keys())

    def get_waveform(
        self,
        trace_name: str,
        component: Optional[Literal["E", "N", "Z"]] = None,
    ) -> np.ndarray:
        """
        Load a single waveform by its trace_name.

        Parameters
        ----------
        trace_name : str
            Unique trace identifier (e.g. '11030611.IV.OFFI..HH').
        component : {'E', 'N', 'Z'}, optional
            If specified, extracts only the requested channel as a 1D array
            of shape (12000,). If None (default), returns all 3 channels
            with shape (3, 12000).

        Returns
        -------
        np.ndarray
            Waveform array of shape (3, 12000) or (12000,).
        """
        group = self._ensure_open()
        if trace_name not in group:
            raise KeyError(
                f"Trace '{trace_name}' not found in HDF5 file {self.hdf5_path.name}"
            )

        dataset = group[trace_name]

        if component is not None:
            comp_upper = component.upper()
            if comp_upper not in COMPONENT_INDEX_MAP:
                raise ValueError(
                    f"Invalid component '{component}'. Must be one of: {list(COMPONENT_INDEX_MAP.keys())}"
                )
            idx = COMPONENT_INDEX_MAP[comp_upper]
            # Slices only the single channel from disk into RAM
            return dataset[idx, :]

        # Load all 3 channels into a numpy array (copies data from HDF5)
        return dataset[()]

    def validate_keys(self, expected_keys: Iterable[str]) -> bool:
        """
        Verify that every key in expected_keys is present in this HDF5 file.

        Returns
        -------
        bool
            True if all expected keys exist. Raises ValueError otherwise.
        """
        available = self.get_all_trace_names()
        missing = [k for k in expected_keys if k not in available]
        if missing:
            sample_missing = missing[:5]
            raise ValueError(
                f"Validation failed: {len(missing)} trace_name(s) missing in {self.hdf5_path.name}. "
                f"Examples: {sample_missing}"
            )
        return True


# ---------------------------------------------------------------------------
# Dedicated Earthquake Events Loader
# ---------------------------------------------------------------------------

class InstanceEventsLoader:
    """
    Dedicated loader for the INSTANCE earthquake events dataset (10,000 traces).

    Manages:
    - Metadata DataFrame with `label = 1`
    - On-demand HDF5 waveform access (`Instance_events_counts_10k.hdf5`)
    - Key validation against metadata `trace_name`s
    """

    def __init__(
        self,
        metadata_path: Union[str, Path] = DEFAULT_EVENTS_METADATA,
        hdf5_path: Union[str, Path] = DEFAULT_EVENTS_COUNTS_HDF5,
        autoload_metadata: bool = True,
    ) -> None:
        self.metadata_path = Path(metadata_path)
        self.hdf5_path = Path(hdf5_path)
        self.reader = InstanceHDF5Reader(self.hdf5_path)
        self._metadata: Optional[pd.DataFrame] = None

        if autoload_metadata:
            self._load_metadata()

    def _load_metadata(self) -> pd.DataFrame:
        if self._metadata is None:
            self._metadata = load_events_metadata(self.metadata_path, add_label=True)
        return self._metadata

    @property
    def metadata(self) -> pd.DataFrame:
        """Return the earthquake events metadata DataFrame (label = 1)."""
        return self._load_metadata()

    def open(self) -> "InstanceEventsLoader":
        """Open the underlying HDF5 file handle."""
        self.reader.open()
        return self

    def close(self) -> None:
        """Close the underlying HDF5 file handle."""
        self.reader.close()

    def __enter__(self) -> "InstanceEventsLoader":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def validate_keys(self) -> bool:
        """
        Validate that every trace_name in metadata exists in the HDF5 file.
        """
        meta_keys = self.metadata["trace_name"].tolist()
        return self.reader.validate_keys(meta_keys)

    def get_waveform(
        self,
        trace_name: str,
        component: Optional[Literal["E", "N", "Z"]] = None,
    ) -> np.ndarray:
        """
        Load a single earthquake waveform by trace_name.
        Returns array of shape (3, 12000) or (12000,).
        """
        return self.reader.get_waveform(trace_name, component=component)

    def __len__(self) -> int:
        return len(self.metadata)


# ---------------------------------------------------------------------------
# Dedicated Seismic Noise Loader
# ---------------------------------------------------------------------------

class InstanceNoiseLoader:
    """
    Dedicated loader for the INSTANCE seismic noise dataset (1,000 traces).

    Manages:
    - Metadata DataFrame with `label = 0`
    - On-demand HDF5 waveform access (`Instance_noise_1k.hdf5`)
    - Key validation against metadata `trace_name`s
    """

    def __init__(
        self,
        metadata_path: Union[str, Path] = DEFAULT_NOISE_METADATA,
        hdf5_path: Union[str, Path] = DEFAULT_NOISE_HDF5,
        autoload_metadata: bool = True,
    ) -> None:
        self.metadata_path = Path(metadata_path)
        self.hdf5_path = Path(hdf5_path)
        self.reader = InstanceHDF5Reader(self.hdf5_path)
        self._metadata: Optional[pd.DataFrame] = None

        if autoload_metadata:
            self._load_metadata()

    def _load_metadata(self) -> pd.DataFrame:
        if self._metadata is None:
            self._metadata = load_noise_metadata(self.metadata_path, add_label=True)
        return self._metadata

    @property
    def metadata(self) -> pd.DataFrame:
        """Return the background noise metadata DataFrame (label = 0)."""
        return self._load_metadata()

    def open(self) -> "InstanceNoiseLoader":
        """Open the underlying HDF5 file handle."""
        self.reader.open()
        return self

    def close(self) -> None:
        """Close the underlying HDF5 file handle."""
        self.reader.close()

    def __enter__(self) -> "InstanceNoiseLoader":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def validate_keys(self) -> bool:
        """
        Validate that every trace_name in metadata exists in the HDF5 file.
        """
        meta_keys = self.metadata["trace_name"].tolist()
        return self.reader.validate_keys(meta_keys)

    def get_waveform(
        self,
        trace_name: str,
        component: Optional[Literal["E", "N", "Z"]] = None,
    ) -> np.ndarray:
        """
        Load a single noise waveform by trace_name.
        Returns array of shape (3, 12000) or (12000,).
        """
        return self.reader.get_waveform(trace_name, component=component)

    def __len__(self) -> int:
        return len(self.metadata)


# ---------------------------------------------------------------------------
# Unified Coordinator: InstanceDatasetLoader
# ---------------------------------------------------------------------------

class InstanceDatasetLoader:
    """
    Unified manager for the complete INSTANCE dataset (Earthquakes + Noise).

    Keeps the two HDF5 files cleanly separated internally, while providing
    a cohesive interface for:
    - Retrieving waveforms by `trace_name`
    - Returning corresponding labels (1 = Earthquake, 0 = Noise)
    - Full key-validation across both metadata files and HDF5 archives
    - Inspecting metadata with `source_id` preserved for event-level splitting
    """

    def __init__(
        self,
        instance_dir: Optional[Union[str, Path]] = None,
        events_counts_path: Optional[Union[str, Path]] = None,
        noise_path: Optional[Union[str, Path]] = None,
        events_metadata_path: Optional[Union[str, Path]] = None,
        noise_metadata_path: Optional[Union[str, Path]] = None,
        validate_on_init: bool = False,
    ) -> None:
        base_dir = Path(instance_dir) if instance_dir else DEFAULT_INSTANCE_DIR
        data_dir = base_dir / "data"
        meta_dir = base_dir / "metadata"

        ev_meta = Path(events_metadata_path) if events_metadata_path else meta_dir / "metadata_Instance_events_10k.csv"
        no_meta = Path(noise_metadata_path) if noise_metadata_path else meta_dir / "metadata_Instance_noise_1k.csv"
        ev_hdf5 = Path(events_counts_path) if events_counts_path else data_dir / "Instance_events_counts_10k.hdf5"
        no_hdf5 = Path(noise_path) if noise_path else data_dir / "Instance_noise_1k.hdf5"

        self.events_loader = InstanceEventsLoader(metadata_path=ev_meta, hdf5_path=ev_hdf5)
        self.noise_loader = InstanceNoiseLoader(metadata_path=no_meta, hdf5_path=no_hdf5)

        # Pre-index trace_names to their category for fast lookup
        self._event_keys: set[str] = set(self.events_loader.metadata["trace_name"])
        self._noise_keys: set[str] = set(self.noise_loader.metadata["trace_name"])

        if validate_on_init:
            self.validate_dataset()

    @property
    def events_metadata(self) -> pd.DataFrame:
        """Earthquake events metadata (10,000 rows, label = 1)."""
        return self.events_loader.metadata

    @property
    def noise_metadata(self) -> pd.DataFrame:
        """Background noise metadata (1,000 rows, label = 0)."""
        return self.noise_loader.metadata

    @property
    def combined_metadata(self) -> pd.DataFrame:
        """
        Concatenated metadata (11,000 rows) with label column (1 or 0).
        Retains `source_id` for group-based train/test splitting.
        """
        # Find shared columns to produce a clean aligned DataFrame
        shared_cols = [c for c in self.events_metadata.columns if c in self.noise_metadata.columns]
        combined = pd.concat(
            [self.events_metadata[shared_cols], self.noise_metadata[shared_cols]],
            ignore_index=True,
        )
        return combined

    def open(self) -> "InstanceDatasetLoader":
        """Open both earthquake and noise HDF5 files."""
        self.events_loader.open()
        self.noise_loader.open()
        return self

    def close(self) -> None:
        """Safely close both HDF5 file handles."""
        self.events_loader.close()
        self.noise_loader.close()

    def __enter__(self) -> "InstanceDatasetLoader":
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def get_waveform(
        self,
        trace_name: str,
        component: Optional[Literal["E", "N", "Z"]] = None,
    ) -> tuple[np.ndarray, int]:
        """
        Retrieve a waveform array by its trace_name from the appropriate archive.

        Parameters
        ----------
        trace_name : str
            The unique trace identifier.
        component : {'E', 'N', 'Z'}, optional
            If given, extracts only that channel (12000,).
            Otherwise returns all 3 channels (3, 12000).

        Returns
        -------
        tuple[np.ndarray, int]
            (waveform_array, label) where label is 1 (earthquake) or 0 (noise).
        """
        if trace_name in self._event_keys:
            waveform = self.events_loader.get_waveform(trace_name, component=component)
            return waveform, 1
        elif trace_name in self._noise_keys:
            waveform = self.noise_loader.get_waveform(trace_name, component=component)
            return waveform, 0
        else:
            raise KeyError(
                f"Trace '{trace_name}' was not found in either earthquake or noise metadata."
            )

    def validate_dataset(self) -> dict[str, bool]:
        """
        Validate that every metadata row in both events and noise has a
        matching dataset in its corresponding HDF5 archive.

        Returns
        -------
        dict[str, bool]
            {"events_valid": True, "noise_valid": True}
        """
        ev_valid = self.events_loader.validate_keys()
        no_valid = self.noise_loader.validate_keys()
        return {"events_valid": ev_valid, "noise_valid": no_valid}

    def __len__(self) -> int:
        return len(self._event_keys) + len(self._noise_keys)


# ---------------------------------------------------------------------------
# Standalone convenience functions
# ---------------------------------------------------------------------------

def load_earthquake_waveform(
    trace_name: str,
    hdf5_path: Union[str, Path] = DEFAULT_EVENTS_COUNTS_HDF5,
    component: Optional[Literal["E", "N", "Z"]] = None,
) -> np.ndarray:
    """
    Standalone function to load a single earthquake waveform by trace_name.
    Safely opens, loads, and closes the HDF5 file.
    """
    with InstanceHDF5Reader(hdf5_path) as reader:
        return reader.get_waveform(trace_name, component=component)


def load_noise_waveform(
    trace_name: str,
    hdf5_path: Union[str, Path] = DEFAULT_NOISE_HDF5,
    component: Optional[Literal["E", "N", "Z"]] = None,
) -> np.ndarray:
    """
    Standalone function to load a single noise waveform by trace_name.
    Safely opens, loads, and closes the HDF5 file.
    """
    with InstanceHDF5Reader(hdf5_path) as reader:
        return reader.get_waveform(trace_name, component=component)


# ---------------------------------------------------------------------------
# CLI demonstration / self-test
# ---------------------------------------------------------------------------

def main() -> int:
    """Run verification test for the INSTANCE dataset loader."""
    sep = "=" * 80
    print(f"\n{sep}")
    print("  EARTHQUAKE GUARD - INSTANCE DATASET LOADER TEST")
    print(sep)

    print("1. Initializing InstanceDatasetLoader...")
    loader = InstanceDatasetLoader()

    # Verify metadata
    ev_meta = loader.events_metadata
    no_meta = loader.noise_metadata
    print(f"   - Earthquake metadata rows: {len(ev_meta):,} (label = 1)")
    print(f"   - Noise metadata rows     : {len(no_meta):,} (label = 0)")
    print(f"   - Unique earthquake source_ids: {ev_meta['source_id'].nunique()}")

    print("\n2. Validating HDF5 keys against metadata (checking all 11,000 traces)...")
    val_results = loader.validate_dataset()
    print(f"   - Events HDF5 valid: {val_results['events_valid']} (10,000 traces verified)")
    print(f"   - Noise HDF5 valid : {val_results['noise_valid']} (1,000 traces verified)")

    print("\n3. Loading 1 sample earthquake waveform (on-demand via context manager)...")
    sample_ev_trace = ev_meta["trace_name"].iloc[0]
    with loader:
        ev_wf, ev_label = loader.get_waveform(sample_ev_trace)
        print(f"   - Trace Name    : {sample_ev_trace}")
        print(f"   - Assigned Label: {ev_label} (Earthquake)")
        print(f"   - Array Shape   : {ev_wf.shape} (Channels: {COMPONENT_ORDER})")
        print(f"   - Data Type     : {ev_wf.dtype}")
        print(f"   - Sampling Rate : {SAMPLING_RATE_HZ} Hz (dt = {SAMPLING_INTERVAL_S} s)")
        print(f"   - Duration      : {WAVEFORM_DURATION_S} seconds")
        print(f"   - Amplitude Z min/max: {ev_wf[2].min():+d} / {ev_wf[2].max():+d} counts")

    print("\n4. Loading 1 sample noise waveform (on-demand via context manager)...")
    sample_no_trace = no_meta["trace_name"].iloc[0]
    with loader:
        no_wf, no_label = loader.get_waveform(sample_no_trace)
        print(f"   - Trace Name    : {sample_no_trace}")
        print(f"   - Assigned Label: {no_label} (Noise)")
        print(f"   - Array Shape   : {no_wf.shape} (Channels: {COMPONENT_ORDER})")
        print(f"   - Data Type     : {no_wf.dtype}")
        print(f"   - Sampling Rate : {SAMPLING_RATE_HZ} Hz (dt = {SAMPLING_INTERVAL_S} s)")
        print(f"   - Duration      : {WAVEFORM_DURATION_S} seconds")
        print(f"   - Amplitude Z min/max: {no_wf[2].min():+d} / {no_wf[2].max():+d} counts")

    print(f"\n{sep}")
    print("  VERIFICATION SUCCESSFUL: Loader operates lazily without full RAM loading.")
    print(f"{sep}\n")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
