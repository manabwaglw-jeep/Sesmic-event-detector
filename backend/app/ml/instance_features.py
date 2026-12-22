"""
ml/instance_features.py
========================
Feature extraction pipeline for the INSTANCE seismic dataset.

Research Question
-----------------
"Can waveform-derived statistical and spectral features distinguish earthquake
signals from background seismic noise?"

Design Principles
-----------------
1.  **Metadata-only input** — reads the pre-existing split CSVs produced by
    ``splitter.py``; does NOT re-split the data.
2.  **Lazy, one-trace-at-a-time loading** — the three HDF5 archives (~few GB)
    are kept open as file handles; waveform arrays are loaded one at a time,
    feature vectors computed, and the array discarded immediately.
3.  **Leakage prevention** — no information from val or test splits is used
    when deciding preprocessing parameters; filter settings are fixed global
    constants documented below.
4.  **No NaN/Inf in output** — every feature slot is checked; any degenerate
    result (all-zero channel, filter instability) falls back to a safe NaN and
    is flagged in the report.
5.  **Reproducible** — filter coefficients are computed deterministically
    from the constants below; no random operations are performed.

Preprocessing Pipeline (applied per component before feature extraction)
-------------------------------------------------------------------------
Step 1 — Convert int32 digital counts to float64.
Step 2 — Remove mean (demean).
Step 3 — Apply a 5 % cosine taper to both ends.
Step 4 — Bandpass filter: 1.0 – 20.0 Hz, 4th-order Butterworth, zero-phase
         (scipy.signal.sosfiltfilt, which is equivalent to ObsPy zerophase=True).

Why 1.0 – 20.0 Hz?
    • The INSTANCE dataset contains Italian local / regional earthquakes
      recorded at 100 Hz.
    • Below 1 Hz:  long-period tilt, ocean microseism (0.05 – 0.15 Hz double-
      frequency), and low-frequency instrument self-noise dominate.
    • 1 – 20 Hz:   contains the primary P and S body-wave arrivals for local
      Italian events (typical source duration 0.01 – 5 s, attenuation
      removes energy above ~25 Hz for paths > 20 km).
    • Above 20 Hz: quantisation noise and high-frequency site amplification
      artefacts become dominant.
    • Nyquist at 100 Hz = 50 Hz → 20 Hz is well within the valid band.
    • All band-energy features are computed ONLY within [1, 20] Hz.

Frequency sub-bands (within the filter passband)
-------------------------------------------------
    • 1 –  5 Hz:  dominant P/S energy for most local events
    • 5 – 10 Hz:  secondary/higher-mode seismic energy
    • 10 – 20 Hz: high-frequency seismic coda / site effects

Feature Inventory (per 3-component waveform → 44 features total)
-----------------------------------------------------------------
Per component (E, N, Z) — 14 features × 3 = 42:
    TIME DOMAIN (8):
        mean, std, rms, min, max, peak_to_peak, crest_factor,
        zero_crossing_rate
    FREQUENCY DOMAIN (6):
        dominant_freq, spectral_centroid, total_spectral_power,
        band_energy_1_5Hz, band_energy_5_10Hz, band_energy_10_20Hz

COMBINED 3-component (2):
    vm_rms          — RMS of the instantaneous vector magnitude sqrt(E²+N²+Z²)
    vm_peak_to_peak — peak-to-peak of the vector magnitude

Metadata columns preserved in output CSV
-----------------------------------------
    trace_name, source_id, station_network_code, station_code,
    station_location_code, station_channels,
    station_latitude_deg, station_longitude_deg, station_elevation_m,
    trace_start_time, label, split

Usage
-----
    from app.ml.instance_features import InstanceFeatureExtractor

    extractor = InstanceFeatureExtractor()

    # Smoke test on 1 EQ + 1 noise trace before full run
    extractor.smoke_test()

    # Full extraction
    extractor.extract_all(verbose=True)
"""

from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from app.ml.instance_loader import (
    DEFAULT_EVENTS_COUNTS_HDF5,
    DEFAULT_NOISE_HDF5,
    InstanceHDF5Reader,
    SAMPLING_RATE_HZ,
)

logger = logging.getLogger("ml.instance_features")

# ---------------------------------------------------------------------------
# Global pipeline constants — documented explicitly
# ---------------------------------------------------------------------------

FS: float = SAMPLING_RATE_HZ          # 100.0 Hz
FILTER_LOW_HZ:  float = 1.0           # bandpass low-cut
FILTER_HIGH_HZ: float = 20.0          # bandpass high-cut
FILTER_ORDER:   int   = 4             # Butterworth filter order
TAPER_FRACTION: float = 0.05          # 5 % cosine taper on each end

# Frequency sub-bands for band-energy features.
# ALL bands lie strictly within [FILTER_LOW_HZ, FILTER_HIGH_HZ]
# so the features are physically meaningful.
FREQ_BANDS: list[tuple[float, float]] = [
    (1.0,  5.0),
    (5.0,  10.0),
    (10.0, 20.0),
]

# Column names in the split CSVs that we want to carry forward to the
# feature CSV as metadata.
METADATA_COLS: list[str] = [
    "trace_name",
    "source_id",
    "station_network_code",
    "station_code",
    "station_location_code",
    "station_channels",
    "station_latitude_deg",
    "station_longitude_deg",
    "station_elevation_m",
    "trace_start_time",
    "label",
    "split",
]

COMPONENT_NAMES: tuple[str, str, str] = ("E", "N", "Z")
COMPONENT_INDICES: dict[str, int] = {"E": 0, "N": 1, "Z": 2}

# Default I/O paths
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_SPLITS_DIR  = BACKEND_DIR / "data" / "processed" / "instance_splits"
DEFAULT_FEATURES_DIR = BACKEND_DIR / "data" / "processed" / "instance_features"


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def _build_sos_filter(
    low: float = FILTER_LOW_HZ,
    high: float = FILTER_HIGH_HZ,
    order: int = FILTER_ORDER,
    fs: float = FS,
) -> np.ndarray:
    """
    Build and return a Butterworth bandpass SOS (second-order-sections) filter.

    SOS format is numerically more stable than the direct (ba) representation,
    especially for higher-order filters.  ``sosfiltfilt`` applies the filter
    twice (forward + backward) for zero-phase output, equivalent to ObsPy's
    ``zerophase=True``.

    Parameters
    ----------
    low, high : float
        Low-cut and high-cut frequencies in Hz.
    order : int
        Butterworth filter order (single-pass; effective order after
        sosfiltfilt is ``2 × order``).
    fs : float
        Sampling rate in Hz.

    Returns
    -------
    np.ndarray
        SOS filter coefficient array, shape (n_sections, 6).
    """
    nyq = fs / 2.0
    low_norm  = low  / nyq
    high_norm = high / nyq
    sos = butter(order, [low_norm, high_norm], btype="bandpass", output="sos")
    return sos


# Pre-build the filter once at module import — no repeated construction overhead
_SOS: np.ndarray = _build_sos_filter()


def preprocess_component(
    data: np.ndarray,
    sos: Optional[np.ndarray] = None,
    taper_fraction: float = TAPER_FRACTION,
) -> np.ndarray:
    """
    Apply the standard preprocessing pipeline to a single-component signal.

    Steps
    -----
    1.  Convert to float64.
    2.  Remove mean.
    3.  Apply a cosine (Tukey-like) taper to ``taper_fraction`` of each end.
    4.  Apply zero-phase bandpass filter (sosfiltfilt).

    Parameters
    ----------
    data : np.ndarray, shape (N,)
        Raw digital-count samples (int32 or float).
    sos : np.ndarray, optional
        Pre-built SOS filter. Uses the module-level ``_SOS`` if None.
    taper_fraction : float
        Fraction of the signal length to taper on each side.

    Returns
    -------
    np.ndarray, shape (N,), dtype float64
    """
    x = data.astype(np.float64)

    # Step 2 — demean
    x -= x.mean()

    # Step 3 — cosine taper
    n = len(x)
    n_taper = int(np.ceil(n * taper_fraction))
    if n_taper > 0 and 2 * n_taper <= n:
        # Construct a half-cosine window for the ramp
        taper_window = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_taper) / n_taper))
        x[:n_taper]  *= taper_window
        x[-n_taper:] *= taper_window[::-1]

    # Step 4 — zero-phase bandpass
    _sos = sos if sos is not None else _SOS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # suppress sosfiltfilt edge artefact warnings
        x = sosfiltfilt(_sos, x)

    return x


# ---------------------------------------------------------------------------
# Feature extraction — time domain
# ---------------------------------------------------------------------------

def _time_features(data: np.ndarray) -> dict[str, float]:
    """
    Compute 8 time-domain features from a preprocessed single-component signal.

    All features are derived from the amplitude values of the filtered signal.

    Features
    --------
    mean              — arithmetic mean of the signal
    std               — standard deviation
    rms               — root-mean-square amplitude
    min               — minimum sample value
    max               — maximum sample value
    peak_to_peak      — max − min (full amplitude range)
    crest_factor      — |max_abs| / rms  (ratio of peak to RMS; >1 always)
    zero_crossing_rate — fraction of adjacent-sample sign changes per sample
    """
    n = len(data)

    mean_val  = float(np.mean(data))
    std_val   = float(np.std(data, ddof=0))
    rms_val   = float(np.sqrt(np.mean(data ** 2)))
    min_val   = float(np.min(data))
    max_val   = float(np.max(data))
    p2p_val   = max_val - min_val
    peak_abs  = max(abs(min_val), abs(max_val))
    crest     = peak_abs / rms_val if rms_val > 0.0 else 0.0

    # Zero-crossing rate: count sign changes, normalise by (N-1)
    signs = np.sign(data)
    # Replace zeros with the previous non-zero sign to avoid spurious crossings
    # at exactly-zero samples
    for i in range(1, len(signs)):
        if signs[i] == 0:
            signs[i] = signs[i - 1]
    crossings = np.sum(signs[:-1] != signs[1:])
    zcr = float(crossings) / max(n - 1, 1)

    return {
        "mean":               mean_val,
        "std":                std_val,
        "rms":                rms_val,
        "min":                min_val,
        "max":                max_val,
        "peak_to_peak":       p2p_val,
        "crest_factor":       crest,
        "zero_crossing_rate": zcr,
    }


# ---------------------------------------------------------------------------
# Feature extraction — frequency domain
# ---------------------------------------------------------------------------

def _freq_features(
    data: np.ndarray,
    fs: float = FS,
    freq_low: float = FILTER_LOW_HZ,
    freq_high: float = FILTER_HIGH_HZ,
    bands: Optional[list[tuple[float, float]]] = None,
) -> dict[str, float]:
    """
    Compute 6 frequency-domain features from a preprocessed signal.

    All spectral computations use a real-valued FFT (rfft), which is
    numerically equivalent to the full FFT for real-valued signals.
    All features are computed only within the filter passband
    [freq_low, freq_high] to avoid reporting energy in the filter stop-band.

    Features
    --------
    dominant_freq     — frequency bin with highest power spectral density
                        (within the passband)
    spectral_centroid — power-weighted mean frequency (within passband)
    total_spectral_power — sum of all PSD values within the passband
                           (proportional to variance of the filtered signal
                           via Parseval's theorem)
    band_energy_<lo>_<hi>Hz — fraction of total passband power in each sub-band

    Parameters
    ----------
    data      : preprocessed signal, shape (N,)
    fs        : sampling rate [Hz]
    freq_low  : lower edge of passband [Hz] (same as filter low-cut)
    freq_high : upper edge of passband [Hz] (same as filter high-cut)
    bands     : list of (low, high) frequency tuples for band-energy features;
                every band must lie within [freq_low, freq_high]
    """
    _bands = bands if bands is not None else FREQ_BANDS
    n = len(data)

    # Compute one-sided PSD via rfft
    fft_vals = np.fft.rfft(data, n=n)
    freqs    = np.fft.rfftfreq(n, d=1.0 / fs)   # frequency axis [Hz]
    psd      = (np.abs(fft_vals) ** 2) / n       # amplitude² / n

    # Restrict all subsequent computations to the passband
    pb_mask = (freqs >= freq_low) & (freqs <= freq_high)
    pb_freqs = freqs[pb_mask]
    pb_psd   = psd[pb_mask]

    total_power = float(np.sum(pb_psd))

    if total_power == 0.0 or len(pb_freqs) == 0:
        # Degenerate case (e.g. all-zero channel)
        dominant_freq     = 0.0
        spectral_centroid = 0.0
        band_energies     = {f"band_energy_{lo:.0f}_{hi:.0f}Hz": 0.0 for lo, hi in _bands}
    else:
        # Dominant frequency
        dom_idx       = int(np.argmax(pb_psd))
        dominant_freq = float(pb_freqs[dom_idx])

        # Spectral centroid (power-weighted mean frequency)
        spectral_centroid = float(np.sum(pb_freqs * pb_psd) / total_power)

        # Band energies — absolute (not fraction) to preserve scale information
        # across different feature importance analyses
        band_energies = {}
        for lo, hi in _bands:
            band_mask = (pb_freqs >= lo) & (pb_freqs <= hi)
            band_energy = float(np.sum(pb_psd[band_mask]))
            key = f"band_energy_{lo:.0f}_{hi:.0f}Hz"
            band_energies[key] = band_energy

    result = {
        "dominant_freq":        dominant_freq,
        "spectral_centroid":    spectral_centroid,
        "total_spectral_power": total_power,
    }
    result.update(band_energies)
    return result


# ---------------------------------------------------------------------------
# Combined 3-component features
# ---------------------------------------------------------------------------

def _vector_magnitude_features(
    e: np.ndarray,
    n_comp: np.ndarray,
    z: np.ndarray,
) -> dict[str, float]:
    """
    Compute 2 features from the instantaneous 3-component vector magnitude.

    Vector magnitude at sample i: VM[i] = sqrt(E[i]² + N[i]² + Z[i]²)

    This captures the total ground-motion energy across all three components
    simultaneously, which is physically more meaningful than per-component
    amplitude for 3-component seismometers.

    Features
    --------
    vm_rms          — RMS of the vector magnitude time series
    vm_peak_to_peak — peak-to-peak of the vector magnitude time series
    """
    vm = np.sqrt(e ** 2 + n_comp ** 2 + z ** 2)
    vm_rms = float(np.sqrt(np.mean(vm ** 2)))
    vm_p2p = float(np.max(vm) - np.min(vm))
    return {
        "vm_rms":          vm_rms,
        "vm_peak_to_peak": vm_p2p,
    }


# ---------------------------------------------------------------------------
# Full waveform → feature dict
# ---------------------------------------------------------------------------

def extract_features_from_waveform(
    waveform: np.ndarray,
    sos: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """
    Apply the full preprocessing + feature extraction pipeline to one
    3-component INSTANCE waveform.

    Parameters
    ----------
    waveform : np.ndarray, shape (3, 12000)
        Raw 3-channel waveform loaded from HDF5 (int32 counts).
        Channel order: [E=0, N=1, Z=2].
    sos : np.ndarray, optional
        Pre-built SOS filter. Uses module-level ``_SOS`` if None.

    Returns
    -------
    dict[str, float]
        Flat dictionary of all features (44 keys).
        Key convention: ``{component}_{feature_name}``
        Combined keys: ``vm_rms``, ``vm_peak_to_peak``.
    """
    _sos = sos if sos is not None else _SOS
    features: dict[str, float] = {}

    processed: dict[str, np.ndarray] = {}

    for comp_name, comp_idx in COMPONENT_INDICES.items():
        raw = waveform[comp_idx, :]
        filtered = preprocess_component(raw, sos=_sos)
        processed[comp_name] = filtered

        # Time-domain features
        t_feats = _time_features(filtered)
        for fname, fval in t_feats.items():
            features[f"{comp_name}_{fname}"] = fval

        # Frequency-domain features
        f_feats = _freq_features(filtered)
        for fname, fval in f_feats.items():
            features[f"{comp_name}_{fname}"] = fval

    # Combined 3-component features
    vm_feats = _vector_magnitude_features(
        processed["E"], processed["N"], processed["Z"]
    )
    features.update(vm_feats)

    return features


# ---------------------------------------------------------------------------
# Sanity checker
# ---------------------------------------------------------------------------

def _check_features(features: dict[str, float], trace_name: str) -> list[str]:
    """
    Return a list of feature names that contain NaN or Inf.
    Logs a warning for each bad feature.
    """
    bad: list[str] = []
    for k, v in features.items():
        if not np.isfinite(v):
            bad.append(k)
            logger.warning("Non-finite value in trace %s, feature %s = %s", trace_name, k, v)
    return bad


# ---------------------------------------------------------------------------
# Main extractor class
# ---------------------------------------------------------------------------

class InstanceFeatureExtractor:
    """
    Orchestrates feature extraction over the full INSTANCE dataset.

    Reads the pre-existing split CSVs (from ``splitter.py``), opens the
    HDF5 files, processes traces one at a time, and writes feature CSVs.

    Parameters
    ----------
    splits_dir : Path or str
        Directory containing ``train.csv``, ``val.csv``, ``test.csv``.
    features_dir : Path or str
        Output directory for feature CSVs.
    events_hdf5 : Path or str
        Path to ``Instance_events_counts_10k.hdf5``.
    noise_hdf5 : Path or str
        Path to ``Instance_noise_1k.hdf5``.
    """

    def __init__(
        self,
        splits_dir: Union[str, Path] = DEFAULT_SPLITS_DIR,
        features_dir: Union[str, Path] = DEFAULT_FEATURES_DIR,
        events_hdf5: Union[str, Path] = DEFAULT_EVENTS_COUNTS_HDF5,
        noise_hdf5: Union[str, Path] = DEFAULT_NOISE_HDF5,
    ) -> None:
        self.splits_dir   = Path(splits_dir)
        self.features_dir = Path(features_dir)
        self.events_hdf5  = Path(events_hdf5)
        self.noise_hdf5   = Path(noise_hdf5)

        # Build the SOS filter once (shared across all traces)
        self._sos = _build_sos_filter()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_split_csv(self, partition: str) -> pd.DataFrame:
        """Load and return the split metadata CSV for the given partition."""
        path = self.splits_dir / f"{partition}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Split CSV not found: {path}")
        df = pd.read_csv(path)
        # Keep only columns that actually exist (guard against schema changes)
        avail_meta = [c for c in METADATA_COLS if c in df.columns]
        return df[avail_meta + [c for c in df.columns if c not in avail_meta]]

    def _process_partition(
        self,
        partition: str,
        verbose: bool = True,
    ) -> tuple[pd.DataFrame, dict]:
        """
        Extract features from every trace in a single partition (train/val/test).

        Returns
        -------
        pd.DataFrame
            One row per trace: metadata columns + 44 feature columns.
        dict
            Diagnostic report: counts, bad-feature info, timing.
        """
        df_meta = self._load_split_csv(partition)
        n_traces   = len(df_meta)
        n_eq    = int((df_meta["label"] == 1).sum())
        n_noise = int((df_meta["label"] == 0).sum())

        if verbose:
            print(f"\n  [{partition.upper()}] Processing {n_traces:,} traces "
                  f"({n_eq:,} EQ + {n_noise:,} noise)...")

        rows: list[dict] = []
        n_bad_features = 0
        bad_traces: list[str] = []

        t_start = time.perf_counter()

        # Open both HDF5 files; each will serve the appropriate label
        with (
            InstanceHDF5Reader(self.events_hdf5) as eq_reader,
            InstanceHDF5Reader(self.noise_hdf5)  as noise_reader,
        ):
            for i, row in enumerate(df_meta.itertuples(index=False), start=1):
                trace_name = row.trace_name
                label      = row.label

                # Progress indicator
                if verbose and (i % 500 == 0 or i == n_traces):
                    elapsed = time.perf_counter() - t_start
                    pct = 100.0 * i / n_traces
                    rate = i / elapsed
                    remaining = (n_traces - i) / rate if rate > 0 else 0
                    print(f"    {i:>5}/{n_traces}  ({pct:5.1f}%)  "
                          f"[{elapsed:6.1f}s elapsed, ~{remaining:.0f}s remaining]")

                # Load waveform from the correct HDF5 file
                try:
                    if label == 1:
                        waveform = eq_reader.get_waveform(trace_name)
                    else:
                        waveform = noise_reader.get_waveform(trace_name)
                except KeyError as exc:
                    logger.error("Trace not found, skipping: %s — %s", trace_name, exc)
                    continue

                # Extract features
                try:
                    feats = extract_features_from_waveform(waveform, sos=self._sos)
                except Exception as exc:
                    logger.error("Feature extraction failed for %s: %s", trace_name, exc)
                    continue

                # Sanity-check for non-finite values
                bad = _check_features(feats, trace_name)
                if bad:
                    n_bad_features += len(bad)
                    bad_traces.append(trace_name)

                # Build output row: metadata first, then features
                out_row = {
                    col: getattr(row, col)
                    for col in METADATA_COLS
                    if col in df_meta.columns
                }
                out_row.update(feats)
                rows.append(out_row)

        elapsed_total = time.perf_counter() - t_start
        result_df = pd.DataFrame(rows)

        report = {
            "partition":       partition,
            "n_traces":        len(result_df),
            "n_eq":            int((result_df["label"] == 1).sum()),
            "n_noise":         int((result_df["label"] == 0).sum()),
            "n_bad_features":  n_bad_features,
            "n_bad_traces":    len(bad_traces),
            "elapsed_s":       round(elapsed_total, 2),
        }

        return result_df, report

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def smoke_test(self) -> None:
        """
        Run the pipeline on exactly 1 earthquake trace and 1 noise trace.

        Verifies:
        - Preprocessing runs without exceptions.
        - All 44 feature values are finite (no NaN or Inf).
        - Feature names are correct and count is 44.

        Raises an AssertionError if any check fails.
        """
        sep = "-" * 60
        print(f"\n{sep}")
        print("  SMOKE TEST: 1 EQ trace + 1 Noise trace")
        print(sep)

        train_df = self._load_split_csv("train")
        eq_row    = train_df[train_df["label"] == 1].iloc[0]
        noise_row = train_df[train_df["label"] == 0].iloc[0]

        with (
            InstanceHDF5Reader(self.events_hdf5) as eq_reader,
            InstanceHDF5Reader(self.noise_hdf5)  as noise_reader,
        ):
            eq_wf    = eq_reader.get_waveform(eq_row["trace_name"])
            noise_wf = noise_reader.get_waveform(noise_row["trace_name"])

        print(f"\n  EQ trace   : {eq_row['trace_name']}")
        print(f"  Noise trace: {noise_row['trace_name']}")

        for label, wf, name in [
            (1, eq_wf,    "EARTHQUAKE"),
            (0, noise_wf, "NOISE"),
        ]:
            feats = extract_features_from_waveform(wf, sos=self._sos)
            bad   = [k for k, v in feats.items() if not np.isfinite(v)]

            print(f"\n  [{name}]")
            print(f"    Number of features : {len(feats)}")
            print(f"    Feature names      : {list(feats.keys())}")
            print(f"    Non-finite values  : {len(bad)}")
            if bad:
                print(f"    BAD features       : {bad}")

            assert len(feats) == 44, (
                f"Expected 44 features, got {len(feats)}: {list(feats.keys())}"
            )
            assert not bad, (
                f"Non-finite values in features: {bad}"
            )
            print(f"    [PASS] All {len(feats)} features are finite.")

        print(f"\n{sep}")
        print("  SMOKE TEST PASSED")
        print(f"{sep}\n")

    def extract_partition(
        self,
        partition: str,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Extract features for a single partition and save to CSV.

        Parameters
        ----------
        partition : {'train', 'val', 'test'}
        verbose   : bool — print progress updates

        Returns
        -------
        pd.DataFrame
            The feature DataFrame that was saved.
        """
        self.features_dir.mkdir(parents=True, exist_ok=True)
        df, report = self._process_partition(partition, verbose=verbose)

        out_path = self.features_dir / f"{partition}_features.csv"
        df.to_csv(out_path, index=False)

        if verbose:
            n_feat = len(df.columns) - len([c for c in METADATA_COLS if c in df.columns])
            print(f"\n  Saved: {out_path}")
            print(f"  Rows: {report['n_traces']:,}  |  "
                  f"EQ: {report['n_eq']:,}  |  Noise: {report['n_noise']:,}")
            print(f"  Feature columns: {n_feat}  |  "
                  f"Bad-feature slots: {report['n_bad_features']}  |  "
                  f"Elapsed: {report['elapsed_s']:.1f}s")

        return df

    def extract_all(self, verbose: bool = True) -> dict[str, dict]:
        """
        Extract features for all three partitions (train, val, test).

        Runs smoke test first. Then processes each partition and saves to CSV.

        Returns
        -------
        dict
            {partition: report_dict} for all three partitions.
        """
        self.smoke_test()

        all_reports: dict[str, dict] = {}
        total_t0 = time.perf_counter()

        for partition in ("train", "val", "test"):
            df, report = self._process_partition(partition, verbose=verbose)

            out_path = self.features_dir / f"{partition}_features.csv"
            self.features_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_path, index=False)
            report["output_path"] = str(out_path)
            all_reports[partition] = report

            if verbose:
                n_feat = len(df.columns) - len(
                    [c for c in METADATA_COLS if c in df.columns]
                )
                print(f"  Saved: {out_path.name}  "
                      f"({report['n_traces']:,} rows, {n_feat} feature cols, "
                      f"{report['elapsed_s']:.1f}s)")

        total_elapsed = time.perf_counter() - total_t0
        all_reports["_total_elapsed_s"] = round(total_elapsed, 2)
        return all_reports

    def print_final_report(self, reports: dict[str, dict]) -> None:
        """
        Print a human-readable summary of the completed extraction run.
        """
        sep = "=" * 70
        print(f"\n{sep}")
        print("  EARTHQUAKE GUARD - FEATURE EXTRACTION REPORT")
        print(sep)

        # Pipeline settings
        print("\n  Preprocessing Pipeline:")
        print(f"    Sampling rate    : {FS:.1f} Hz")
        print(f"    Taper            : {TAPER_FRACTION*100:.0f}% cosine")
        print(f"    Bandpass filter  : {FILTER_LOW_HZ:.1f} – {FILTER_HIGH_HZ:.1f} Hz  "
              f"(Butterworth order {FILTER_ORDER}, zero-phase)")
        print(f"    Frequency bands  : {FREQ_BANDS}")

        # Per-partition summary
        print(f"\n  {'Partition':<8}  {'Rows':>6}  {'EQ':>6}  {'Noise':>6}  "
              f"{'Bad feats':>10}  {'Time':>8}")
        print(f"  {'-'*52}")
        total_rows = 0
        for part in ("train", "val", "test"):
            r = reports.get(part, {})
            rows  = r.get("n_traces", 0)
            eq    = r.get("n_eq", 0)
            noise = r.get("n_noise", 0)
            bad   = r.get("n_bad_features", 0)
            secs  = r.get("elapsed_s", 0)
            total_rows += rows
            print(f"  {part:<8}  {rows:>6,}  {eq:>6,}  {noise:>6,}  "
                  f"{'NONE' if bad == 0 else str(bad):>10}  {secs:>7.1f}s")

        print(f"  {'TOTAL':<8}  {total_rows:>6,}")
        total_t = reports.get("_total_elapsed_s", 0)
        print(f"\n  Total elapsed time : {total_t:.1f}s")

        # Feature inventory
        # Build feature list from the first report file
        try:
            first_part = next(
                p for p in ("train", "val", "test") if p in reports and "output_path" in reports[p]
            )
            sample_df = pd.read_csv(reports[first_part]["output_path"], nrows=1)
            meta_cols_in_csv = [c for c in METADATA_COLS if c in sample_df.columns]
            feat_cols = [c for c in sample_df.columns if c not in meta_cols_in_csv]
            print(f"\n  Feature columns ({len(feat_cols)} total):")
            for i, fc in enumerate(feat_cols, 1):
                print(f"    {i:>3}. {fc}")
        except Exception as exc:
            logger.warning("Could not read feature column list: %s", exc)

        # Output files
        print("\n  Output files:")
        for part in ("train", "val", "test"):
            path = reports.get(part, {}).get("output_path", "?")
            print(f"    [{part}] {path}")

        print(f"\n{sep}\n")
