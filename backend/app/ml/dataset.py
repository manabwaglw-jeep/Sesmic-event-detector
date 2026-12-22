"""
ml/dataset.py
=============
Machine-learning dataset preparation pipeline for seismic waveforms.

Pipeline Overview
-----------------
1. Discover raw waveform files (.mseed, .miniseed) in backend/data/raw/.
2. Load each waveform using ObsPy.
3. Apply standard seismological preprocessing:
   - Detrend (demean): removes baseline DC offset.
   - Cosine taper: prevents edge ringing artefacts during filtering.
   - Bandpass filter (0.1 - 5.0 Hz): isolates body and surface wave energy.
   - Note on Normalization: Global or per-window amplitude normalization is
     intentionally omitted here. Normalizing each window to [-1, 1] would destroy
     critical energy features (RMS, peak-to-peak amplitude) that distinguish
     earthquake arrivals from quiet background noise.
4. Segment the preprocessed continuous signal into 10-second non-overlapping windows.
5. Extract time-domain and frequency-domain features from every window:
   - Time domain: mean, std, rms, min, max, peak_to_peak, zero_crossing_rate, crest_factor
   - Frequency domain: dominant_freq, total_spectral_power, spectral_centroid, band energies
6. Assign label = "UNKNOWN" to all windows.
   (Ground truth labeling of earthquake vs. noise or P/S phases is a distinct step).
7. Save the structured feature matrix as a CSV file in backend/data/processed/.

Data Leakage Prevention
-----------------------
Each row includes `source_file` and window timing metadata.
When splitting data into Train, Validation, and Test sets in future stages:
DO NOT randomly split individual 10-second windows across sets!
Doing so causes severe temporal and spatial data leakage (consecutive windows
from the same earthquake event share identical station path effects).
Splits must ALWAYS be grouped by `source_file` / earthquake event.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from obspy import Stream, Trace, read

logger = logging.getLogger("ml.dataset")

# Default directory paths resolved relative to the backend root:
# backend/app/ml/dataset.py -> backend/
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_RAW_DIR = BACKEND_DIR / "data" / "raw"
DEFAULT_PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
DEFAULT_OUTPUT_CSV = DEFAULT_PROCESSED_DIR / "seismic_features.csv"

# Seismic frequency bands for energy partitioning (in Hz):
SEISMIC_FREQUENCY_BANDS = {
    "band_energy_0.1_1.0": (0.1, 1.0),   # Long-period / surface waves
    "band_energy_1.0_3.0": (1.0, 3.0),   # Regional body waves (P/S waves)
    "band_energy_3.0_5.0": (3.0, 5.0),   # Higher-frequency body wave energy
    "band_energy_5.0_10.0": (5.0, 10.0), # Near-field / ambient high-frequency
}


def find_raw_waveform_files(raw_dir: str | Path = DEFAULT_RAW_DIR) -> list[Path]:
    """
    Search a directory for seismic waveform files (.mseed, .miniseed, .sac).

    Parameters
    ----------
    raw_dir : str or Path
        Directory to scan.

    Returns
    -------
    list[Path]
        Sorted list of matching waveform file paths.
    """
    dir_path = Path(raw_dir)
    if not dir_path.exists():
        logger.warning("Raw data directory does not exist: %s", dir_path)
        return []

    valid_extensions = {".mseed", ".miniseed", ".sac"}
    found_files = [
        f for f in dir_path.iterdir()
        if f.is_file() and f.suffix.lower() in valid_extensions and not f.name.startswith(".")
    ]
    return sorted(found_files)


def preprocess_trace(
    trace: Trace,
    freqmin: float = 0.1,
    freqmax: float = 5.0,
    taper_pct: float = 0.05,
    normalize: bool = False,
) -> Trace:
    """
    Apply standard seismic preprocessing to a single ObsPy Trace.

    Parameters
    ----------
    trace : Trace
        The input seismic trace.
    freqmin : float
        Lower cutoff frequency for the bandpass filter in Hz.
    freqmax : float
        Upper cutoff frequency for the bandpass filter in Hz.
    taper_pct : float
        Fraction of trace length to taper with a cosine taper on each side.
    normalize : bool
        Whether to normalize peak amplitude to [-1, 1]. Defaults to False
        because retaining raw amplitude scale is vital for distinguishing
        earthquake shaking levels from noise.

    Returns
    -------
    Trace
        A new preprocessed Trace object.
    """
    proc = trace.copy()

    # 1. Detrend: subtract mean to eliminate DC bias
    proc.detrend("demean")

    # 2. Taper: smoothly attenuate signal at boundaries to prevent filter ringing
    if taper_pct > 0:
        proc.taper(max_percentage=taper_pct, type="cosine")

    # 3. Bandpass filter: 4-pole zero-phase Butterworth filter
    proc.filter("bandpass", freqmin=freqmin, freqmax=freqmax, corners=4, zerophase=True)

    # 4. Optional normalization (disabled by default for dataset preparation)
    if normalize:
        proc.normalize()

    return proc


def extract_window_features(
    window_data: np.ndarray,
    sampling_rate: float,
) -> dict[str, float]:
    """
    Extract statistical, time-domain, and frequency-domain features from a single window.

    Features computed
    -----------------
    - mean: Average amplitude in the window (should be close to 0 after demean).
    - std: Standard deviation of amplitude; reflects overall vibration energy.
    - rms: Root Mean Square amplitude; standard proxy for ground-motion energy.
    - min: Minimum recorded amplitude in counts.
    - max: Maximum recorded amplitude in counts.
    - peak_to_peak: Span between maximum and minimum amplitude (max - min).
    - dominant_freq: Frequency with highest spectral power in Hz.
    - total_spectral_power: Sum of squared FFT magnitudes (total power).
    - spectral_centroid: Power-weighted mean frequency in Hz ("brightness" of signal).
    - band_energy_*: Spectral power partitioned into specific frequency bands.
    - zero_crossing_rate: Fraction of adjacent sample pairs that cross zero.
    - crest_factor: Ratio of absolute peak amplitude to RMS (measures impulsiveness).

    Parameters
    ----------
    window_data : np.ndarray
        1D array of waveform samples for the window.
    sampling_rate : float
        Sampling rate in samples per second (Hz).

    Returns
    -------
    dict[str, float]
        Mapping of feature names to numeric values.
    """
    data = window_data.astype(np.float64)
    n_samples = len(data)

    if n_samples == 0:
        raise ValueError("Cannot extract features from an empty window.")

    # ------------------ Time-domain features ------------------
    mean_val = float(np.mean(data))
    std_val = float(np.std(data))
    rms_val = float(np.sqrt(np.mean(data ** 2)))
    min_val = float(np.min(data))
    max_val = float(np.max(data))
    p2p_val = float(max_val - min_val)

    # Zero Crossing Rate (fraction of sign changes between consecutive points)
    # Using np.signbit detects positive-to-negative and negative-to-positive transitions
    if n_samples > 1:
        sign_changes = np.sum(np.diff(np.signbit(data)) != 0)
        zcr = float(sign_changes / (n_samples - 1))
    else:
        zcr = 0.0

    # Crest Factor: peak amplitude divided by RMS amplitude
    # High crest factors indicate sharp, impulsive transients (like P-wave arrivals)
    peak_abs = float(np.max(np.abs(data)))
    crest_factor = float(peak_abs / rms_val) if rms_val > 1e-12 else 0.0

    # ------------------ Frequency-domain features ------------------
    # Compute Real FFT for real-valued time-series
    fft_vals = np.fft.rfft(data)
    power_spectrum = np.abs(fft_vals) ** 2
    freq_bins = np.fft.rfftfreq(n_samples, d=1.0 / sampling_rate)

    total_power = float(np.sum(power_spectrum))

    # Dominant frequency: frequency bin with maximum spectral power
    if total_power > 0:
        dominant_freq = float(freq_bins[np.argmax(power_spectrum)])
    else:
        dominant_freq = 0.0

    # Spectral centroid: center of mass of the power spectrum (Hz)
    if total_power > 1e-12:
        spectral_centroid = float(np.sum(freq_bins * power_spectrum) / total_power)
    else:
        spectral_centroid = 0.0

    # Partitioned energy in key seismic frequency bands
    band_energies: dict[str, float] = {}
    for band_name, (f_low, f_high) in SEISMIC_FREQUENCY_BANDS.items():
        band_mask = (freq_bins >= f_low) & (freq_bins < f_high)
        if np.any(band_mask):
            band_energies[band_name] = float(np.sum(power_spectrum[band_mask]))
        else:
            band_energies[band_name] = 0.0

    # Combine all features into a single dictionary
    features: dict[str, float] = {
        "mean": mean_val,
        "std": std_val,
        "rms": rms_val,
        "min": min_val,
        "max": max_val,
        "peak_to_peak": p2p_val,
        "dominant_freq": dominant_freq,
        "total_spectral_power": total_power,
        "spectral_centroid": spectral_centroid,
        **band_energies,
        "zero_crossing_rate": zcr,
        "crest_factor": crest_factor,
    }

    return features


def process_waveform_file(
    filepath: str | Path,
    window_length_s: float = 10.0,
    freqmin: float = 0.1,
    freqmax: float = 5.0,
    label: str = "UNKNOWN",
) -> list[dict]:
    """
    Load a MiniSEED file, apply preprocessing, segment into windows, and extract features.

    Parameters
    ----------
    filepath : str or Path
        Path to the raw MiniSEED file.
    window_length_s : float
        Length of each window in seconds (default: 10.0).
    freqmin : float
        Lower cutoff frequency for the bandpass filter in Hz.
    freqmax : float
        Upper cutoff frequency for the bandpass filter in Hz.
    label : str
        Default label to assign to every window (default: 'UNKNOWN').

    Returns
    -------
    list[dict]
        List of dictionaries where each dict represents one window row.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Waveform file does not exist: {path}")

    # Read seismic waveform via ObsPy
    stream: Stream = read(str(path))
    if len(stream) == 0:
        logger.warning("Empty stream loaded from: %s", path)
        return []

    # Use first trace in stream
    raw_trace = stream[0]
    proc_trace = preprocess_trace(raw_trace, freqmin=freqmin, freqmax=freqmax)

    fs = float(proc_trace.stats.sampling_rate)
    window_samples = int(window_length_s * fs)
    if window_samples <= 0:
        raise ValueError(f"Invalid window length: {window_length_s}s with fs={fs}Hz")

    data = proc_trace.data.astype(np.float64)
    total_samples = len(data)
    n_windows = total_samples // window_samples

    logger.info(
        "Processing %s: %d total samples, %d windows of %.1fs (%d samples each)",
        path.name, total_samples, n_windows, window_length_s, window_samples,
    )

    records: list[dict] = []
    base_starttime = proc_trace.stats.starttime

    for win_idx in range(n_windows):
        start_idx = win_idx * window_samples
        end_idx = start_idx + window_samples
        window_slice = data[start_idx:end_idx]

        # Timing metadata
        rel_start_s = win_idx * window_length_s
        rel_end_s = rel_start_s + window_length_s
        utc_start = base_starttime + rel_start_s
        utc_end = base_starttime + rel_end_s

        # Extract numerical features for this window
        features = extract_window_features(window_slice, sampling_rate=fs)

        # Assemble full row dictionary
        record: dict = {
            "source_file": path.name,
            "station_id": f"{proc_trace.stats.network}.{proc_trace.stats.station}.{proc_trace.stats.location}.{proc_trace.stats.channel}",
            "window_id": win_idx,
            "start_time": str(utc_start),
            "end_time": str(utc_end),
            "start_time_rel_s": rel_start_s,
            "end_time_rel_s": rel_end_s,
            **features,
            "label": label,
        }
        records.append(record)

    return records


def create_feature_dataset(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    output_csv: Optional[str | Path] = DEFAULT_OUTPUT_CSV,
    window_length_s: float = 10.0,
    freqmin: float = 0.1,
    freqmax: float = 5.0,
    label: str = "UNKNOWN",
) -> pd.DataFrame:
    """
    Process all raw MiniSEED files in raw_dir, construct a feature DataFrame,
    and save the result to CSV.

    Parameters
    ----------
    raw_dir : str or Path
        Directory containing raw waveform files.
    output_csv : str or Path, optional
        Path to save the generated CSV. If None, CSV is not written.
    window_length_s : float
        Length of each window in seconds (default: 10.0).
    freqmin : float
        Bandpass filter lower cutoff in Hz.
    freqmax : float
        Bandpass filter upper cutoff in Hz.
    label : str
        Initial dataset label (default: 'UNKNOWN').

    Returns
    -------
    pd.DataFrame
        Constructed feature matrix.
    """
    raw_files = find_raw_waveform_files(raw_dir)
    if not raw_files:
        logger.warning("No waveform files found in: %s", raw_dir)
        return pd.DataFrame()

    all_records: list[dict] = []
    for filepath in raw_files:
        logger.info("Extracting features from: %s", filepath.name)
        records = process_waveform_file(
            filepath=filepath,
            window_length_s=window_length_s,
            freqmin=freqmin,
            freqmax=freqmax,
            label=label,
        )
        all_records.extend(records)

    df = pd.DataFrame(all_records)

    if output_csv and not df.empty:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        logger.info("Saved %d window records to: %s", len(df), out_path)

    return df
