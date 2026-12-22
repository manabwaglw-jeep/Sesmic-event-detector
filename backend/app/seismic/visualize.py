"""
seismic/visualize.py
====================
Seismic waveform visualization module using ObsPy and Matplotlib.

This module provides functions to:
1. Inspect raw and preprocessed seismic signals.
2. Compute descriptive time-domain and frequency statistics.
3. Generate publication-quality time-domain waveform plots.
4. Save the generated visualizations as PNG files under backend/data/processed/.

Why bandpass filter at 0.1 Hz - 5.0 Hz?
---------------------------------------
For regional broadband recordings (station IU.ANMO is ~1,020 km from the
2019 M7.1 Ridgecrest earthquake epicenter):
- < 0.1 Hz: Low-frequency baseline tilt, atmospheric thermal fluctuations, and
  instrumental drift dominate.
- 0.1 - 1.0 Hz: Strong regional body wave and high-amplitude dispersed surface
  waves (Rayleigh waves) reside in this window.
- 1.0 - 5.0 Hz: High-frequency P-wave and S-wave phase onsets have sharp energy
  in this band, essential for precise phase arrival picking.
- > 5.0 Hz: High-frequency cultural noise, road traffic, and sensor electronic
  white noise become dominant, especially at regional distances where high
  frequencies attenuate rapidly through crustal rocks.
Hence, 0.1 - 5.0 Hz isolates the earthquake signals while eliminating noise.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server / script usage
import matplotlib.pyplot as plt
import numpy as np
from obspy import Stream, Trace, read
from scipy.signal import welch

logger = logging.getLogger("seismic.visualize")

# Default paths relative to project backend root
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_RAW_FILE = (
    BACKEND_DIR / "data" / "raw" / "IU_ANMO_00_BHZ_20190706_032000.mseed"
)
DEFAULT_OUTPUT_DIR = BACKEND_DIR / "data" / "processed"


def compute_waveform_statistics(trace: Trace) -> dict:
    """
    Compute essential statistical metrics for a seismic trace.

    Returns
    -------
    dict
        Dictionary containing sampling rate, count, duration, amplitude
        extremes, mean, standard deviation, RMS, and dominant frequency.
    """
    data = trace.data.astype(np.float64)
    fs = float(trace.stats.sampling_rate)
    npts = int(trace.stats.npts)
    duration_s = npts / fs if fs > 0 else 0.0

    min_amp = float(np.min(data))
    max_amp = float(np.max(data))
    mean_amp = float(np.mean(data))
    std_amp = float(np.std(data))
    rms_amp = float(np.sqrt(np.mean(data ** 2)))

    # Estimate dominant frequency using Welch Power Spectral Density
    dominant_freq = 0.0
    if len(data) >= 256:
        nperseg = min(1024, len(data))
        freqs, psd = welch(data - mean_amp, fs=fs, nperseg=nperseg)
        dominant_freq = float(freqs[np.argmax(psd)])

    return {
        "network": trace.stats.network,
        "station": trace.stats.station,
        "location": trace.stats.location,
        "channel": trace.stats.channel,
        "sampling_rate": fs,
        "npts": npts,
        "duration_s": duration_s,
        "min_amplitude": min_amp,
        "max_amplitude": max_amp,
        "mean_amplitude": mean_amp,
        "std_amplitude": std_amp,
        "rms_amplitude": rms_amp,
        "dominant_frequency_hz": dominant_freq,
    }


def print_signal_statistics(stats: dict, label: str = "SIGNAL STATISTICS") -> None:
    """Print signal statistics in a clean tabular box format."""
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  {label.upper()}")
    print(sep)
    print(f"  Station Identifier : {stats['network']}.{stats['station']}.{stats['location']}.{stats['channel']}")
    print(f"  Sampling Rate      : {stats['sampling_rate']:.1f} Hz")
    print(f"  Number of Samples  : {stats['npts']:,} samples")
    print(f"  Signal Duration    : {stats['duration_s']:.2f} s ({stats['duration_s']/60:.2f} min)")
    print("-" * 70)
    print(f"  Minimum Amplitude  : {stats['min_amplitude']:+15.2f} counts")
    print(f"  Maximum Amplitude  : {stats['max_amplitude']:+15.2f} counts")
    print(f"  Mean Amplitude     : {stats['mean_amplitude']:+15.4f} counts")
    print(f"  Standard Deviation : {stats['std_amplitude']:15.2f} counts")
    print(f"  RMS Amplitude      : {stats['rms_amplitude']:15.2f} counts")
    if stats.get("dominant_frequency_hz"):
        print(f"  Dominant Frequency : {stats['dominant_frequency_hz']:.3f} Hz")
    print(f"{sep}\n")


def plot_single_waveform(
    trace: Trace,
    output_path: str | Path,
    title_prefix: str = "Seismic Waveform",
    event_name: str = "2019 Ridgecrest Earthquake",
    color: str = "#1f77b4",
    subtitle: Optional[str] = None,
) -> Path:
    """
    Render and save a single time-domain seismic waveform plot.

    Parameters
    ----------
    trace : Trace
        ObsPy Trace object.
    output_path : str or Path
        Target PNG destination path.
    title_prefix : str
        Prefix for plot title (e.g. 'Raw Seismic Waveform').
    event_name : str
        Name of the earthquake event.
    color : str
        Matplotlib color hex string for the waveform curve.
    subtitle : str, optional
        Additional parameter details shown in subtitle.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats = trace.stats
    data = trace.data.astype(np.float64)
    fs = float(stats.sampling_rate)
    elapsed_seconds = np.arange(len(data)) / fs

    fig, ax = plt.subplots(figsize=(13, 5), dpi=150)

    # Plot waveform line
    ax.plot(elapsed_seconds, data, color=color, linewidth=0.7, label=f"{trace.id}")

    # Titles and labels
    main_title = (
        f"{title_prefix}\n"
        f"Network: {stats.network} | Station: {stats.station} | "
        f"Channel: {stats.channel} | Event: {event_name}"
    )
    if subtitle:
        main_title += f"\n[{subtitle}]"

    ax.set_title(main_title, fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Elapsed Time (seconds)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Seismic Amplitude (counts)", fontsize=10, fontweight="bold")

    # Grid styling
    ax.grid(True, linestyle="--", alpha=0.5, color="gray")
    ax.set_xlim(0, elapsed_seconds[-1])

    # Secondary x-axis showing minutes for readability
    ax_top = ax.secondary_xaxis(
        "top",
        functions=(lambda s: s / 60.0, lambda m: m * 60.0)
    )
    ax_top.set_xlabel("Elapsed Time (minutes)", fontsize=9, fontstyle="italic")

    # Add peak amplitude annotation box
    max_idx = int(np.argmax(np.abs(data)))
    peak_time_s = elapsed_seconds[max_idx]
    peak_val = data[max_idx]
    ax.annotate(
        f"Peak: {peak_val:+.1f} @ {peak_time_s:.1f}s",
        xy=(peak_time_s, peak_val),
        xytext=(peak_time_s + 20, peak_val * 0.8),
        arrowprops=dict(facecolor="black", shrink=0.08, width=1, headwidth=6),
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
    )

    ax.legend(loc="upper right", framealpha=0.9, fontsize=9)
    plt.tight_layout()
    fig.savefig(str(output_path), dpi=150)
    plt.close(fig)

    logger.info("Saved single waveform plot: %s", output_path)
    return output_path


def plot_comparison(
    raw_trace: Trace,
    proc_trace: Trace,
    output_path: str | Path,
    event_name: str = "2019 Ridgecrest Earthquake",
    filter_desc: str = "0.1 - 5.0 Hz Bandpass",
) -> Path:
    """
    Render and save a stacked 2-panel comparison of Raw vs. Preprocessed waveform.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats = raw_trace.stats
    fs = float(stats.sampling_rate)

    raw_data = raw_trace.data.astype(np.float64)
    proc_data = proc_trace.data.astype(np.float64)

    raw_t = np.arange(len(raw_data)) / fs
    proc_t = np.arange(len(proc_data)) / fs

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8.5), dpi=150, sharex=True)

    # Main header
    fig.suptitle(
        f"Earthquake Guard: Waveform Preprocessing Analysis\n"
        f"Network: {stats.network} | Station: {stats.station} | "
        f"Channel: {stats.channel} | Event: {event_name}",
        fontsize=12,
        fontweight="bold",
        y=0.97,
    )

    # Panel 1: Raw Waveform
    ax1.plot(raw_t, raw_data, color="#2b5c8f", linewidth=0.6, label="Raw Signal")
    ax1.set_title("1. Raw Seismic Waveform (Unfiltered, baseline DC offset present)", fontsize=10, loc="left", pad=8)
    ax1.set_ylabel("Amplitude (counts)", fontsize=9, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8)

    # Panel 2: Preprocessed Waveform
    ax2.plot(proc_t, proc_data, color="#c0392b", linewidth=0.7, label=f"Preprocessed ({filter_desc})")
    ax2.set_title(
        f"2. Preprocessed Waveform (Demeaned + 5% Cosine Taper + {filter_desc})",
        fontsize=10,
        loc="left",
        pad=8,
    )
    ax2.set_xlabel("Elapsed Time (seconds)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Amplitude (counts)", fontsize=9, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.set_xlim(0, raw_t[-1])
    ax2.legend(loc="upper right", fontsize=8)

    # Secondary x-axis on bottom of panel 2 showing minutes
    ax2_min = ax2.secondary_xaxis(
        -0.22,
        functions=(lambda s: s / 60.0, lambda m: m * 60.0)
    )
    ax2_min.set_xlabel("Elapsed Time (minutes)", fontsize=9, fontstyle="italic")

    fig.subplots_adjust(top=0.88, bottom=0.18, hspace=0.32)
    fig.savefig(str(output_path), dpi=150)
    plt.close(fig)

    logger.info("Saved comparison plot: %s", output_path)
    return output_path


def run_visualization(
    input_file: str | Path = DEFAULT_RAW_FILE,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    freqmin: float = 0.1,
    freqmax: float = 5.0,
    event_name: str = "2019 Ridgecrest Earthquake",
) -> dict[str, Path]:
    """
    Main pipeline:
    1. Reads MiniSEED waveform.
    2. Computes and prints raw statistics.
    3. Plots raw waveform PNG.
    4. Preprocesses waveform (demean, taper, bandpass).
    5. Computes and prints preprocessed statistics.
    6. Explains the filtering range justification.
    7. Plots preprocessed waveform PNG.
    8. Plots stacked comparison PNG.
    """
    input_path = Path(input_file)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Waveform file not found at: {input_path.resolve()}\n"
            "Please run 'python download_sample.py' first to acquire the real waveform."
        )

    # 1. Read waveform
    print(f"\n[1/5] Loading seismic waveform from:\n  {input_path.resolve()}")
    stream: Stream = read(str(input_path))
    raw_trace: Trace = stream[0]

    # 2. Compute and display raw statistics
    raw_stats = compute_waveform_statistics(raw_trace)
    print_signal_statistics(raw_stats, label="Raw Waveform Statistics")

    # 3. Plot raw waveform
    raw_plot_path = out_dir / "raw_waveform.png"
    print(f"[2/5] Generating raw waveform plot -> {raw_plot_path.name}")
    plot_single_waveform(
        trace=raw_trace,
        output_path=raw_plot_path,
        title_prefix="Raw Seismic Waveform",
        event_name=event_name,
        color="#2b5c8f",
        subtitle="Unprocessed Digital Counts",
    )

    # 4. Preprocess: copy, demean, taper, bandpass filter
    print(f"[3/5] Applying preprocessing pipeline...")
    proc_trace: Trace = raw_trace.copy()
    proc_trace.detrend("demean")
    proc_trace.taper(max_percentage=0.05, type="cosine")
    proc_trace.filter(
        type="bandpass",
        freqmin=freqmin,
        freqmax=freqmax,
        corners=4,
        zerophase=True,
    )

    # 5. Compute and display preprocessed statistics
    proc_stats = compute_waveform_statistics(proc_trace)
    print_signal_statistics(proc_stats, label=f"Preprocessed Statistics ({freqmin} - {freqmax} Hz)")

    # 6. Print geophysical filtering justification
    _print_filter_explanation(freqmin, freqmax, raw_stats, proc_stats)

    # 7. Plot preprocessed waveform
    proc_plot_path = out_dir / "preprocessed_waveform.png"
    print(f"[4/5] Generating preprocessed waveform plot -> {proc_plot_path.name}")
    plot_single_waveform(
        trace=proc_trace,
        output_path=proc_plot_path,
        title_prefix="Preprocessed Seismic Waveform",
        event_name=event_name,
        color="#c0392b",
        subtitle=f"Demeaned, Tapered, Bandpass Filtered ({freqmin} - {freqmax} Hz)",
    )

    # 8. Plot side-by-side comparison
    comp_plot_path = out_dir / "waveform_comparison.png"
    print(f"[5/5] Generating comparison plot -> {comp_plot_path.name}")
    plot_comparison(
        raw_trace=raw_trace,
        proc_trace=proc_trace,
        output_path=comp_plot_path,
        event_name=event_name,
        filter_desc=f"{freqmin} - {freqmax} Hz Bandpass",
    )

    print("\nVisualization pipeline completed successfully!")
    print(f"Generated plots saved in: {out_dir.resolve()}")
    print(f"  - {raw_plot_path.name}")
    print(f"  - {proc_plot_path.name}")
    print(f"  - {comp_plot_path.name}\n")

    return {
        "raw_plot": raw_plot_path,
        "preprocessed_plot": proc_plot_path,
        "comparison_plot": comp_plot_path,
    }


def _print_filter_explanation(
    freqmin: float, freqmax: float, raw_stats: dict, proc_stats: dict
) -> None:
    """Print the geophysical rationale for the chosen filtering range."""
    sep = "=" * 70
    print(f"{sep}")
    print("  SEISMIC FILTERING RANGE JUSTIFICATION")
    print(f"{sep}")
    print(f"  Chosen Bandpass Range : {freqmin:.2f} Hz to {freqmax:.2f} Hz (4-pole zero-phase Butterworth)")
    print(f"  Dominant Raw Peak     : {raw_stats.get('dominant_frequency_hz', 0):.3f} Hz")
    print(f"  Raw DC Offset (Mean)  : {raw_stats['mean_amplitude']:+.2f} counts -> Filtered Mean: {proc_stats['mean_amplitude']:+.4f} counts")
    print(f"")
    print("  Why this range is appropriate:")
    print("  1. Regional Earthquake Physics (Epicentral Distance ~1,020 km):")
    print("     The 2019 M7.1 Ridgecrest rupture produces strong body waves (P & S)")
    print("     with characteristic frequencies between 0.5 - 4.0 Hz, and high-energy")
    print("     dispersed surface waves (Rayleigh waves) between 0.1 - 0.3 Hz.")
    print("  2. Low-frequency cut-off (< 0.1 Hz):")
    print("     Eliminates instrument tilt, atmospheric pressure variations, and")
    print("     slow baseline DC drift without removing long-period seismic energy.")
    print("  3. High-frequency cut-off (> 5.0 Hz):")
    print("     Attenuates cultural environmental noise (machinery, vehicles) and")
    print("     sensor digitization noise, giving a clean signal for phase picking.")
    print(f"{sep}\n")


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Visualize raw and preprocessed seismic waveforms with ObsPy and Matplotlib."
    )
    parser.add_argument(
        "--input-file",
        default=str(DEFAULT_RAW_FILE),
        help=f"Path to input MiniSEED file (default: {DEFAULT_RAW_FILE.name})",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Target directory for PNG plots (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--freqmin",
        type=float,
        default=0.1,
        help="Bandpass filter lower cutoff in Hz (default: 0.1)",
    )
    parser.add_argument(
        "--freqmax",
        type=float,
        default=5.0,
        help="Bandpass filter upper cutoff in Hz (default: 5.0)",
    )
    parser.add_argument(
        "--event-name",
        default="2019 Ridgecrest Earthquake",
        help="Name of seismic event for plot headers",
    )

    args = parser.parse_args()

    try:
        run_visualization(
            input_file=args.input_file,
            output_dir=args.output_dir,
            freqmin=args.freqmin,
            freqmax=args.freqmax,
            event_name=args.event_name,
        )
        return 0
    except Exception as exc:
        print(f"\n[ERROR] Visualization failed: {exc}", file=sys.stderr)
        logger.exception("Visualization error:")
        return 1


if __name__ == "__main__":
    sys.exit(main())
