"""
seismic/processor.py
====================
Core seismic waveform processing module built on top of ObsPy.

What is a waveform?
-------------------
A seismic waveform is a time-series of ground-motion measurements recorded
by a seismometer. The raw signal is stored in formats like MiniSEED (.mseed)
or SAC (.sac). Before any machine-learning analysis, we must:

  1. Load and inspect the raw data.
  2. Remove instrument noise / DC offset (detrending & tapering).
  3. Apply bandpass filters to isolate the frequency range of interest.
  4. Normalise the amplitude so signals from different stations are comparable.

This module provides a `WaveformProcessor` class that encapsulates all of
those steps in a reusable, pipeline-friendly way.

Future extension points
-----------------------
- P-wave / S-wave onset detection (STA/LTA picker)
- Instrument response removal (deconvolution)
- Feature extraction for ML (spectrograms, frequency content, etc.)
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so plotting works on servers
import matplotlib.pyplot as plt
import numpy as np

# ObsPy is the de-facto standard Python library for seismology.
# It understands dozens of seismic file formats and wraps many classic
# processing routines (e.g. Butterworth filters, tapers, instrument response).
from obspy import read, Stream, Trace
from obspy.core import UTCDateTime

logger = logging.getLogger(__name__)


class WaveformProcessor:
    """
    Loads, inspects, processes, and saves seismic waveform data.

    Typical usage
    -------------
    >>> proc = WaveformProcessor("data/raw/example.mseed")
    >>> proc.load()
    >>> meta = proc.get_metadata()
    >>> proc.filter(freqmin=1.0, freqmax=10.0)
    >>> proc.normalize()
    >>> proc.save("data/processed/example_processed.mseed")

    Parameters
    ----------
    filepath : str or Path
        Path to the raw seismic waveform file.
    """

    def __init__(self, filepath: str | Path) -> None:
        self.filepath = Path(filepath)
        # `stream` holds the ObsPy Stream object (a collection of Trace objects).
        # Each Trace represents one continuous channel of data.
        self._stream: Optional[Stream] = None

    # ------------------------------------------------------------------
    # 1. Load
    # ------------------------------------------------------------------

    def load(self) -> "WaveformProcessor":
        """
        Read the waveform file from disk into an ObsPy Stream.

        ObsPy's `read()` function auto-detects the file format
        (MiniSEED, SAC, GCF, SEISAN, etc.) so you usually do not
        need to specify it explicitly.
        """
        if not self.filepath.exists():
            raise FileNotFoundError(f"Waveform file not found: {self.filepath}")

        logger.info("Loading waveform from: %s", self.filepath)
        self._stream = read(str(self.filepath))
        logger.info("Loaded %d trace(s).", len(self._stream))
        return self  # Return self to allow method chaining

    # ------------------------------------------------------------------
    # 2. Metadata
    # ------------------------------------------------------------------

    def get_metadata(self) -> list[dict]:
        """
        Extract basic metadata from each Trace in the Stream.

        Metadata includes:
        - Network / Station / Location / Channel codes (NSLC)
        - Start and end times
        - Sampling rate and number of data samples
        - Data type (dtype)
        """
        self._require_loaded()
        metadata = []
        for trace in self._stream:
            stats = trace.stats
            metadata.append({
                "network":       stats.network,
                "station":       stats.station,
                "location":      stats.location,
                "channel":       stats.channel,
                "starttime":     str(stats.starttime),
                "endtime":       str(stats.endtime),
                "sampling_rate": stats.sampling_rate,  # Hz
                "npts":          stats.npts,             # number of samples
                "duration_s":    stats.npts / stats.sampling_rate,
                "dtype":         str(trace.data.dtype),
            })
        return metadata

    # ------------------------------------------------------------------
    # 3. Plot
    # ------------------------------------------------------------------

    def plot(self, output_path: Optional[str | Path] = None) -> bytes:
        """
        Render a simple time-domain waveform plot.

        If `output_path` is given, the figure is saved to that path.
        Always returns the PNG image as raw bytes so the FastAPI endpoint
        can stream it directly to the client without touching the filesystem.

        Parameters
        ----------
        output_path : str or Path, optional
            Where to save the PNG file on disk.
        """
        self._require_loaded()

        n_traces = len(self._stream)
        fig, axes = plt.subplots(n_traces, 1, figsize=(12, 3 * n_traces), squeeze=False)
        fig.suptitle(f"Seismic Waveform - {self.filepath.name}", fontsize=14)

        for idx, trace in enumerate(self._stream):
            ax = axes[idx][0]
            times = trace.times("matplotlib")  # Matplotlib datetime floats
            ax.plot(times, trace.data, color="steelblue", linewidth=0.6)
            ax.set_ylabel(f"{trace.id}\nAmplitude", fontsize=8)
            ax.xaxis_date()
            fig.autofmt_xdate()

        plt.tight_layout()

        # Serialise to bytes
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        plt.close(fig)
        buf.seek(0)
        image_bytes = buf.read()

        if output_path:
            Path(output_path).write_bytes(image_bytes)
            logger.info("Waveform plot saved to: %s", output_path)

        return image_bytes

    # ------------------------------------------------------------------
    # 4. Detrend & Taper (pre-processing helpers)
    # ------------------------------------------------------------------

    def detrend(self, method: str = "demean") -> "WaveformProcessor":
        """
        Remove a trend from the data.

        Seismometers often record a slowly-drifting baseline (DC offset).
        Detrending removes this so that subsequent filters are not
        contaminated by low-frequency drift.

        Parameters
        ----------
        method : str
            'demean'  - subtract the mean (removes DC offset)
            'linear'  - remove a least-squares linear trend
            'constant'- alias for demean
        """
        self._require_loaded()
        self._stream.detrend(method)
        logger.info("Detrended stream using method='%s'.", method)
        return self

    def taper(self, max_percentage: float = 0.05) -> "WaveformProcessor":
        """
        Apply a cosine taper to the edges of each Trace.

        Tapering gradually brings the signal amplitude to zero at both
        ends of the window. This prevents spectral leakage artefacts
        when we later apply FFT-based operations or filters.

        Parameters
        ----------
        max_percentage : float
            Fraction of the trace length to taper on each side (0 - 0.5).
        """
        self._require_loaded()
        self._stream.taper(max_percentage=max_percentage)
        logger.info("Applied %.1f%% cosine taper.", max_percentage * 100)
        return self

    # ------------------------------------------------------------------
    # 5. Filter
    # ------------------------------------------------------------------

    def filter(
        self,
        filter_type: str = "bandpass",
        freqmin: float = 1.0,
        freqmax: float = 10.0,
        corners: int = 4,
        zerophase: bool = True,
    ) -> "WaveformProcessor":
        """
        Apply a frequency filter to isolate signals of interest.

        Why filter?
        -----------
        Seismic data contains contributions at many frequencies:
        - < 0.01 Hz: long-period Earth tides, instrument drift
        -  1-10  Hz: local and regional earthquakes (body waves)
        - 10-100 Hz: near-surface seismicity, quarry blasts
        - > 100 Hz: cultural noise (traffic, machinery)

        A bandpass filter between 1-10 Hz is a sensible starting point
        for detecting moderate-to-large earthquakes.

        Parameters
        ----------
        filter_type : str
            'bandpass', 'lowpass', or 'highpass'
        freqmin : float
            Minimum frequency (Hz) - used by bandpass and highpass.
        freqmax : float
            Maximum frequency (Hz) - used by bandpass and lowpass.
        corners : int
            Number of Butterworth filter poles (higher = steeper roll-off).
        zerophase : bool
            If True, the filter is applied twice (forward + backward) to
            eliminate phase distortion. Recommended for scientific use.
        """
        self._require_loaded()

        kwargs: dict = {"corners": corners, "zerophase": zerophase}
        if filter_type == "bandpass":
            kwargs.update({"freqmin": freqmin, "freqmax": freqmax})
        elif filter_type == "lowpass":
            kwargs["freq"] = freqmax
        elif filter_type == "highpass":
            kwargs["freq"] = freqmin
        else:
            raise ValueError(
                f"Unknown filter_type '{filter_type}'. "
                "Choose from: bandpass, lowpass, highpass."
            )

        self._stream.filter(filter_type, **kwargs)
        logger.info(
            "Applied %s filter (%.2f-%.2f Hz, corners=%d, zerophase=%s).",
            filter_type, freqmin, freqmax, corners, zerophase,
        )
        return self

    # ------------------------------------------------------------------
    # 6. Normalise
    # ------------------------------------------------------------------

    def normalize(self) -> "WaveformProcessor":
        """
        Normalise the amplitude of each Trace to the range [-1, 1].

        Normalisation is essential before feeding data into most ML models
        because it makes the signal amplitude scale-invariant. A magnitude-7
        earthquake recorded 100 km away and a magnitude-4 earthquake recorded
        10 km away might produce similar amplitudes after normalisation,
        helping the model focus on waveform *shape* rather than raw amplitude.

        Note: For magnitude estimation tasks you would NOT normalise, because
        absolute amplitude carries important information. This is why we keep
        normalisation as an optional, explicit step.
        """
        self._require_loaded()
        self._stream.normalize()
        logger.info("Normalised stream amplitudes to [-1, 1].")
        return self

    # ------------------------------------------------------------------
    # 7. Save
    # ------------------------------------------------------------------

    def save(
        self,
        output_path: str | Path,
        file_format: str = "MSEED",
    ) -> Path:
        """
        Write the processed stream back to disk.

        Parameters
        ----------
        output_path : str or Path
            Destination file path.
        file_format : str
            ObsPy-recognised format string: 'MSEED', 'SAC', 'SEGY', etc.
        """
        self._require_loaded()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._stream.write(str(output_path), format=file_format)
        logger.info("Saved processed waveform to: %s", output_path)
        return output_path

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_loaded(self) -> None:
        """Raise a clear error if `load()` has not been called yet."""
        if self._stream is None:
            raise RuntimeError(
                "No waveform loaded. Call .load() before processing."
            )

    @property
    def stream(self) -> Stream:
        """Direct access to the underlying ObsPy Stream (read-only)."""
        self._require_loaded()
        return self._stream
