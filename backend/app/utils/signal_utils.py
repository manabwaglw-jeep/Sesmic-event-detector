"""
utils/signal_utils.py
=====================
General-purpose signal-processing helpers that are NOT seismology-specific.

These utilities operate on plain NumPy arrays and are deliberately kept
framework-agnostic so they can be reused across the seismic/, ml/, and
any future modules without creating circular imports.

What belongs here?
------------------
- Pure numeric transforms (FFT, RMS, SNR, etc.)
- Array manipulation helpers
- Anything that depends only on numpy / scipy

What does NOT belong here?
--------------------------
- ObsPy-specific code  -> seismic/processor.py
- FastAPI routing code -> seismic/router.py
- ML model code        -> ml/ (future)
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch


def compute_rms(data: np.ndarray) -> float:
    """
    Compute the Root Mean Square (RMS) amplitude of a signal.

    RMS is a measure of the signal's average power and is often used
    as a simple proxy for ground-motion intensity.

    Parameters
    ----------
    data : np.ndarray
        1-D array of amplitude values.

    Returns
    -------
    float
        RMS value.
    """
    return float(np.sqrt(np.mean(data ** 2)))


def compute_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    """
    Estimate Signal-to-Noise Ratio (SNR) in decibels.

    SNR = 10 * log10(RMS_signal / RMS_noise)

    A higher SNR means the earthquake signal is much stronger than the
    background noise, making it easier to detect and characterise.

    Parameters
    ----------
    signal : np.ndarray
        Samples from the signal window (e.g. after P-wave arrival).
    noise : np.ndarray
        Samples from a pre-event noise window.

    Returns
    -------
    float
        SNR in dB.
    """
    rms_signal = compute_rms(signal)
    rms_noise  = compute_rms(noise)
    if rms_noise == 0:
        return float("inf")
    return float(10 * np.log10(rms_signal / rms_noise))


def compute_power_spectral_density(
    data: np.ndarray,
    sampling_rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate the Power Spectral Density (PSD) using Welch's method.

    The PSD shows how signal power is distributed across frequencies.
    Seismologists use PSDs to:
    - Characterise station noise levels (New Low Noise Model comparison)
    - Distinguish earthquake signals from cultural noise
    - Identify resonance frequencies of the instrument/site

    Parameters
    ----------
    data : np.ndarray
        1-D array of amplitude values.
    sampling_rate : float
        Samples per second (Hz).

    Returns
    -------
    (frequencies, power) : tuple of np.ndarray
        Frequency axis (Hz) and corresponding power values.
    """
    frequencies, power = welch(data, fs=sampling_rate, nperseg=256)
    return frequencies, power


def normalize_array(data: np.ndarray) -> np.ndarray:
    """
    Scale a NumPy array to the range [-1, 1].

    Divides by the maximum absolute value; returns zeros if the array
    is all zeros (to avoid division by zero).
    """
    max_abs = np.max(np.abs(data))
    if max_abs == 0:
        return data.copy()
    return data / max_abs


def zero_mean(data: np.ndarray) -> np.ndarray:
    """
    Subtract the mean from the data (demean / DC removal).

    Parameters
    ----------
    data : np.ndarray
        Input signal.

    Returns
    -------
    np.ndarray
        Signal with zero mean.
    """
    return data - np.mean(data)
