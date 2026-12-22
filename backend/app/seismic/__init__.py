"""
seismic package
===============
Modules for seismic waveform acquisition, processing, and HTTP routing.
"""

from app.seismic import router
from app.seismic.download import download_waveform, WaveformDownloadError
from app.seismic.processor import WaveformProcessor
from app.seismic.visualize import run_visualization

__all__ = [
    "router",
    "download_waveform",
    "WaveformDownloadError",
    "WaveformProcessor",
    "run_visualization",
]
