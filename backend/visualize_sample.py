"""
visualize_sample.py
===================
Command-line runner to inspect and visualize the downloaded Ridgecrest
seismic waveform (raw and preprocessed) using ObsPy and Matplotlib.

Usage:
    cd backend
    python visualize_sample.py

Optional flags:
    python visualize_sample.py --freqmin 0.1 --freqmax 5.0
"""

import sys
from pathlib import Path

# Ensure backend root is in sys.path
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.seismic.visualize import main

if __name__ == "__main__":
    sys.exit(main())
