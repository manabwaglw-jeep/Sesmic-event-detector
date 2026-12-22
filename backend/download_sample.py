"""
download_sample.py
==================
Convenience command-line runner to download a real seismic waveform.

Can be run directly from the backend directory:
    python download_sample.py

Or with custom parameters:
    python download_sample.py --station ANMO --channel BHZ

Or from anywhere via the module:
    python -m app.seismic.download
"""

import sys
from pathlib import Path

# Ensure backend root is on sys.path so app.* imports resolve seamlessly
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.seismic.download import main

if __name__ == "__main__":
    sys.exit(main())
