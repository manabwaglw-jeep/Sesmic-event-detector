# Earthquake Guard

> **Experimental** seismic-analysis and continuous earthquake-detection pipeline.
>
> Current status: Trained Random Forest baseline, 41-feature pipeline, sliding-window stride experiments, and a causal temporal state-machine detector are implemented.
> No earthquake prediction is implemented or implied, and the frontend is not yet built.

---

## Table of Contents

1. [What is this project?](#what-is-this-project)
2. [What are seismic waveforms?](#what-are-seismic-waveforms)
3. [Why do we need preprocessing?](#why-do-we-need-preprocessing)
4. [Future ML pipeline](#future-ml-pipeline)
5. [Project structure](#project-structure)
6. [Installation](#installation)
7. [Running the backend](#running-the-backend)
8. [API overview](#api-overview)

---

## What is this project?

Earthquake Guard is a research-grade application that aims to:

- **Ingest** raw seismic waveform data from standard formats (MiniSEED, SAC, etc.)
- **Preprocess** the signals (filter, normalise, detrend) to make them ML-ready
- **Classify** waveform windows as seismic events or ambient noise *(planned)*
- **Detect** P-wave and S-wave arrivals to localise earthquake hypocenters *(planned)*
- **Estimate** earthquake magnitude *(planned)*
- **Alert** users based on their location and computed shaking intensity *(planned)*

This is a **learning project**. Every major component is heavily commented to explain
the underlying geophysics and signal-processing concepts.

---

## What are seismic waveforms?

A **seismic waveform** is a time-series of ground velocity or acceleration
measurements recorded by a seismometer (a highly sensitive motion sensor).

When an earthquake occurs, it releases energy in the form of **seismic waves**:

| Wave type | Description | Speed |
|-----------|-------------|-------|
| **P-wave** (Primary) | Compressional wave; travels through solid and liquid | ~6 km/s in crust |
| **S-wave** (Secondary) | Shear wave; travels only through solid material | ~3.5 km/s in crust |
| **Surface waves** (Rayleigh, Love) | Travel along the surface; cause most damage | ~3 km/s |

P-waves arrive **first** (hence "Primary"), followed by S-waves. The time difference
between P and S arrivals is proportional to the distance from the earthquake source.

Waveforms are stored in standard formats:

- **MiniSEED** (`.mseed`) - most common; used by IRIS, USGS, EMSC data centres
- **SAC** (`.sac`) - Seismic Analysis Code format; popular in research
- **GCF** - Guralp Compressed Format; used by many broadband sensors

---

## Why do we need preprocessing?

Raw seismic data is messy:

| Problem | Cause | Solution |
|---------|-------|----------|
| DC offset / drift | Instrument electronics | Detrending (`demean`) |
| Edge artefacts | FFT assumes periodicity | Cosine tapering |
| Broadband noise | Wind, traffic, ocean waves | Bandpass filter (1–10 Hz) |
| Varying amplitude | Different epicentral distances | Normalisation |
| Instrument response | Sensor sensitivity varies with frequency | Response removal *(future)* |

The goal of preprocessing is to produce **clean, comparable waveform windows**
that an ML model can learn from without being confused by irrelevant variation.

---

## Future ML pipeline

```
Raw MiniSEED
     |
     v
[WaveformProcessor]
  detrend -> taper -> bandpass -> normalise
     |
     v
[Feature Extraction]          <- Stage 2
  fixed-length windows
  spectrograms / FFT features
     |
     v
[Earthquake/Noise Classifier] <- Stage 2
  CNN-1D or Random Forest
  output: {earthquake, noise}
     |
     v
[Phase Picker]                <- Stage 3
  P-wave and S-wave times
     |
     v
[Magnitude Estimator]         <- Stage 3
  local magnitude Ml
     |
     v
[Location + Distance]         <- Stage 4
  user GPS vs. hypocenter
     |
     v
[Push Notification]           <- Stage 4
  alert if shaking expected
```

---

## Project structure

```
earthquake-guard/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI application factory + routes
│   │   ├── seismic/
│   │   │   ├── download.py      # FDSN seismic acquisition module (ObsPy)
│   │   │   ├── processor.py     # WaveformProcessor class (filtering, detrending)
│   │   │   ├── visualize.py     # Time-domain waveform plotting & statistics
│   │   │   └── router.py        # HTTP endpoints for upload, download, process
│   │   ├── ml/
│   │   │   ├── __init__.py      # ML package exports
│   │   │   └── dataset.py       # Windowing & feature extraction pipeline
│   │   └── utils/
│   │       └── signal_utils.py  # Generic signal-processing helpers
│   ├── data/
│   │   ├── raw/                 # Store real, unmodified .mseed files
│   │   └── processed/           # Preprocessed files, PNG plots, & seismic_features.csv
│   ├── models/                  # Trained ML model artefacts (Stage 2+)
│   ├── download_sample.py       # CLI runner to download real seismic waveforms
│   ├── visualize_sample.py      # CLI runner to inspect & visualize waveforms
│   ├── prepare_dataset.py       # CLI runner to segment waveforms & extract features
│   └── requirements.txt
├── frontend/                    # UI (Stage 2+)
└── README.md
```

---

## Installation

### 1. Create a virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
cd backend
pip install -r requirements.txt
```

> **Note:** ObsPy has compiled C extensions. If `pip install obspy` fails on
> Windows, try installing it via conda:
> ```bash
> conda install -c conda-forge obspy
> ```

---

## Running the backend

```bash
# From the earthquake-guard/ root
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The `--reload` flag watches for file changes and restarts automatically.

Open your browser at:

- **API root / health check:** http://localhost:8000
- **Interactive Swagger docs:** http://localhost:8000/docs
- **OpenAPI schema (JSON):** http://localhost:8000/openapi.json

---

---

## Downloading Real Seismic Waveforms

You can download real seismic data directly from the command line using the FDSN acquisition module:

```bash
# Run from backend directory:
cd backend
python download_sample.py

# Or run with custom station / time parameters:
python download_sample.py --network IU --station ANMO --channel BHZ --starttime 2019-07-06T03:20:00 --endtime 2019-07-06T03:30:00

# Or run via Python module syntax:
python -m app.seismic.download
```

Files are automatically saved as standard **MiniSEED** (`.mseed`) in `backend/data/raw/`.

---

## Waveform Visualization & Preprocessing Inspection

You can inspect the downloaded seismic waveform, display statistical metrics, and generate high-resolution PNG plots:

```bash
# Run from backend directory:
cd backend
python visualize_sample.py

# Or customize the bandpass filter:
python visualize_sample.py --freqmin 0.1 --freqmax 5.0
```

Generated plots are saved in `backend/data/processed/`:
- `raw_waveform.png`: Unprocessed digital counts with peak annotation.
- `preprocessed_waveform.png`: Demeaned, cosine-tapered, and 0.1–5.0 Hz bandpass filtered signal.
- `waveform_comparison.png`: Stacked 2-panel comparison of raw vs. preprocessed signal.

---

## ML Dataset Preparation Pipeline

The dataset preparation module slices raw waveforms into 10-second analysis windows and extracts time- and frequency-domain feature vectors:

```bash
# Run from backend directory:
cd backend
python prepare_dataset.py

# Or customize window length & filter cutoffs:
python prepare_dataset.py --window-length 10.0 --freqmin 0.1 --freqmax 5.0
```

### Extracted Features
- **Time domain:** `mean`, `std`, `rms`, `min`, `max`, `peak_to_peak`, `zero_crossing_rate`, `crest_factor`
- **Frequency domain:** `dominant_freq`, `total_spectral_power`, `spectral_centroid`, and partitioned frequency band energies (`0.1-1.0 Hz`, `1.0-3.0 Hz`, `3.0-5.0 Hz`, `5.0-10.0 Hz`)

Output is saved to **`backend/data/processed/seismic_features.csv`**.

> **Data Leakage Prevention:**  
> All windows are currently marked with `label = "UNKNOWN"`. In future ML model training, train/test splits must be grouped by **`source_file` / earthquake event**, never by randomly shuffling individual windows from the same recording.

---

## Implemented Detection Pipeline & Results

Beyond the initial waveform acquisition and preprocessing API, the repository now includes:

- **Frozen Random Forest Baseline (`backend/data/processed/models/random_forest.joblib`)**
  - 41 engineered features (time-domain, frequency-domain, and 3-component vector-magnitude features; component RMS dropped) with a 1.0–20.0 Hz 4th-order zero-phase Butterworth bandpass filter.
  - Frozen decision threshold: `P(EQ) >= 0.50`.
  - Test set evaluation: Accuracy `0.9445`, Precision `0.9829`, Recall `0.9561`, F1 `0.9694`, ROC-AUC `0.9740`.
- **Sliding-Window Stride Experiment (`backend/scripts/stride_experiment.py`)**
  - Evaluates 7 earthquake recordings (Anchorage, Ridgecrest, Magna, Stanley, Sparta, Mineral, Napa) with a 10 s window at strides of 10, 5, 2, and 1 s.
  - Stride 10 s reproduces the baseline exactly (630 windows, 7/7 events detected, 339/344 post-P windows flagged, 1 pre-P false alarm).
  - Stride 5 s detects 7/7 events on the first window containing P, with a 4.14 s median delay from window end to theoretical P arrival.
- **Temporal State Machine & Causal Replay (`backend/app/detection/`, `backend/scripts/replay_detector.py`)**
  - Four states: `NORMAL`, `POSSIBLE_EVENT`, `EARTHQUAKE_ACTIVE`, `EVENT_ENDED`.
  - Supports Rule 0 (single window), Rule A (2 consecutive), Rule B (2 of last 3), and Rule C (3 consecutive), with configurable cooldown hysteresis (default `N=3`).
  - Causal ring-buffer replay matches the stride-5 batch predictions with a max absolute probability difference of `0.000000`.
- **Quiet-Noise Screening (`backend/data/processed/temporal_detection/`)**
  - Automated USGS ComCat pre-checks verify candidate quiet windows against global `M >= 4.5` (30-min pre-buffer) and local `M >= 2.0` within 5 degrees.
  - Six 3-hour windows (18.0 h total) are verified clear and ready in `run_approved_quiet_noise.py` (evaluation not yet completed).
  - Preliminary 6.0 h quiet-noise outputs are labeled `PRELIMINARY`.

Note: The 7-event benchmark is a development set, not a final test set, and no rule is claimed optimal.

---

## API overview

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/` | Health check |
| `GET`  | `/health` | Detailed health check |
| `GET`  | `/seismic/formats` | List supported file formats |
| `GET`  | `/seismic/raw-files` | List downloaded waveforms in `data/raw/` |
| `POST` | `/seismic/download` | Fetch real waveform from FDSN and save to `data/raw/` |
| `POST` | `/seismic/visualize` | Trigger generation of raw, preprocessed, & comparison plots |
| `GET`  | `/seismic/plots/{plot_name}` | View or download generated PNG plot |
| `POST` | `/seismic/upload` | Upload waveform; returns metadata JSON |
| `POST` | `/seismic/process` | Upload + preprocess; returns PNG waveform plot |

### Example: download real waveform via API

```bash
curl -X POST "http://localhost:8000/seismic/download?network=IU&station=ANMO&channel=BHZ"
```

### Example: upload a waveform (curl)

```bash
curl -X POST http://localhost:8000/seismic/upload \
  -F "file=@data/raw/IU_ANMO_00_BHZ_20190706_032000.mseed"
```

### Example: process a waveform

```bash
curl -X POST http://localhost:8000/seismic/process \
  -F "file=@data/raw/IU_ANMO_00_BHZ_20190706_032000.mseed" \
  -F "freqmin=1.0" \
  -F "freqmax=10.0" \
  -F "normalize=true" \
  -F "detrend=true" \
  --output plot.png
```

---

## Disclaimer

This is an **experimental research project**. It does **not** predict earthquakes
and should **not** be used as a real early-warning system. Earthquake early warning
is a complex, safety-critical problem requiring certified hardware and government-grade
infrastructure.
