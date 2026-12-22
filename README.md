# Earthquake Guard — Seismic Event Detector

An experimental machine-learning pipeline that turns continuous three-component seismic waveforms into real-time earthquake detection states using a causal sliding-window engine and a temporal state machine.

> **Disclaimer:** This is an **experimental research and learning project**. It does **not** predict earthquakes and must **not** be used as a safety-critical or public early-warning system.

---

## Why This Project Exists

A standard machine-learning classifier only knows how to label a pre-cut 10-second file: *earthquake* or *noise*. Real seismometers produce an endless stream of ground motion—including wind, traffic, instrument glitches, and distant tremors.

**Earthquake Guard** bridges that gap by:
1. Extracting 41 time-, frequency-, and vector-magnitude features from 3-component (`Z`, `N`, `E`) seismic data.
2. Classifying overlapping 10-second windows every 5 seconds using a frozen Random Forest model.
3. Confirming events through a 4-state temporal detector so isolated single-window blips do not immediately trigger an alarm.

---

## Key Results at a Glance

### 1. Held-Out Test Set (Frozen Random Forest)
| Metric | Score |
|--------|-------|
| Accuracy | `0.9445` |
| Precision | `0.9829` |
| Recall | `0.9561` |
| F1 Score | `0.9694` |
| ROC-AUC | `0.9740` |

- **Model:** Random Forest (`300` trees, balanced class weights, fixed threshold `P(EQ) >= 0.50`)
- **Features:** 41 features (time-domain excluding component RMS, frequency-domain, and 3-component vector magnitude)
- **Bandpass filter:** `1.0–20.0 Hz`, 4th-order zero-phase Butterworth

<p align="center">
  <img src="backend/data/processed/test_evaluation/test_confusion_matrix.png" alt="Test Confusion Matrix" width="45%" />
  <img src="backend/data/processed/test_evaluation/test_roc_curve.png" alt="Test ROC Curve" width="45%" />
</p>

---

### 2. Sliding-Window Stride Experiment (7 Real Earthquakes, M5.1–M7.1)
Evaluated on 7 continuous recordings (Anchorage, Ridgecrest, Magna, Stanley, Sparta, Mineral, and Napa) with a **10 s window** and varying strides:

| Stride | Windows | Events Detected | First-P Window Flagged | Median Delay (`window_end − P`) | Pre-P False-Alarm Windows | Runtime |
|-------:|--------:|----------------:|-----------------------:|--------------------------------:|--------------------------:|--------:|
| 10 s | 630 | 7 / 7 | 5 / 7 | 7.04 s | 1 | 4.18 s |
| **5 s** | **1,253** | **7 / 7** | **7 / 7** | **4.14 s** | **1** | **10.95 s** |
| 2 s | 3,122 | 7 / 7 | 7 / 7 | 2.78 s | 3 | 29.84 s |
| 1 s | 6,237 | 7 / 7 | 7 / 7 | 2.14 s | 3 | 55.90 s |

*Note: Stride `10 s` reproduces the original baseline exactly (`630` windows, `7/7` events, `339/344` post-P windows flagged, `1` pre-P false alarm). The 7-event benchmark is a development set, not a final test set.*

<p align="center">
  <img src="backend/data/processed/multi_event_continuous/multi_event_probability_timelines.png" alt="Multi-Event Probability Timelines" width="90%" />
</p>

---

### 3. Temporal State Machine & Causal Replay (10 s Window, 5 s Stride)
Instead of alarming on a single spike, the detector tracks four explicit states:

```text
NORMAL -> POSSIBLE_EVENT -> EARTHQUAKE_ACTIVE -> EVENT_ENDED
```

| Rule | Events Detected | Median Delay | Pre-P Merged FA (0.79 h) | Quiet-Noise Merged FA *(Preliminary, 6.0 h)* | Mean Compute / Window |
|------|----------------:|-------------:|-------------------------:|---------------------------------------------:|----------------------:|
| Rule 0 (single window ≥ 0.50) | 7 / 7 | 4.14 s | 1 | 2 | 24.70 ms |
| Rule A (2 consecutive ≥ 0.50) | 7 / 7 | 9.14 s | 0 | 0 | 26.60 ms |
| Rule B (2 of last 3 ≥ 0.50) | 7 / 7 | 9.14 s | 0 | 1 | 23.42 ms |
| Rule C (3 consecutive ≥ 0.50) | 7 / 7 | 14.14 s | 0 | 0 | 24.08 ms |

- **Causal Equivalence:** Replaying the 7 events through the causal ring buffer matches the stride-5 batch predictions with a **maximum absolute probability difference of `0.000000`**.
- **Speed:** Feature extraction and inference take ~23–27 ms per window—hundreds of times faster than the 5-second stride.
- **No Rule Claimed "Best":** Overlapping windows share 50% of their samples, so consecutive windows are not independent evidence.
- **Cooldown Sensitivity:** Testing cooldown hysteresis `N ∈ {1, 2, 3, 5}` on Rule A produced exactly `1` `ACTIVE/ENDED` transition across all 7 events (Magna only, where the late coda drops below `0.50`).
- **Quiet-Noise Status:** The `6.0 h` quiet-noise numbers above are marked **PRELIMINARY**. An expanded **18.0-hour** dataset (6 × 3 h daytime/nighttime windows across `IU.COR`, `IU.TUC`, and `IU.SSPA`) has already been screened against USGS ComCat and is ready to run in [`run_approved_quiet_noise.py`](backend/data/processed/temporal_detection/run_approved_quiet_noise.py).

---

## How It Works

```text
Continuous 3-Component Stream (Z, N, E)
        │
        ▼
Sliding Window Buffer (10 s window, 5 s stride)
        │
        ▼
Preprocessing (demean -> 5% cosine taper -> 1–20 Hz bandpass)
        │
        ▼
Feature Extraction (41 time, frequency & vector-magnitude features)
        │
        ▼
Frozen Random Forest  ──►  P(EQ) probability
        │
        ▼
Temporal State Machine (Rules A / B / C + cooldown hysteresis)
        │
        ▼
NORMAL | POSSIBLE_EVENT | EARTHQUAKE_ACTIVE | EVENT_ENDED
```

---

## Project Structure

```text
earthquake-guard/
├── backend/
│   ├── app/
│   │   ├── detection/
│   │   │   ├── state_machine.py        # 4-state DetectorState enum
│   │   │   └── temporal_detector.py    # Rules A / B / C + cooldown logic
│   │   ├── ml/
│   │   │   ├── instance_features.py    # 41-feature extraction & filtering
│   │   │   ├── instance_loader.py      # INSTANCE dataset loader
│   │   │   └── splitter.py             # Event-grouped train/val/test splits
│   │   ├── seismic/                    # FDSN download, preprocessing, plots, API
│   │   └── main.py                     # FastAPI server
│   ├── scripts/
│   │   ├── stride_experiment.py        # 10 / 5 / 2 / 1 s stride benchmark
│   │   └── replay_detector.py          # Causal ring-buffer replay evaluator
│   ├── data/
│   │   ├── processed/
│   │   │   ├── models/                 # Frozen random_forest.joblib (9.89 MB)
│   │   │   ├── stride_experiment/      # Stride CSVs & summary
│   │   │   ├── temporal_detection/     # Reports, ComCat audits & noise runner
│   │   │   └── test_evaluation/        # Held-out test metrics & plots
│   │   └── raw/                        # Local cache (ignored by Git)
│   └── requirements.txt
├── frontend/                           # Placeholder for future UI
└── README.md
```

---

## Quick Start

### 1. Clone and set up a virtual environment
```bash
git clone https://github.com/manabwaglw-jeep/Sesmic-event-detector.git
cd Sesmic-event-detector

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r backend/requirements.txt
```

> **Tip:** If `pip install obspy` fails on Windows, install it with Conda:
> `conda install -c conda-forge obspy`

### 2. Run the FastAPI backend
```bash
cd backend
uvicorn app.main:app --reload --port 8000
```
Interactive API docs are available at `http://localhost:8000/docs`.

### 3. Reproduce the experiments
```bash
# Run the sliding-window stride experiment (10, 5, 2, 1 s)
python backend/scripts/stride_experiment.py --all-strides

# Run the approved 18-hour quiet-noise evaluation (requires internet for FDSN)
python backend/data/processed/temporal_detection/run_approved_quiet_noise.py
```

---

## Data & Limitations

- Raw multi-GB datasets (`INSTANCE` HDF5/tar files and cached `.npz`/`.mseed` waveforms) are intentionally excluded via `.gitignore`.
- Bandpass filtering uses zero-phase `sosfiltfilt` within each window; channel rotation and `40 -> 100 Hz` resampling are performed on the trace before windowing.
- USGS ComCat checks cannot guarantee the absence of very small local microearthquakes or quarry blasts.
- The 7-event benchmark is small and used for development; broader quiet-period and multi-network testing (e.g., noisier urban/European stations) is planned next.

---

## Credits

Built with Python, [ObsPy](https://docs.obspy.org/), [scikit-learn](https://scikit-learn.org/), NumPy, Pandas, SciPy, Matplotlib, and FastAPI. Seismic waveform data sourced via EarthScope FDSN web services and the [INSTANCE](https://www.pi.ingv.it/banche-dati/instance/) dataset.
