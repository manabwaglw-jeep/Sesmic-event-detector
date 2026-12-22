# Earthquake Guard — Seismic Event Detector

An experimental machine-learning pipeline that turns continuous three-component (`Z`, `N`, `E`) seismic waveforms into real-time detection states using a causal sliding-window engine and a 4-state temporal detector.

> **Disclaimer:** This is an **experimental research and learning project**. It does **not** predict earthquakes and must **not** be used as a safety-critical or public early-warning system.

---

## Table of Contents

1. [What Problem Does This Solve?](#what-problem-does-this-solve)
2. [How the Pipeline Works](#how-the-pipeline-works)
3. [1. Model Performance & Feature Importance](#1-model-performance--feature-importance)
4. [2. Continuous Multi-Event Benchmark (7 Earthquakes)](#2-continuous-multi-event-benchmark-7-earthquakes)
5. [3. Sliding-Window Stride Experiment](#3-sliding-window-stride-experiment)
6. [4. Temporal State Machine & Causal Replay](#4-temporal-state-machine--causal-replay)
7. [Project Structure](#project-structure)
8. [Quick Start](#quick-start)
9. [Limitations & Next Steps](#limitations--next-steps)

---

## What Problem Does This Solve?

A standard classifier only tells you whether a **pre-cut 10-second clip** looks like an earthquake or noise. Real seismometers output an **endless stream of ground motion** mixed with wind, traffic, quarry blasts, and sensor glitches.

**Earthquake Guard** turns a static classifier into a continuous streaming detector:
- **Causal sliding window (`10 s` window, `5 s` stride):** Processes only samples available up to the current window end—zero future sample leakage at window evaluation time.
- **Temporal confirmation state machine:** Distinguishes brief isolated spikes (`POSSIBLE_EVENT`) from sustained earthquakes (`EARTHQUAKE_ACTIVE`), avoiding one-off noise triggers while waiting for confirmation.
- **Audited testing:** Evaluates both real M5.1–M7.1 earthquake recordings and USGS ComCat-checked quiet background periods.

---

## How the Pipeline Works

```mermaid
flowchart LR
    A["Continuous 3C Stream<br/>(Z, N, E @ 100 Hz)"] --> B["Causal Ring Buffer<br/>(10 s window, 5 s stride)"]
    B --> C["Preprocessing<br/>(demean, 5% taper, 1-20 Hz bandpass)"]
    C --> D["Feature Extraction<br/>(41 time, freq & vector features)"]
    D --> E["Frozen Random Forest<br/>(P(EQ) >= 0.50)"]
    E --> F["Temporal State Machine<br/>(Rules A / B / C + Cooldown N=3)"]
    F --> G["State Output<br/>NORMAL | POSSIBLE_EVENT |<br/>EARTHQUAKE_ACTIVE | EVENT_ENDED"]
```

---

## 1. Model Performance & Feature Importance

The classifier is a **frozen Random Forest** (`300` trees, `min_samples_leaf=2`, balanced class weights, threshold `P(EQ) >= 0.50`) trained with **event-grouped splits** on the INSTANCE seismic dataset to prevent waveform leakage.

### Validation vs. Held-Out Test Set

| Metric | Validation Set | Test Set | Difference |
|--------|---------------:|---------:|-----------:|
| **Accuracy** | `0.9492` | `0.9445` | `-0.50%` |
| **Precision** | `0.9823` | `0.9829` | `+0.06%` |
| **Recall** | `0.9614` | `0.9561` | `-0.55%` |
| **F1-score** | `0.9718` | `0.9694` | `-0.25%` |
| **ROC-AUC** | `0.9800` | `0.9740` | `-0.61%` |

<p align="center">
  <img src="backend/data/processed/test_evaluation/test_confusion_matrix.png" alt="Test Set Confusion Matrix" width="46%" />
  <img src="backend/data/processed/test_evaluation/test_roc_curve.png" alt="Test Set ROC Curve" width="46%" />
</p>

### Feature Ablation & Top Features

Combining time-domain, frequency-domain, and 3-component vector-magnitude features outperforms any single feature group:

| Experiment | Features | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|------------|---------:|---------:|----------:|-------:|---------:|--------:|
| `CREST_ONLY` | 3 | `0.9117` | `0.9742` | `0.9275` | `0.9503` | `0.9166` |
| `FREQ_DOMAIN` | 18 | `0.9063` | `0.9530` | `0.9435` | `0.9482` | `0.8914` |
| `TIME_DOMAIN` | 23 | `0.9438` | `0.9809` | `0.9568` | `0.9687` | `0.9688` |
| **`COMBINED`** | **41** | **`0.9492`** | **`0.9823`** | **`0.9614`** | **`0.9718`** | **`0.9800`** |

<p align="center">
  <img src="backend/data/processed/feature_ablation/comparison_bar_chart.png" alt="Feature Ablation Comparison" width="52%" />
  <img src="backend/data/processed/models/rf_feature_importances.png" alt="Random Forest Top 20 Feature Importances" width="44%" />
</p>

---

## 2. Continuous Multi-Event Benchmark (7 Earthquakes)

We evaluated the frozen model on **7 real 15-minute earthquake recordings** (non-overlapping `10 s` baseline windows, `630` windows total):

| Event | Station | Distance | Post-P Rate | Pre-P False Alarms | Max `P(EQ)` | Baseline Delay |
|-------|---------|---------:|------------:|-------------------:|------------:|---------------:|
| 2019 M6.4 Ridgecrest, CA | `IU.TUC.00` | 725.7 km | `100.0%` | 0 | `0.9830` | `-4.90 s` |
| 2018 M7.1 Anchorage, AK | `IU.COLA.00` | 407.1 km | `100.0%` | 0 | `0.9685` | `-2.96 s` |
| 2020 M5.7 Magna, UT | `IU.RSSD.00` | 759.8 km | `93.62%` | 0 | `0.9253` | `-0.86 s` |
| 2020 M6.5 Stanley, ID | `IU.RSSD.00` | 884.6 km | `97.83%` | 0 | `0.9802` | `+3.64 s` |
| 2020 M5.1 Sparta, NC | `IU.WCI.00` | 499.0 km | `100.0%` | 0 | `0.9424` | `-5.22 s` |
| 2011 M5.8 Mineral, VA | `IU.SSPA.00` | 299.8 km | `100.0%` | 0 | `0.9345` | `-7.93 s` |
| 2014 M6.0 South Napa, CA | `IU.COR.00` | 712.4 km | `97.87%` | 1 | `0.9894` | `+1.64 s` |

*Note: Negative delays at 10 s stride occur when the event's P-wave enters a `contains_P` window whose start time precedes the theoretical arrival; see `stride_experiment.py` for explicit `window_end - P` timing.*

<p align="center">
  <img src="backend/data/processed/multi_event_continuous/multi_event_probability_timelines.png" alt="Multi-Event Probability Timelines" width="94%" />
</p>
<p align="center">
  <img src="backend/data/processed/multi_event_continuous/multi_event_operational_metrics.png" alt="Per-Event Operational Metrics" width="90%" />
</p>

---

## 3. Sliding-Window Stride Experiment

Keeping the `10 s` window fixed, we tested how often the detector should run (`10 s`, `5 s`, `2 s`, and `1 s` strides) across the same 7 events:

| Stride | Windows | Events Detected | First-P Flagged | Median Delay (`window_end − P`) | Post-P Rate | Pre-P FA Windows | FA / Hour | Runtime |
|-------:|--------:|----------------:|----------------:|--------------------------------:|------------:|-----------------:|----------:|--------:|
| 10 s | 630 | 7 / 7 | 5 / 7 | `7.04 s` | `98.55%` | 1 | `1.26` | `4.18 s` |
| **5 s** | **1,253** | **7 / 7** | **7 / 7** | **`4.14 s`** | **`98.10%`** | **1** | **`1.27`** | **`10.95 s`** |
| 2 s | 3,122 | 7 / 7 | 7 / 7 | `2.78 s` | `97.60%` | 3 | `3.81` | `29.84 s` |
| 1 s | 6,237 | 7 / 7 | 7 / 7 | `2.14 s` | `97.36%` | 3 | `3.82` | `55.90 s` |

- At **5 s stride**, all `7 / 7` earthquakes are flagged on the very first window containing the P-wave, cutting median delay from `7.04 s` to `4.14 s` without raising false alarms above the 10 s baseline.
- At **2 s and 1 s strides**, inspection showed that one of the Ridgecrest pre-P flags (`434–444 s`, `P(EQ) = 0.7313`) actually captured the real P-wave arriving ~`0.9 s` earlier than the TauP theoretical travel-time table.

<p align="center">
  <img src="backend/data/processed/stride_experiment/stride_experiment_tradeoff.png" alt="Sliding-Window Stride Trade-Off Chart" width="96%" />
</p>

---

## 4. Temporal State Machine & Causal Replay

At `10 s` window and `5 s` stride, we compared raw single-window alerting (**Rule 0**) against three temporal confirmation rules using a 4-state machine:

```text
NORMAL  ──(P >= 0.50)──►  POSSIBLE_EVENT  ──(rule satisfied)──►  EARTHQUAKE_ACTIVE  ──(N windows < 0.50)──►  EVENT_ENDED
```

### Rules Comparison (`5 s` stride, cooldown `N = 3`)

| Rule | Events Detected | Median First-Crossing | Median Confirmation Delay | Post-P Active Rate | Pre-P Merged FA (`0.79 h`) | Quiet Merged FA *(PRELIM, `6.0 h`)* | Combined FA / Hour (`6.79 h`) | Mean Compute / Window |
|------|----------------:|----------------------:|--------------------------:|-------------------:|---------------------------:|--------------------------------------:|------------------------------:|----------------------:|
| **Rule 0** (single window ≥ 0.50) | 7 / 7 | `+4.14 s` | `+4.14 s` | `98.83%` *(676/684)* | 1 | 2 | `0.442 /hr` | `24.70 ms` |
| **Rule A** (2 consecutive ≥ 0.50) | 7 / 7 | `+4.14 s` | `+9.14 s` | `98.10%` *(671/684)* | 0 | 0 | `0.000 /hr` | `26.60 ms` |
| **Rule B** (2 of last 3 ≥ 0.50) | 7 / 7 | `+4.14 s` | `+9.14 s` | `98.10%` *(671/684)* | 0 | 1 | `0.147 /hr` | `23.42 ms` |
| **Rule C** (3 consecutive ≥ 0.50) | 7 / 7 | `+4.14 s` | `+14.14 s` | `97.08%` *(664/684)* | 0 | 0 | `0.000 /hr` | `24.08 ms` |

*Why Rule 0 reports `98.83%` while Rule A/B report `98.10%`: In `replay_detector.py`, all 684 signal windows (`post_P` + `contains_P`) are in the denominator; Rule 0 counts 676 raw flags (`98.83%`), while Rules A and B hold 5 initial onset windows in `POSSIBLE_EVENT` before confirming (`671/684 = 98.10%`).*

<p align="center">
  <img src="backend/data/processed/temporal_detection/temporal_rules_comparison.png" alt="Temporal Confirmation Rules Comparison" width="96%" />
</p>

### Key Verification Checks

| Check | Measured Result | Meaning |
|-------|-----------------|---------|
| **Causal vs. Batch Equivalence** | Max `|ΔP(EQ)| = 0.000000` (`0 / 1,253` mismatches > `1e-6`) | The causal ring buffer matches offline stride-5 predictions identically |
| **Cooldown Hysteresis (`N = 1, 2, 3, 5`)** | `1` flip total for all `N` (Magna coda decay; `0` flips on the other 6 events) | No rapid active/ended flickering observed in the 7-event development set |
| **Preliminary Quiet-Noise Audit** | 2 flagged windows at `IU.TUC` (`03:12:40–03:13:00 UTC`); `0` ComCat events found | Cause unknown (ComCat is incomplete for small local blasts/microseismicity); Rule A & C rejected it, Rule B triggered 1 merged FA |

> **Important:** Overlapping `10 s` windows with `5 s` stride share 50% of their samples, so consecutive windows are **not** independent evidence. The 7 events and 6.0 h quiet records are development data—no rule is claimed optimal.

---

## Project Structure

```text
earthquake-guard/
├── backend/
│   ├── app/
│   │   ├── detection/
│   │   │   ├── state_machine.py        # 4-state DetectorState enum
│   │   │   └── temporal_detector.py    # Rules A / B / C + configurable cooldown
│   │   ├── ml/
│   │   │   ├── instance_features.py    # Preprocessing + 41-feature extraction
│   │   │   ├── instance_loader.py      # INSTANCE dataset loader
│   │   │   └── splitter.py             # Event-grouped train/val/test splits
│   │   ├── seismic/                    # FDSN acquisition, filtering, plots, FastAPI routes
│   │   └── main.py                     # FastAPI entry point
│   ├── scripts/
│   │   ├── stride_experiment.py        # 10 / 5 / 2 / 1 s stride benchmark
│   │   ├── replay_detector.py          # Causal ring-buffer replay evaluator
│   │   └── plot_readme_charts.py       # Chart generator from saved summary CSVs
│   ├── data/
│   │   ├── processed/
│   │   │   ├── models/                 # Frozen random_forest.joblib (9.89 MB)
│   │   │   ├── feature_ablation/       # Ablation CSVs and plots
│   │   │   ├── test_evaluation/        # Held-out test metrics and plots
│   │   │   ├── multi_event_continuous/ # 7-event timelines and metrics
│   │   │   ├── stride_experiment/      # Stride predictions, summary CSV & chart
│   │   │   └── temporal_detection/     # Rule A/B/C CSVs, report & ComCat scripts
│   │   └── raw/                        # Local cache (excluded by .gitignore)
│   └── requirements.txt
├── frontend/                           # Placeholder for future UI
└── README.md
```

---

## Quick Start

### 1. Clone and install dependencies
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

> **Tip:** If `pip install obspy` fails on Windows, install ObsPy via Conda:
> `conda install -c conda-forge obspy`

### 2. Start the FastAPI backend
```bash
cd backend
uvicorn app.main:app --reload --port 8000
```
Open interactive Swagger API docs at `http://localhost:8000/docs`.

### 3. Reproduce the experiments
```bash
# 1. Sliding-window stride experiment (10, 5, 2, 1 s)
python backend/scripts/stride_experiment.py --all-strides

# 2. Causal temporal replay on the 7 events + preliminary noise
python backend/scripts/replay_detector.py --rule A

# 3. Approved 18.0-hour ComCat-verified quiet-noise evaluation (requires internet)
python backend/data/processed/temporal_detection/run_approved_quiet_noise.py
```

---

## Limitations & Next Steps

- **Partially causal preprocessing:** Bandpass filtering (`sosfiltfilt`) runs strictly inside each causal window buffer, while trace-level `BH1/BH2 -> E/N` rotation and `40 -> 100 Hz` resampling are applied to the recording beforehand.
- **Expanded 18.0-hour quiet-noise run pending:** Six `3.0 h` daytime and nighttime windows (`IU.COR`, `IU.TUC`, `IU.SSPA`) have already passed USGS ComCat screening (`global M >= 4.5` with 30-min buffer and `local M >= 2.0` within `5°`) and are ready to run via [`run_approved_quiet_noise.py`](backend/data/processed/temporal_detection/run_approved_quiet_noise.py).
- **Large raw datasets excluded:** Multi-GB raw waveform archives (`INSTANCE` HDF5/tar files and `.npz`/`.mseed` caches) are omitted via [`.gitignore`](.gitignore).

---

## Credits

Built with Python, [ObsPy](https://docs.obspy.org/), [scikit-learn](https://scikit-learn.org/), NumPy, Pandas, SciPy, Matplotlib, and FastAPI. Seismic waveform data sourced via EarthScope FDSN web services and the [INSTANCE](https://www.pi.ingv.it/banche-dati/instance/) benchmark dataset.
