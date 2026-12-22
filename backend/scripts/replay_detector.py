"""
replay_detector.py
==================
Deterministic incremental replay of continuous 3-component seismic data.
Simulates live streaming ingestion with a 10 s analysis window and 5 s stride.

Evaluates temporal detector rules:
  - Rule A: 2 consecutive windows with P(EQ) >= 0.50
  - Rule B: 2 of the last 3 windows with P(EQ) >= 0.50
  - Rule C: 3 consecutive windows with P(EQ) >= 0.50

Operates causally: each window uses only samples available up to that window's end.
Evaluates:
  1. The 7 development earthquake events (M5.1-M7.1)
  2. Extra 6.0 hours of quiet-period broadband noise (IU.COR, IU.TUC, IU.SSPA)

Usage:
  python backend/scripts/replay_detector.py --rule A
  python backend/scripts/replay_detector.py --rule B
  python backend/scripts/replay_detector.py --rule C
  python backend/scripts/replay_detector.py --all
  python backend/scripts/replay_detector.py --all --cooldown-windows 3

Outputs saved to:
  backend/data/processed/temporal_detection/
    temporal_detection_summary.csv
    predictions_rule_A.csv, predictions_rule_B.csv, predictions_rule_C.csv
    temporal_detection_report.txt
"""

import argparse
import sys
import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import joblib
import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import locations2degrees, gps2dist_azimuth
from obspy.taup import TauPyModel

# ---------------------------------------------------------------------------
# Setup paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.detection.state_machine import DetectorState
from app.detection.temporal_detector import TemporalDetector
from app.ml.instance_features import (
    preprocess_component,
    _time_features,
    _freq_features,
    _vector_magnitude_features,
    _build_sos_filter,
)

MODEL_FILE = BACKEND_DIR / "data" / "processed" / "models" / "random_forest.joblib"
TRAIN_FEAT_CSV = BACKEND_DIR / "data" / "processed" / "instance_features" / "train_features.csv"
OUT_DIR = BACKEND_DIR / "data" / "processed" / "temporal_detection"
CACHE_DIR = BACKEND_DIR / "data" / "raw" / "cache"

OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

METADATA_COLS = [
    "trace_name", "source_id", "station_network_code", "station_code",
    "station_location_code", "station_channels",
    "station_latitude_deg", "station_longitude_deg", "station_elevation_m",
    "trace_start_time", "label", "split",
]
DROPPED_FEATURES = ["E_rms", "N_rms", "Z_rms"]

FS = 100.0
WIN_LEN_S = 10.0
STRIDE_S = 5.0
WIN_SAMPLES = int(WIN_LEN_S * FS)      # 1000 samples
STRIDE_SAMPLES = int(STRIDE_S * FS)    # 500 samples
THRESHOLD = 0.50

# ---------------------------------------------------------------------------
# Event catalogs
# ---------------------------------------------------------------------------
EVENT_CATALOG = [
    {
        "event_id": "ridgecrest_2019_m64",
        "event_name": "2019 M6.4 Ridgecrest Foreshock, CA",
        "origin_utc": "2019-07-04T17:33:49.00",
        "eq_lat": 35.705, "eq_lon": -117.504, "depth_km": 10.5, "mag": 6.4,
        "net": "IU", "sta": "TUC", "loc": "00", "cha": "BH?",
        "start_utc": "2019-07-04T17:28:00.00",
        "end_utc": "2019-07-04T17:43:00.00",
    },
    {
        "event_id": "anchorage_2018_m71",
        "event_name": "2018 M7.1 Anchorage Earthquake, AK",
        "origin_utc": "2018-11-30T17:29:29.00",
        "eq_lat": 61.346, "eq_lon": -149.955, "depth_km": 46.7, "mag": 7.1,
        "net": "IU", "sta": "COLA", "loc": "00", "cha": "BH?",
        "start_utc": "2018-11-30T17:24:00.00",
        "end_utc": "2018-11-30T17:39:00.00",
    },
    {
        "event_id": "magna_2020_m57",
        "event_name": "2020 M5.7 Magna, Utah",
        "origin_utc": "2020-03-18T13:09:31.00",
        "eq_lat": 40.751, "eq_lon": -112.078, "depth_km": 11.9, "mag": 5.7,
        "net": "IU", "sta": "RSSD", "loc": "00", "cha": "BH?",
        "start_utc": "2020-03-18T13:04:00.00",
        "end_utc": "2020-03-18T13:19:00.00",
    },
    {
        "event_id": "stanley_2020_m65",
        "event_name": "2020 M6.5 Stanley, Idaho",
        "origin_utc": "2020-03-31T23:52:31.00",
        "eq_lat": 44.465, "eq_lon": -115.118, "depth_km": 10.0, "mag": 6.5,
        "net": "IU", "sta": "RSSD", "loc": "00", "cha": "BH?",
        "start_utc": "2020-03-31T23:47:00.00",
        "end_utc": "2020-04-01T00:02:00.00",
    },
    {
        "event_id": "sparta_2020_m51",
        "event_name": "2020 M5.1 Sparta, North Carolina",
        "origin_utc": "2020-08-09T12:07:37.00",
        "eq_lat": 36.476, "eq_lon": -81.106, "depth_km": 7.6, "mag": 5.1,
        "net": "IU", "sta": "WCI", "loc": "00", "cha": "BH?",
        "start_utc": "2020-08-09T12:02:00.00",
        "end_utc": "2020-08-09T12:17:00.00",
    },
    {
        "event_id": "mineral_2011_m58",
        "event_name": "2011 M5.8 Mineral, Virginia",
        "origin_utc": "2011-08-23T17:51:04.00",
        "eq_lat": 37.936, "eq_lon": -77.933, "depth_km": 6.0, "mag": 5.8,
        "net": "IU", "sta": "SSPA", "loc": "00", "cha": "BH?",
        "start_utc": "2011-08-23T17:46:00.00",
        "end_utc": "2011-08-23T18:01:00.00",
    },
    {
        "event_id": "napa_2014_m60",
        "event_name": "2014 M6.0 South Napa, California",
        "origin_utc": "2014-08-24T10:20:44.00",
        "eq_lat": 38.215, "eq_lon": -122.312, "depth_km": 11.1, "mag": 6.0,
        "net": "IU", "sta": "COR", "loc": "00", "cha": "BH?",
        "start_utc": "2014-08-24T10:15:00.00",
        "end_utc": "2014-08-24T10:30:00.00",
    },
]

QUIET_NOISE_CATALOG = [
    {
        "event_id": "quiet_tuc_2h",
        "event_name": "Quiet Background Noise (IU.TUC)",
        "net": "IU", "sta": "TUC", "loc": "00", "cha": "BH?",
        "start_utc": "2023-05-15T02:00:00.00",
        "end_utc": "2023-05-15T04:00:00.00",
        "duration_hours": 2.0,
    },
    {
        "event_id": "quiet_cor_2h",
        "event_name": "Quiet Background Noise (IU.COR)",
        "net": "IU", "sta": "COR", "loc": "00", "cha": "BH?",
        "start_utc": "2023-05-15T02:00:00.00",
        "end_utc": "2023-05-15T04:00:00.00",
        "duration_hours": 2.0,
    },
    {
        "event_id": "quiet_sspa_2h",
        "event_name": "Quiet Background Noise (IU.SSPA)",
        "net": "IU", "sta": "SSPA", "loc": "00", "cha": "BH?",
        "start_utc": "2023-05-15T02:00:00.00",
        "end_utc": "2023-05-15T04:00:00.00",
        "duration_hours": 2.0,
    },
]


def extract_window_features(
    w_e_raw: np.ndarray,
    w_n_raw: np.ndarray,
    w_z_raw: np.ndarray,
    sos_filter: np.ndarray,
    feat_cols: List[str],
) -> List[float]:
    """Causally preprocess and extract 41 features for a single 10-second window buffer."""
    w_e = preprocess_component(w_e_raw, sos=sos_filter)
    w_n = preprocess_component(w_n_raw, sos=sos_filter)
    w_z = preprocess_component(w_z_raw, sos=sos_filter)

    tf_e, ff_e = _time_features(w_e), _freq_features(w_e, fs=FS)
    tf_n, ff_n = _time_features(w_n), _freq_features(w_n, fs=FS)
    tf_z, ff_z = _time_features(w_z), _freq_features(w_z, fs=FS)
    vm = _vector_magnitude_features(w_e, w_n, w_z)

    feats: Dict[str, float] = {}
    for comp, tf, ff in [("E", tf_e, ff_e), ("N", tf_n, ff_n), ("Z", tf_z, ff_z)]:
        for k, v in tf.items():
            if k != "rms":
                feats[f"{comp}_{k}"] = v
        for k, v in ff.items():
            feats[f"{comp}_{k}"] = v
    feats.update(vm)

    return [feats[c] for c in feat_cols]


def load_or_fetch_recording(
    meta: Dict[str, Any],
    client: Client,
    taup_model: Optional[TauPyModel] = None,
) -> Dict[str, Any]:
    """Load recording from local cache or fetch from EarthScope FDSN, rotate to ZNE, resample to 100 Hz."""
    ev_id = meta["event_id"]
    cache_file = CACHE_DIR / f"{ev_id}_zne_100hz.npz"

    is_earthquake = ("origin_utc" in meta)
    t0 = UTCDateTime(meta["start_utc"])
    t1 = UTCDateTime(meta["end_utc"])

    p_rel_s = None
    s_rel_s = None
    dist_km = None

    if cache_file.exists():
        data = np.load(cache_file)
        data_e = data["data_e"]
        data_n = data["data_n"]
        data_z = data["data_z"]
        min_len = len(data_e)
        if "p_rel_s" in data and float(data["p_rel_s"]) >= 0:
            p_rel_s = float(data["p_rel_s"])
            s_rel_s = float(data["s_rel_s"]) if float(data["s_rel_s"]) >= 0 else None
            dist_km = float(data["dist_km"]) if "dist_km" in data else None
        print(f"  [CACHE] Loaded {ev_id} ({min_len} samples @ 100 Hz)")
    else:
        print(f"  [FDSN] Downloading {ev_id} ({meta['net']}.{meta['sta']}) ...", end=" ", flush=True)
        st = client.get_waveforms(meta["net"], meta["sta"], meta["loc"], meta["cha"], t0, t1)
        inv = client.get_stations(
            network=meta["net"], station=meta["sta"], location=meta["loc"],
            channel=meta["cha"], level="channel", starttime=t0,
        )
        sta_obj = inv[0][0]

        if is_earthquake and taup_model is not None:
            origin_t = UTCDateTime(meta["origin_utc"])
            dist_deg = locations2degrees(meta["eq_lat"], meta["eq_lon"], sta_obj.latitude, sta_obj.longitude)
            dist_m, _, _ = gps2dist_azimuth(meta["eq_lat"], meta["eq_lon"], sta_obj.latitude, sta_obj.longitude)
            dist_km = dist_m / 1000.0

            arr_p = taup_model.get_travel_times(
                source_depth_in_km=meta["depth_km"], distance_in_degree=dist_deg, phase_list=["P", "p", "Pn"]
            )
            arr_s = taup_model.get_travel_times(
                source_depth_in_km=meta["depth_km"], distance_in_degree=dist_deg, phase_list=["S", "s", "Sn"]
            )
            p_travel = arr_p[0].time if arr_p else None
            s_travel = arr_s[0].time if arr_s else None
            p_rel_s = float((origin_t + p_travel) - t0)
            s_rel_s = float((origin_t + s_travel) - t0) if s_travel else None

        st.rotate(method="->ZNE", inventory=inv)
        tr_e = st.select(channel="*E")[0].resample(FS)
        tr_n = st.select(channel="*N")[0].resample(FS)
        tr_z = st.select(channel="*Z")[0].resample(FS)

        data_e = tr_e.data.astype(np.float64)
        data_n = tr_n.data.astype(np.float64)
        data_z = tr_z.data.astype(np.float64)
        min_len = min(len(data_e), len(data_n), len(data_z))
        data_e = data_e[:min_len]
        data_n = data_n[:min_len]
        data_z = data_z[:min_len]

        np.savez_compressed(
            cache_file,
            data_e=data_e,
            data_n=data_n,
            data_z=data_z,
            p_rel_s=p_rel_s if p_rel_s is not None else -1.0,
            s_rel_s=s_rel_s if s_rel_s is not None else -1.0,
            dist_km=dist_km if dist_km is not None else -1.0,
        )
        print(f"OK ({min_len} samples, cached to disk)")

    return {
        "meta": meta,
        "is_earthquake": is_earthquake,
        "data_e": data_e,
        "data_n": data_n,
        "data_z": data_z,
        "min_len": min_len,
        "p_rel_s": p_rel_s,
        "s_rel_s": s_rel_s,
        "dist_km": dist_km,
    }


def replay_single_stream(
    recording: Dict[str, Any],
    detector: TemporalDetector,
    rf: Any,
    feat_cols: List[str],
    sos_filter: np.ndarray,
    verbose: bool = True,
) -> Tuple[List[Dict[str, Any]], List[float]]:
    """Incrementally replay continuous stream in 5 s steps with ring buffer."""
    detector.reset()

    meta = recording["meta"]
    ev_id = meta["event_id"]
    is_eq = recording["is_earthquake"]
    p_rel_s = recording["p_rel_s"]
    data_e = recording["data_e"]
    data_n = recording["data_n"]
    data_z = recording["data_z"]
    min_len = recording["min_len"]

    records: List[Dict[str, Any]] = []
    compute_times_ms: List[float] = []

    # Ring buffer for causal ingestion: 1000 samples (10 s)
    buffer_e = np.zeros(WIN_SAMPLES, dtype=np.float64)
    buffer_n = np.zeros(WIN_SAMPLES, dtype=np.float64)
    buffer_z = np.zeros(WIN_SAMPLES, dtype=np.float64)

    # Initial fill: first 10 s (samples 0 .. 999)
    if min_len < WIN_SAMPLES:
        return records, compute_times_ms

    buffer_e[:] = data_e[:WIN_SAMPLES]
    buffer_n[:] = data_n[:WIN_SAMPLES]
    buffer_z[:] = data_z[:WIN_SAMPLES]

    current_sample_end = WIN_SAMPLES
    step_idx = 0

    while current_sample_end <= min_len:
        w_start_s = (current_sample_end - WIN_SAMPLES) / FS
        w_end_s = current_sample_end / FS

        # Measure compute time for this window (preprocessing + features + inference)
        t_start = time.perf_counter()

        feat_vec = extract_window_features(buffer_e, buffer_n, buffer_z, sos_filter, feat_cols)
        prob_eq = float(rf.predict_proba([feat_vec])[0, 1])
        new_state = detector.process_window(prob_eq, w_start_s, w_end_s)

        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        compute_times_ms.append(t_elapsed_ms)

        # Categorize window relative to theoretical P
        category = "noise"
        if is_eq and p_rel_s is not None:
            if w_end_s < p_rel_s:
                category = "pre_P"
            elif w_start_s >= p_rel_s:
                category = "post_P"
            else:
                category = "contains_P"

        records.append({
            "event_id": ev_id,
            "station": f"{meta['net']}.{meta['sta']}.{meta['loc']}",
            "step_idx": step_idx,
            "window_start": round(w_start_s, 2),
            "window_end": round(w_end_s, 2),
            "probability": round(prob_eq, 4),
            "raw_flag": int(prob_eq >= THRESHOLD),
            "state": new_state.value,
            "category": category,
            "compute_time_ms": round(t_elapsed_ms, 2),
        })

        if verbose and (step_idx < 8 or "ACTIVE" in new_state.value or "ENDED" in new_state.value):
            print(f"    time={w_end_s:6.1f}s  state={new_state.value:<18} P(EQ)={prob_eq:.4f}")

        # Ingestion step: advance by STRIDE_SAMPLES (500 samples = 5 s)
        next_sample_end = current_sample_end + STRIDE_SAMPLES
        if next_sample_end <= min_len:
            # Shift buffer left by STRIDE_SAMPLES and append incoming chunk
            buffer_e[:-STRIDE_SAMPLES] = buffer_e[STRIDE_SAMPLES:]
            buffer_n[:-STRIDE_SAMPLES] = buffer_n[STRIDE_SAMPLES:]
            buffer_z[:-STRIDE_SAMPLES] = buffer_z[STRIDE_SAMPLES:]

            buffer_e[-STRIDE_SAMPLES:] = data_e[current_sample_end:next_sample_end]
            buffer_n[-STRIDE_SAMPLES:] = data_n[current_sample_end:next_sample_end]
            buffer_z[-STRIDE_SAMPLES:] = data_z[current_sample_end:next_sample_end]

        current_sample_end = next_sample_end
        step_idx += 1

    return records, compute_times_ms


def compute_metrics_for_rule(
    rule_name: str,
    all_eq_records: List[Dict[str, Any]],
    all_noise_records: List[Dict[str, Any]],
    per_event_detectors: Dict[str, TemporalDetector],
    per_noise_detectors: Dict[str, TemporalDetector],
    recordings_map: Dict[str, Dict[str, Any]],
    compute_times_ms: List[float],
    total_runtime_s: float,
    cooldown_windows: int,
) -> Dict[str, Any]:
    """Compute complete comparative metrics for a rule across both datasets."""
    df_eq = pd.DataFrame(all_eq_records)
    df_noise = pd.DataFrame(all_noise_records) if all_noise_records else pd.DataFrame()

    # -------------------------------------------------------------
    # 1. Metrics on the 7 Earthquake Events
    # -------------------------------------------------------------
    total_events = len(EVENT_CATALOG)
    events_detected = 0
    first_p_detections = 0
    detection_delays: List[float] = []
    first_crossing_delays: List[float] = []
    active_ended_flips_per_event: List[int] = []

    for ev in EVENT_CATALOG:
        ev_id = ev["event_id"]
        det = per_event_detectors[ev_id]
        rec = recordings_map[ev_id]
        p_rel_s = rec["p_rel_s"]

        flips = det.active_ended_flips
        active_ended_flips_per_event.append(flips)

        if det.detection_time is not None:
            events_detected += 1
            delay = round(det.detection_time - p_rel_s, 2)
            detection_delays.append(delay)

        if det.first_crossing_time is not None:
            first_cross_delay = round(det.first_crossing_time - p_rel_s, 2)
            first_crossing_delays.append(first_cross_delay)

        # Check if the contains_P window was flagged as ACTIVE or crossed
        sub_p = df_eq[(df_eq["event_id"] == ev_id) & (df_eq["category"] == "contains_P")]
        if len(sub_p) > 0:
            if any(r["raw_flag"] == 1 for _, r in sub_p.iterrows()):
                first_p_detections += 1

    missed_events = total_events - events_detected
    median_delay = float(np.median(detection_delays)) if detection_delays else None
    mean_delay = float(np.mean(detection_delays)) if detection_delays else None
    median_first_cross_delay = float(np.median(first_crossing_delays)) if first_crossing_delays else None

    # Post-P detection rate: post_P + contains_P windows where state == EARTHQUAKE_ACTIVE
    post_signal_df = df_eq[df_eq["category"].isin(["post_P", "contains_P"])]
    total_post_signal_windows = len(post_signal_df)
    post_active_windows = int((post_signal_df["state"] == "EARTHQUAKE_ACTIVE").sum())
    post_detection_rate = round((post_active_windows / total_post_signal_windows) * 100.0, 2) if total_post_signal_windows > 0 else 0.0

    # Longest consecutive active detection streak across post-P
    max_consecutive_active = 0
    for ev_id, group in df_eq.groupby("event_id"):
        cur_streak = 0
        for s in group["state"]:
            if s == "EARTHQUAKE_ACTIVE":
                cur_streak += 1
                if cur_streak > max_consecutive_active:
                    max_consecutive_active = cur_streak
            else:
                cur_streak = 0

    # Pre-P false alarms in the 7 events
    pre_p_df = df_eq[df_eq["category"] == "pre_P"]
    total_pre_p_windows = len(pre_p_df)
    pre_p_raw_flagged = int((pre_p_df["raw_flag"] == 1).sum())
    pre_p_active_windows = int((pre_p_df["state"] == "EARTHQUAKE_ACTIVE").sum())

    # Pre-P merged false-alarm events
    pre_p_merged_events = 0
    for ev_id, group in pre_p_df.groupby("event_id"):
        in_active = False
        for s in group["state"]:
            if s == "EARTHQUAKE_ACTIVE" and not in_active:
                pre_p_merged_events += 1
                in_active = True
            elif s != "EARTHQUAKE_ACTIVE":
                in_active = False

    pre_noise_hours_7events = round((total_pre_p_windows * STRIDE_S) / 3600.0, 3)
    pre_fa_per_hour_7events = round(pre_p_merged_events / pre_noise_hours_7events, 3) if pre_noise_hours_7events > 0 else 0.0

    # -------------------------------------------------------------
    # 2. Metrics on the Extra Quiet-Period Noise (6.0 hours)
    # -------------------------------------------------------------
    quiet_noise_windows = len(df_noise)
    quiet_noise_hours = round((quiet_noise_windows * STRIDE_S) / 3600.0, 2) if quiet_noise_windows > 0 else 0.0

    quiet_raw_flagged = int((df_noise["raw_flag"] == 1).sum()) if quiet_noise_windows > 0 else 0
    quiet_active_windows = int((df_noise["state"] == "EARTHQUAKE_ACTIVE").sum()) if quiet_noise_windows > 0 else 0

    quiet_merged_events = 0
    if quiet_noise_windows > 0:
        for ev_id, group in df_noise.groupby("event_id"):
            in_active = False
            for s in group["state"]:
                if s == "EARTHQUAKE_ACTIVE" and not in_active:
                    quiet_merged_events += 1
                    in_active = True
                elif s != "EARTHQUAKE_ACTIVE":
                    in_active = False

    quiet_fa_per_hour = round(quiet_merged_events / quiet_noise_hours, 3) if quiet_noise_hours > 0 else 0.0

    # Combined false alarms across all pure noise (pre-P + quiet)
    combined_noise_hours = round(pre_noise_hours_7events + quiet_noise_hours, 3)
    combined_merged_fa = pre_p_merged_events + quiet_merged_events
    combined_fa_per_hour = round(combined_merged_fa / combined_noise_hours, 3) if combined_noise_hours > 0 else 0.0

    # Compute time summary
    mean_compute_ms = round(float(np.mean(compute_times_ms)), 2) if compute_times_ms else 0.0
    median_compute_ms = round(float(np.median(compute_times_ms)), 2) if compute_times_ms else 0.0
    max_compute_ms = round(float(np.max(compute_times_ms)), 2) if compute_times_ms else 0.0

    return {
        "rule": rule_name,
        "cooldown_windows": cooldown_windows,
        # 7-event metrics
        "events_evaluated": total_events,
        "events_detected": events_detected,
        "missed_events": missed_events,
        "first_p_window_flagged": first_p_detections,
        "median_detection_delay_s": median_delay,
        "mean_detection_delay_s": mean_delay,
        "median_first_crossing_delay_s": median_first_cross_delay,
        "post_signal_active_rate_pct": post_detection_rate,
        "max_consecutive_active_windows": max_consecutive_active,
        "active_ended_flips_mean": round(float(np.mean(active_ended_flips_per_event)), 2),
        "total_active_ended_flips": sum(active_ended_flips_per_event),
        # 7-event pre-P false alarms
        "pre_p_noise_hours": pre_noise_hours_7events,
        "pre_p_raw_flagged_windows": pre_p_raw_flagged,
        "pre_p_active_windows": pre_p_active_windows,
        "pre_p_merged_false_alarms": pre_p_merged_events,
        "pre_p_fa_per_hour": pre_fa_per_hour_7events,
        # Extra quiet-period metrics
        "quiet_noise_hours": quiet_noise_hours,
        "quiet_raw_flagged_windows": quiet_raw_flagged,
        "quiet_active_windows": quiet_active_windows,
        "quiet_merged_false_alarms": quiet_merged_events,
        "quiet_fa_per_hour": quiet_fa_per_hour,
        # Combined false alarm rate
        "combined_noise_hours": combined_noise_hours,
        "combined_merged_false_alarms": combined_merged_fa,
        "combined_fa_per_hour": combined_fa_per_hour,
        # Latency & Runtime
        "mean_compute_time_ms": mean_compute_ms,
        "median_compute_time_ms": median_compute_ms,
        "max_compute_time_ms": max_compute_ms,
        "runtime_s": round(total_runtime_s, 2),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Incremental causal replay detector for Earthquake Guard."
    )
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--rule", type=str, choices=["A", "B", "C"],
                       help="Specific rule to evaluate (A, B, or C)")
    group.add_argument("--all", action="store_true", default=True,
                       help="Run all rules: A, B, and C (default)")
    parser.add_argument("--cooldown-windows", type=int, default=3,
                        help="Consecutive quiet windows below threshold required to end active event (default: 3)")
    parser.add_argument("--skip-quiet-noise", action="store_true",
                        help="Skip the extra 6-hour quiet-period dataset")
    args = parser.parse_args()

    rules_to_run = ["A", "B", "C"] if (args.all and not args.rule) else ([args.rule] if args.rule else ["A", "B", "C"])
    cooldown_n = args.cooldown_windows

    print("=" * 76)
    print("  EARTHQUAKE GUARD -- TEMPORAL DETECTOR REPLAY")
    print(f"  Rules: {rules_to_run} | Stride: {STRIDE_S:.0f}s | Window: {WIN_LEN_S:.0f}s | Cooldown N: {cooldown_n}")
    print("=" * 76)
    print()

    # Load frozen model
    print(f"Loading frozen model from: {MODEL_FILE}")
    rf = joblib.load(MODEL_FILE)
    rf.n_jobs = 1
    train_head = pd.read_csv(TRAIN_FEAT_CSV, nrows=1)
    feat_cols = [c for c in train_head.columns if c not in METADATA_COLS and c not in DROPPED_FEATURES]
    print(f"Active feature count: {len(feat_cols)}")

    taup_model = TauPyModel(model="iasp91")
    fdsn_client = Client("EARTHSCOPE")
    sos_filter = _build_sos_filter(low=1.0, high=20.0, order=4, fs=FS)

    # 1. Load or fetch recordings
    print()
    print("[1] PREPARING CONTINUOUS RECORDINGS")
    print("-" * 76)
    recordings_map: Dict[str, Dict[str, Any]] = {}

    print("Loading 7 Earthquake Events:")
    for ev in EVENT_CATALOG:
        rec = load_or_fetch_recording(ev, fdsn_client, taup_model)
        recordings_map[ev["event_id"]] = rec

    noise_recordings_map: Dict[str, Dict[str, Any]] = {}
    if not args.skip_quiet_noise:
        print("\nLoading Extra Quiet Noise Recordings (6.0 hours total):")
        for qn in QUIET_NOISE_CATALOG:
            rec = load_or_fetch_recording(qn, fdsn_client, None)
            noise_recordings_map[qn["event_id"]] = rec

    # 2. Run Replay for each Rule
    print()
    print("[2] EXECUTING INCREMENTAL REPLAY BY RULE")
    print("-" * 76)

    all_summary_rows = []

    for rule_name in rules_to_run:
        print(f"\n>>> Running Replay for Rule {rule_name} (Cooldown N={cooldown_n}) <<<")
        t_rule_start = time.time()

        all_eq_records = []
        all_noise_records = []
        all_compute_times = []
        per_event_detectors = {}
        per_noise_detectors = {}

        # Replay 7 earthquake events
        print("  Replaying 7 earthquake events:")
        for ev in EVENT_CATALOG:
            ev_id = ev["event_id"]
            rec = recordings_map[ev_id]
            det = TemporalDetector(rule=rule_name, threshold=THRESHOLD, cooldown_windows=cooldown_n)
            per_event_detectors[ev_id] = det

            print(f"  [{ev_id}] {rec['meta']['net']}.{rec['meta']['sta']} (P at {rec['p_rel_s']:.1f}s):")
            eq_recs, comp_times = replay_single_stream(rec, det, rf, feat_cols, sos_filter, verbose=True)
            all_eq_records.extend(eq_recs)
            all_compute_times.extend(comp_times)

            delay_str = f"{det.detection_time - rec['p_rel_s']:+.1f}s" if det.detection_time is not None else "MISSED"
            print(f"    --> Triggered at {det.detection_time}s | Delay vs P: {delay_str} | Flips: {det.active_ended_flips}")

        # Replay quiet noise
        if not args.skip_quiet_noise:
            print("\n  Replaying extra quiet noise datasets (2h each):")
            for qn in QUIET_NOISE_CATALOG:
                qn_id = qn["event_id"]
                rec = noise_recordings_map[qn_id]
                det = TemporalDetector(rule=rule_name, threshold=THRESHOLD, cooldown_windows=cooldown_n)
                per_noise_detectors[qn_id] = det

                print(f"  [{qn_id}] {rec['meta']['net']}.{rec['meta']['sta']} (2.0 hours noise):")
                noise_recs, comp_times = replay_single_stream(rec, det, rf, feat_cols, sos_filter, verbose=False)
                all_noise_records.extend(noise_recs)
                all_compute_times.extend(comp_times)

                active_count = sum(1 for r in noise_recs if r["state"] == "EARTHQUAKE_ACTIVE")
                print(f"    --> Active False Alarm Windows: {active_count} | Merged Alarm Events: {det.total_detections}")

        total_runtime = time.time() - t_rule_start

        # Save predictions CSV for this rule
        pred_rule_df = pd.DataFrame(all_eq_records + all_noise_records)
        csv_path = OUT_DIR / f"predictions_rule_{rule_name}.csv"
        pred_rule_df.to_csv(csv_path, index=False)
        print(f"\n  Saved Rule {rule_name} predictions to: {csv_path.name}")

        # Compute aggregate metrics
        summary_entry = compute_metrics_for_rule(
            rule_name=rule_name,
            all_eq_records=all_eq_records,
            all_noise_records=all_noise_records,
            per_event_detectors=per_event_detectors,
            per_noise_detectors=per_noise_detectors,
            recordings_map=recordings_map,
            compute_times_ms=all_compute_times,
            total_runtime_s=total_runtime,
            cooldown_windows=cooldown_n,
        )
        all_summary_rows.append(summary_entry)

    # 3. Save Summary CSV & Print Comparison Table
    summary_df = pd.DataFrame(all_summary_rows)
    summary_path = OUT_DIR / "temporal_detection_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print()
    print("[3] COMPARATIVE TEMPORAL DETECTION SUMMARY")
    print("=" * 76)
    print(summary_df[[
        "rule", "events_detected", "median_detection_delay_s",
        "post_signal_active_rate_pct", "pre_p_active_windows", "pre_p_merged_false_alarms",
        "quiet_merged_false_alarms", "combined_fa_per_hour", "mean_compute_time_ms", "runtime_s"
    ]].to_string(index=False))
    print("=" * 76)

    # 4. Generate Comprehensive Report Text
    report_lines = []
    def R(text: str = "") -> None:
        report_lines.append(text)

    R("=" * 76)
    R("EARTHQUAKE GUARD -- TEMPORAL DETECTOR REPLAY REPORT")
    R(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    R(f"Configuration: Window=10.0s, Stride=5.0s, Frozen Model Threshold=0.50, Cooldown N={cooldown_n}")
    R("=" * 76)
    R()
    R("METHODOLOGY & OPERATIONAL CONSTRAINTS:")
    R("  - Frozen Model: backend/data/processed/models/random_forest.joblib (NO retraining).")
    R("  - Causal Ingestion: Simulated incremental arrival in 5 s steps via sliding ring buffer.")
    R("    Each window is preprocessed using ONLY samples available up to that window's end.")
    R("  - Rules Evaluated:")
    R("      Rule A: 2 consecutive windows with P(EQ) >= 0.50")
    R("      Rule B: 2 of the last 3 windows with P(EQ) >= 0.50")
    R("      Rule C: 3 consecutive windows with P(EQ) >= 0.50")
    R("  - Event-End Design Parameter:")
    R(f"      Exit to EVENT_ENDED requires {cooldown_n} consecutive windows below 0.50.")
    R("      This parameter is completely separate from the frozen classification threshold.")
    R("  - Datasets Evaluated:")
    R("      Set 1: 7 development earthquakes (M5.1-M7.1, ~0.79 hours pre-P noise).")
    R("      Set 2: Extra quiet-period broadband noise (6.0 hours from IU.COR, IU.TUC, IU.SSPA).")
    R()
    R("IMPORTANT SCIENTIFIC NOTES & LIMITATIONS:")
    R("  1. Overlap Caveat: With a 10s window and 5s stride, consecutive windows share 50% of")
    R("     their waveform samples. Consecutive detections are therefore NOT statistically")
    R("     independent evidence.")
    R("  2. Development Set Limitation: The 7 earthquake recordings constitute a development set,")
    R("     not an independent validation test. No claim of an 'optimal' or 'best' rule should")
    R("     be inferred from this sample.")
    R()
    R("EMPIRICAL COMPARISON TABLE:")
    R(summary_df.to_string(index=False))
    R()
    R("DETAILED FINDINGS:")
    for _, row in summary_df.iterrows():
        R(f"  Rule {row['rule']}:")
        R(f"    - Events Detected: {int(row['events_detected'])} / {int(row['events_evaluated'])} (Missed: {int(row['missed_events'])})")
        R(f"    - Median Detection Delay (from window end to P): {row['median_detection_delay_s']:+.2f} s (mean: {row['mean_detection_delay_s']:+.2f} s)")
        R(f"    - Post-P Active Window Rate: {row['post_signal_active_rate_pct']:.2f}%")
        R(f"    - Pre-P Noise False Alarms (0.79h): {int(row['pre_p_active_windows'])} active windows -> {int(row['pre_p_merged_false_alarms'])} merged alarm(s)")
        R(f"    - Quiet Noise False Alarms (6.00h): {int(row['quiet_active_windows'])} active windows -> {int(row['quiet_merged_false_alarms'])} merged alarm(s)")
        R(f"    - Combined False Alarm Rate: {row['combined_fa_per_hour']:.3f} false alarms/hour ({int(row['combined_merged_false_alarms'])} alarms across {row['combined_noise_hours']:.2f}h)")
        R(f"    - Compute Time per Window: mean={row['mean_compute_time_ms']:.2f} ms, median={row['median_compute_time_ms']:.2f} ms, max={row['max_compute_time_ms']:.2f} ms")
        R(f"    - Total Replay Runtime: {row['runtime_s']:.2f} s")
        R()

    report_path = OUT_DIR / "temporal_detection_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"\nReport written to: {report_path}")
    print("Execution complete.")


if __name__ == "__main__":
    main()
