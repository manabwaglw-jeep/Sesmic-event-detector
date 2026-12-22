"""
multi_event_continuous_evaluation.py
====================================
Cross-event continuous 3-component evaluation of the trained Random Forest model.

Evaluates generalization across 7 distinct, independent earthquake events
recorded at multiple broadband stations of the Global Seismograph Network (GSN).

Methodology & Operational Rules:
- Model: backend/data/processed/models/random_forest.joblib (loaded as-is, NO retraining).
- Threshold: Fixed at P(EQ) >= 0.50 (NO tuning).
- Feature pipeline: Same 41 features, same 10-second non-overlapping windows.
- Preprocessing per window: Demean, 5% cosine taper, 1.0–20.0 Hz zero-phase 4th-order Butterworth bandpass.
- Channel handling: Real 3-component data rotated from orthogonal components (BH1, BH2, BHZ)
  to geographic coordinates (BHE, BHN, BHZ) using station inventory azimuth/dip.
- Resampling: Polyphase resampled from 40.0 Hz to 100.0 Hz to match INSTANCE model training specs.
- Independent Ground-Truth: Earthquake origins from USGS ComCat; theoretical P and S arrivals
  calculated using TauP (IASP91 model) and great-circle distances.

Outputs:
    backend/data/processed/multi_event_continuous/
        multi_event_summary.csv
        multi_event_report.txt
        predictions_<event_id>.csv  (for each event)
        multi_event_probability_timelines.png
        multi_event_operational_metrics.png
"""

import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import locations2degrees, gps2dist_azimuth
from obspy.taup import TauPyModel

# ---------------------------------------------------------------------------
# Setup paths & imports
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from app.ml.instance_features import (
    preprocess_component,
    _time_features,
    _freq_features,
    _vector_magnitude_features,
    _build_sos_filter,
)

MODEL_FILE = BACKEND_DIR / "data" / "processed" / "models" / "random_forest.joblib"
TRAIN_FEAT_CSV = BACKEND_DIR / "data" / "processed" / "instance_features" / "train_features.csv"
OUT_DIR = BACKEND_DIR / "data" / "processed" / "multi_event_continuous"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METADATA_COLS = [
    "trace_name", "source_id", "station_network_code", "station_code",
    "station_location_code", "station_channels",
    "station_latitude_deg", "station_longitude_deg", "station_elevation_m",
    "trace_start_time", "label", "split",
]
DROPPED_FEATURES = ["E_rms", "N_rms", "Z_rms"]

# ---------------------------------------------------------------------------
# Event catalog: 7 diverse earthquakes with continuous 3C broadband data
# ---------------------------------------------------------------------------
EVENT_CATALOG = [
    {
        "event_id": "ridgecrest_2019_m64",
        "event_name": "2019 M6.4 Ridgecrest Foreshock, CA",
        "origin_utc": "2019-07-04T17:33:49.00",
        "eq_lat": 35.705, "eq_lon": -117.504, "depth_km": 10.5, "mag": 6.4, "mag_type": "Mw",
        "net": "IU", "sta": "TUC", "loc": "00", "cha": "BH?",
        "station_name": "Tucson, Arizona, USA",
        "start_utc": "2019-07-04T17:28:00.00",
        "end_utc": "2019-07-04T17:43:00.00",  # 15 min = 90 windows
    },
    {
        "event_id": "anchorage_2018_m71",
        "event_name": "2018 M7.1 Anchorage Earthquake, AK",
        "origin_utc": "2018-11-30T17:29:29.00",
        "eq_lat": 61.346, "eq_lon": -149.955, "depth_km": 46.7, "mag": 7.1, "mag_type": "Mw",
        "net": "IU", "sta": "COLA", "loc": "00", "cha": "BH?",
        "station_name": "College Outpost, Fairbanks, AK, USA",
        "start_utc": "2018-11-30T17:24:00.00",
        "end_utc": "2018-11-30T17:39:00.00",  # 15 min = 90 windows
    },
    {
        "event_id": "magna_2020_m57",
        "event_name": "2020 M5.7 Magna, Utah",
        "origin_utc": "2020-03-18T13:09:31.00",
        "eq_lat": 40.751, "eq_lon": -112.078, "depth_km": 11.9, "mag": 5.7, "mag_type": "Mw",
        "net": "IU", "sta": "RSSD", "loc": "00", "cha": "BH?",
        "station_name": "Black Hills, South Dakota, USA",
        "start_utc": "2020-03-18T13:04:00.00",
        "end_utc": "2020-03-18T13:19:00.00",  # 15 min = 90 windows
    },
    {
        "event_id": "stanley_2020_m65",
        "event_name": "2020 M6.5 Stanley, Idaho",
        "origin_utc": "2020-03-31T23:52:31.00",
        "eq_lat": 44.465, "eq_lon": -115.118, "depth_km": 10.0, "mag": 6.5, "mag_type": "Mw",
        "net": "IU", "sta": "RSSD", "loc": "00", "cha": "BH?",
        "station_name": "Black Hills, South Dakota, USA",
        "start_utc": "2020-03-31T23:47:00.00",
        "end_utc": "2020-04-01T00:02:00.00",  # 15 min = 90 windows
    },
    {
        "event_id": "sparta_2020_m51",
        "event_name": "2020 M5.1 Sparta, North Carolina",
        "origin_utc": "2020-08-09T12:07:37.00",
        "eq_lat": 36.476, "eq_lon": -81.106, "depth_km": 7.6, "mag": 5.1, "mag_type": "Mw",
        "net": "IU", "sta": "WCI", "loc": "00", "cha": "BH?",
        "station_name": "Wyandotte Cave, Indiana, USA",
        "start_utc": "2020-08-09T12:02:00.00",
        "end_utc": "2020-08-09T12:17:00.00",  # 15 min = 90 windows
    },
    {
        "event_id": "mineral_2011_m58",
        "event_name": "2011 M5.8 Mineral, Virginia",
        "origin_utc": "2011-08-23T17:51:04.00",
        "eq_lat": 37.936, "eq_lon": -77.933, "depth_km": 6.0, "mag": 5.8, "mag_type": "Mw",
        "net": "IU", "sta": "SSPA", "loc": "00", "cha": "BH?",
        "station_name": "Standing Stone, Pennsylvania, USA",
        "start_utc": "2011-08-23T17:46:00.00",
        "end_utc": "2011-08-23T18:01:00.00",  # 15 min = 90 windows
    },
    {
        "event_id": "napa_2014_m60",
        "event_name": "2014 M6.0 South Napa, California",
        "origin_utc": "2014-08-24T10:20:44.00",
        "eq_lat": 38.215, "eq_lon": -122.312, "depth_km": 11.1, "mag": 6.0, "mag_type": "Mw",
        "net": "IU", "sta": "COR", "loc": "00", "cha": "BH?",
        "station_name": "Corvallis, Oregon, USA",
        "start_utc": "2014-08-24T10:15:00.00",
        "end_utc": "2014-08-24T10:30:00.00",  # 15 min = 90 windows
    },
]

lines: list[str] = []

def R(text: str = "") -> None:
    print(text)
    lines.append(text)

def sep(char: str = "-", w: int = 70) -> None:
    R(char * w)


def process_event(ev_meta, rf, feat_cols, taup_model, fdsn_client, sos_filter):
    ev_id = ev_meta["event_id"]
    ev_name = ev_meta["event_name"]
    net = ev_meta["net"]
    sta = ev_meta["sta"]
    loc = ev_meta["loc"]
    cha = ev_meta["cha"]
    t0 = UTCDateTime(ev_meta["start_utc"])
    t1 = UTCDateTime(ev_meta["end_utc"])
    origin_t = UTCDateTime(ev_meta["origin_utc"])
    target_fs = 100.0
    win_len_s = 10.0
    win_samples = int(win_len_s * target_fs)

    R(f"\nProcessing [{ev_id}] — {ev_name} ({net}.{sta})")
    
    # 1. Download
    st_raw = fdsn_client.get_waveforms(net, sta, loc, cha, t0, t1)
    inv = fdsn_client.get_stations(
        network=net, station=sta, location=loc, channel=cha, level="channel", starttime=t0
    )
    sta_obj = inv[0][0]

    # Calculate theoretical arrivals via TauP
    dist_deg = locations2degrees(ev_meta["eq_lat"], ev_meta["eq_lon"], sta_obj.latitude, sta_obj.longitude)
    dist_m, az, baz = gps2dist_azimuth(ev_meta["eq_lat"], ev_meta["eq_lon"], sta_obj.latitude, sta_obj.longitude)
    dist_km = dist_m / 1000.0

    arr_p = taup_model.get_travel_times(source_depth_in_km=ev_meta["depth_km"], distance_in_degree=dist_deg, phase_list=["P", "p", "Pn"])
    arr_s = taup_model.get_travel_times(source_depth_in_km=ev_meta["depth_km"], distance_in_degree=dist_deg, phase_list=["S", "s", "Sn"])
    p_travel_s = arr_p[0].time if arr_p else None
    s_travel_s = arr_s[0].time if arr_s else None

    # Theoretical arrival times relative to recording start t0
    p_abs_utc = origin_t + p_travel_s
    s_abs_utc = origin_t + s_travel_s
    p_rel_s = float(p_abs_utc - t0)
    s_rel_s = float(s_abs_utc - t0)

    # 2. Rotate to ZNE
    st_rot = st_raw.copy()
    st_rot.rotate(method="->ZNE", inventory=inv)

    tr_e = st_rot.select(channel="*E")[0]
    tr_n = st_rot.select(channel="*N")[0]
    tr_z = st_rot.select(channel="*Z")[0]

    # Check temporal overlap
    sync_ok = (tr_e.stats.starttime == tr_n.stats.starttime == tr_z.stats.starttime)
    R(f"  Station Coordinates: lat={sta_obj.latitude:.3f}, lon={sta_obj.longitude:.3f} | Dist: {dist_km:.1f} km")
    R(f"  Theoretical P: +{p_rel_s:.2f} s from start ({p_abs_utc.isoformat()}) | S: +{s_rel_s:.2f} s")
    R(f"  Pre-event noise window: 0.0 s to {p_rel_s:.1f} s (~{p_rel_s/60:.1f} min)")

    # 3. Resample to 100 Hz
    tr_e_100 = tr_e.copy().resample(target_fs)
    tr_n_100 = tr_n.copy().resample(target_fs)
    tr_z_100 = tr_z.copy().resample(target_fs)

    data_e = tr_e_100.data.astype(np.float64)
    data_n = tr_n_100.data.astype(np.float64)
    data_z = tr_z_100.data.astype(np.float64)

    min_len = min(len(data_e), len(data_n), len(data_z))
    data_e = data_e[:min_len]
    data_n = data_n[:min_len]
    data_z = data_z[:min_len]

    n_windows = min_len // win_samples
    window_records = []

    for w_idx in range(n_windows):
        start_sec = w_idx * win_len_s
        end_sec = (w_idx + 1) * win_len_s
        w_start_utc = t0 + start_sec
        w_end_utc = t0 + end_sec

        w_e = preprocess_component(data_e[w_idx * win_samples : (w_idx + 1) * win_samples], sos=sos_filter)
        w_n = preprocess_component(data_n[w_idx * win_samples : (w_idx + 1) * win_samples], sos=sos_filter)
        w_z = preprocess_component(data_z[w_idx * win_samples : (w_idx + 1) * win_samples], sos=sos_filter)

        tf_e, ff_e = _time_features(w_e), _freq_features(w_e, fs=target_fs)
        tf_n, ff_n = _time_features(w_n), _freq_features(w_n, fs=target_fs)
        tf_z, ff_z = _time_features(w_z), _freq_features(w_z, fs=target_fs)
        vm = _vector_magnitude_features(w_e, w_n, w_z)

        feats_dict = {}
        for comp, tf, ff in [("E", tf_e, ff_e), ("N", tf_n, ff_n), ("Z", tf_z, ff_z)]:
            for k, v in tf.items():
                if k != "rms":
                    feats_dict[f"{comp}_{k}"] = v
            for k, v in ff.items():
                feats_dict[f"{comp}_{k}"] = v
        feats_dict.update(vm)

        f_vec = [feats_dict[f] for f in feat_cols]
        probs = rf.predict_proba([f_vec])[0]
        prob_eq = float(probs[1])
        pred_label = int(prob_eq >= 0.5)

        is_pre_p = (end_sec < p_rel_s)
        is_post_p = (start_sec >= p_rel_s)
        overlaps_p = (start_sec <= p_rel_s <= end_sec)

        rec = {
            "event_id": ev_id,
            "station": f"{net}.{sta}.{loc}",
            "window_idx": w_idx,
            "window_start_s": start_sec,
            "window_end_s": end_sec,
            "window_start_utc": w_start_utc.isoformat(),
            "window_end_utc": w_end_utc.isoformat(),
            "probability_EQ": round(prob_eq, 4),
            "predicted_label": pred_label,
            "reference_regime": "KNOWN_NOISE" if is_pre_p else ("TRANSITION_P" if overlaps_p else "POST_P_EARTHQUAKE"),
            "overlaps_p": overlaps_p,
            "E_crest_factor": round(feats_dict["E_crest_factor"], 4),
            "N_crest_factor": round(feats_dict["N_crest_factor"], 4),
            "Z_crest_factor": round(feats_dict["Z_crest_factor"], 4),
            "vm_peak_to_peak": round(feats_dict["vm_peak_to_peak"], 2),
        }
        window_records.append(rec)

    win_df = pd.DataFrame(window_records)
    win_df.to_csv(OUT_DIR / f"predictions_{ev_id}.csv", index=False)

    # Calculate operational metrics
    pre_p_df = win_df[win_df["reference_regime"] == "KNOWN_NOISE"]
    post_p_df = win_df[win_df["reference_regime"].isin(["TRANSITION_P", "POST_P_EARTHQUAKE"])]

    n_pre = len(pre_p_df)
    n_post = len(post_p_df)
    false_alarms = int((pre_p_df["predicted_label"] == 1).sum())
    fa_rate = (false_alarms / n_pre * 100.0) if n_pre > 0 else 0.0

    post_dets = int((post_p_df["predicted_label"] == 1).sum())
    post_missed = n_post - post_dets
    post_det_rate = (post_dets / n_post * 100.0) if n_post > 0 else 0.0
    eq_detected = (post_dets > 0)
    max_prob = win_df["probability_EQ"].max()

    # First detection after P arrival
    first_det_delay_s = None
    post_det_windows = post_p_df[post_p_df["predicted_label"] == 1]
    if len(post_det_windows) > 0:
        first_det_row = post_det_windows.iloc[0]
        first_det_delay_s = round(float(first_det_row["window_start_s"] - p_rel_s), 2)

    # Sustained detection duration
    is_det = (post_p_df["predicted_label"] == 1).values
    max_run = 0
    cur_run = 0
    for d in is_det:
        if d:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    sustained_duration_s = max_run * win_len_s

    R(f"  Pre-P Noise Windows: {n_pre} -> False Alarms: {false_alarms} ({fa_rate:.1f}%)")
    R(f"  Post-P Signal Windows: {n_post} -> Detections: {post_dets} ({post_det_rate:.1f}%), Missed: {post_missed}")
    R(f"  Detection Delay: {first_det_delay_s:+.1f} s | Max P(EQ): {max_prob:.4f} | Sustained: {sustained_duration_s:.0f} s")

    summary_entry = {
        "event_id": ev_id,
        "event_name": ev_name,
        "station": f"{net}.{sta}.{loc}",
        "station_name": ev_meta["station_name"],
        "magnitude": ev_meta["mag"],
        "magnitude_type": ev_meta["mag_type"],
        "depth_km": ev_meta["depth_km"],
        "distance_km": round(dist_km, 1),
        "total_windows": n_windows,
        "pre_p_windows": n_pre,
        "post_p_windows": n_post,
        "pre_p_false_alarms": false_alarms,
        "pre_p_false_alarm_rate_pct": round(fa_rate, 2),
        "earthquake_detected": eq_detected,
        "detection_delay_s": first_det_delay_s,
        "max_prob_eq": round(max_prob, 4),
        "missed_post_arrival_windows": post_missed,
        "post_arrival_detection_rate_pct": round(post_det_rate, 2),
        "sustained_detection_duration_s": sustained_duration_s,
        "theoretical_p_rel_s": round(p_rel_s, 2),
        "theoretical_s_rel_s": round(s_rel_s, 2),
    }

    return summary_entry, win_df, (p_rel_s, s_rel_s)


def main():
    R("=" * 70)
    R("  EARTHQUAKE GUARD — MULTI-EVENT CONTINUOUS EVALUATION")
    R("  Evaluating Trained Random Forest across 7 Independent Earthquakes")
    R("=" * 70)
    R()

    # Load model
    R(f"Loading trained Random Forest from: {MODEL_FILE}")
    rf = joblib.load(MODEL_FILE)
    train_head = pd.read_csv(TRAIN_FEAT_CSV, nrows=1)
    feat_cols = [c for c in train_head.columns if c not in METADATA_COLS and c not in DROPPED_FEATURES]
    R(f"Active feature count: {len(feat_cols)}")

    taup_model = TauPyModel(model="iasp91")
    fdsn_client = Client("EARTHSCOPE")
    sos_filter = _build_sos_filter(low=1.0, high=20.0, order=4, fs=100.0)

    summary_list = []
    all_win_dfs = {}
    arrival_times = {}

    for ev_meta in EVENT_CATALOG:
        entry, win_df, arr_tuple = process_event(ev_meta, rf, feat_cols, taup_model, fdsn_client, sos_filter)
        summary_list.append(entry)
        all_win_dfs[ev_meta["event_id"]] = win_df
        arrival_times[ev_meta["event_id"]] = arr_tuple

    summary_df = pd.DataFrame(summary_list)
    summary_csv_path = OUT_DIR / "multi_event_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    R(f"\nSaved event summary to: {summary_csv_path.name}")

    # -----------------------------------------------------------------------
    # Aggregate Operational Metrics
    # -----------------------------------------------------------------------
    R()
    R("[AGGREGATE OPERATIONAL METRICS]")
    sep("=", 70)

    total_events = len(summary_df)
    events_detected = int(summary_df["earthquake_detected"].sum())
    event_detection_rate = (events_detected / total_events) * 100.0
    missed_events = total_events - events_detected

    total_pre_p_windows = int(summary_df["pre_p_windows"].sum())
    total_pre_p_seconds = total_pre_p_windows * 10.0
    total_pre_p_hours = total_pre_p_seconds / 3600.0
    total_false_alarms = int(summary_df["pre_p_false_alarms"].sum())
    fa_per_hour = (total_false_alarms / total_pre_p_hours) if total_pre_p_hours > 0 else 0.0

    valid_delays = summary_df["detection_delay_s"].dropna().values
    median_delay = float(np.median(valid_delays)) if len(valid_delays) > 0 else None
    mean_delay = float(np.mean(valid_delays)) if len(valid_delays) > 0 else None

    total_post_windows = int(summary_df["post_p_windows"].sum())
    total_post_detections = int(total_post_windows - summary_df["missed_post_arrival_windows"].sum())
    overall_post_det_rate = (total_post_detections / total_post_windows) * 100.0

    R(f"  Total Independent Events Evaluated : {total_events}")
    R(f"  Events Successfully Detected       : {events_detected} / {total_events} ({event_detection_rate:.1f}%)")
    R(f"  Missed Events                      : {missed_events}")
    R(f"  Total Pre-Event Noise Analyzed     : {total_pre_p_hours:.2f} hours ({total_pre_p_windows} windows)")
    R(f"  Total Pre-Event False Alarms       : {total_false_alarms}")
    R(f"  False Alarm Rate                   : {fa_per_hour:.2f} false alarms per pre-event hour ({total_false_alarms / total_pre_p_windows * 100:.2f}%)")
    R(f"  Median Detection Delay after P     : {median_delay:+.1f} seconds (mean: {mean_delay:+.1f} s)")
    R(f"  Overall Post-P Window Detection Rate: {overall_post_det_rate:.1f}% ({total_post_detections} / {total_post_windows} windows)")
    R("=" * 70)

    # -----------------------------------------------------------------------
    # Multi-Event Probability Timeline Plot
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(len(EVENT_CATALOG), 1, figsize=(14, 2.5 * len(EVENT_CATALOG)), sharex=False)
    fig.suptitle("Multi-Event Continuous 3-Component Evaluation — P(EQ) Timeline\n(Trained Random Forest, Threshold=0.50, Zero Retraining)", fontsize=13, fontweight="bold", y=0.995)

    for i, ev_meta in enumerate(EVENT_CATALOG):
        ax = axes[i]
        ev_id = ev_meta["event_id"]
        win_df = all_win_dfs[ev_id]
        p_s, s_s = arrival_times[ev_id]

        times_mid = (win_df["window_start_s"] + win_df["window_end_s"]) / 2.0
        prob_vals = win_df["probability_EQ"].values

        # Highlight noise vs signal regimes
        ax.axvspan(0, p_s, color="#1f77b4", alpha=0.08, label="Known Noise" if i == 0 else "")
        ax.axvspan(p_s, win_df["window_end_s"].max(), color="#d62728", alpha=0.08, label="Earthquake Regime" if i == 0 else "")

        # P(EQ) plot
        ax.plot(times_mid, prob_vals, color="#222222", lw=1.2, marker="o", markersize=3)
        ax.axhline(0.5, color="black", ls=":", lw=1.0)
        ax.axvline(p_s, color="#d62728", ls="--", lw=1.5, label="P-wave" if i == 0 else "")
        if s_s is not None:
            ax.axvline(s_s, color="#9467bd", ls="--", lw=1.2, label="S-wave" if i == 0 else "")

        # Mark detections
        high = win_df[win_df["predicted_label"] == 1]
        ax.scatter((high["window_start_s"] + high["window_end_s"]) / 2.0, high["probability_EQ"], color="#d62728", s=25, zorder=5)

        s_entry = summary_df[summary_df["event_id"] == ev_id].iloc[0]
        title_str = f"[{ev_meta['sta']}] {ev_meta['event_name']} | M{ev_meta['mag']} @ {s_entry['distance_km']} km | Delay: {s_entry['detection_delay_s']}s | Post-P Det: {s_entry['post_arrival_detection_rate_pct']:.0f}%"
        ax.set_title(title_str, fontsize=9.5, fontweight="bold", loc="left")
        ax.set_ylabel("P(EQ)", fontsize=9)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)
        if i == len(EVENT_CATALOG) - 1:
            ax.set_xlabel("Elapsed Time from Start (seconds)", fontsize=10)
        if i == 0:
            ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    timelines_path = OUT_DIR / "multi_event_probability_timelines.png"
    plt.savefig(timelines_path, dpi=150)
    plt.close()
    R(f"\nSaved multi-event timelines to: {timelines_path.name}")

    # Summary bar plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(summary_df))
    sta_labels = [f"{r['station'].split('.')[1]}\n(M{r['magnitude']})" for _, r in summary_df.iterrows()]

    # Left: Detection rate in signal vs false alarms in noise
    ax1.bar(x - 0.2, summary_df["post_arrival_detection_rate_pct"], width=0.4, color="#d62728", label="Post-P Detection Rate (%)", edgecolor="k", lw=0.5)
    ax1.bar(x + 0.2, summary_df["pre_p_false_alarm_rate_pct"], width=0.4, color="#1f77b4", label="Pre-P False Alarm Rate (%)", edgecolor="k", lw=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sta_labels, fontsize=8.5)
    ax1.set_ylabel("Percentage (%)", fontsize=10)
    ax1.set_title("Detection Rate vs False Alarm Rate per Event", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Right: Detection delay relative to P arrival
    delays = summary_df["detection_delay_s"].values
    ax2.bar(x, delays, width=0.5, color="#ff7f0e", edgecolor="k", lw=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(sta_labels, fontsize=8.5)
    ax2.set_ylabel("Delay (seconds)", fontsize=10)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_title("Detection Delay relative to Theoretical P Arrival", fontsize=11, fontweight="bold")
    for i, d in enumerate(delays):
        ax2.text(i, d + (1 if d >= 0 else -3), f"{d:+.1f}s", ha="center", fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    metrics_plot_path = OUT_DIR / "multi_event_operational_metrics.png"
    plt.savefig(metrics_plot_path, dpi=150)
    plt.close()
    R(f"Saved operational metrics plot to: {metrics_plot_path.name}")

    # -----------------------------------------------------------------------
    # Comprehensive Report Text
    # -----------------------------------------------------------------------
    R()
    R("[REPRODUCIBILITY & DATA PROVENANCE CATALOG]")
    sep("-", 70)
    for ev in EVENT_CATALOG:
        s = summary_df[summary_df["event_id"] == ev["event_id"]].iloc[0]
        R(f"  • {ev['event_name']}")
        R(f"    - Event ID: {ev['event_id']}")
        R(f"    - Origin: {ev['origin_utc']} UTC | Lat: {ev['eq_lat']} | Lon: {ev['eq_lon']} | Depth: {ev['depth_km']} km | Mag: {ev['mag']} {ev['mag_type']}")
        R(f"    - Station: {ev['net']}.{ev['sta']}.{ev['loc']} ({ev['station_name']}) | Epicentral Dist: {s['distance_km']} km")
        R(f"    - Waveform Window: {ev['start_utc']} to {ev['end_utc']} (EarthScope/IRIS FDSN Client)")
        R(f"    - P-wave Delay: {s['detection_delay_s']} s | Pre-P False Alarms: {s['pre_p_false_alarms']} | Post-P Det Rate: {s['post_arrival_detection_rate_pct']:.1f}%")
        R()

    # Save report
    report_file = OUT_DIR / "multi_event_report.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    R(f"Comprehensive report saved to: {report_file}")


if __name__ == "__main__":
    main()
