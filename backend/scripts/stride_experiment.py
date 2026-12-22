"""
stride_experiment.py
====================
Sliding-window stride experiment for continuous 3-component seismic inference.

Evaluates the frozen Random Forest with 10-second analysis windows at different
stride (hop) sizes: 10 s (non-overlapping baseline), 5 s, 2 s, and 1 s.

Reuses the same:
  - Frozen model: backend/data/processed/models/random_forest.joblib (NO retraining)
  - Threshold: P(EQ) >= 0.50 (NO tuning)
  - 41 features, same preprocessing (demean, 5% taper, 1–20 Hz bandpass)
  - 7 earthquake events from multi_event_continuous_evaluation.py
  - BH1/BH2/BHZ → ZNE rotation, 40 → 100 Hz resampling
  - TauP (IASP91) theoretical P/S arrivals

Usage:
    python backend/scripts/stride_experiment.py --stride 10
    python backend/scripts/stride_experiment.py --stride 5
    python backend/scripts/stride_experiment.py --stride 2
    python backend/scripts/stride_experiment.py --stride 1
    python backend/scripts/stride_experiment.py --all

Outputs:
    backend/data/processed/stride_experiment/
        predictions_stride_{N}s.csv        (one per stride)
        stride_experiment_summary.csv      (one row per stride)
"""

import argparse
import sys
import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import locations2degrees, gps2dist_azimuth
from obspy.taup import TauPyModel

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent.parent  # backend/scripts/ -> backend/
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
OUT_DIR = BACKEND_DIR / "data" / "processed" / "stride_experiment"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METADATA_COLS = [
    "trace_name", "source_id", "station_network_code", "station_code",
    "station_location_code", "station_channels",
    "station_latitude_deg", "station_longitude_deg", "station_elevation_m",
    "trace_start_time", "label", "split",
]
DROPPED_FEATURES = ["E_rms", "N_rms", "Z_rms"]

FS = 100.0
WIN_LEN_S = 10.0
WIN_SAMPLES = int(WIN_LEN_S * FS)
THRESHOLD = 0.5
VALID_STRIDES = [10, 5, 2, 1]

# ---------------------------------------------------------------------------
# Event catalog — identical to multi_event_continuous_evaluation.py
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

# ---------------------------------------------------------------------------
# Sanity-check baseline from the existing multi-event evaluation (stride=10)
# ---------------------------------------------------------------------------
BASELINE_STRIDE10 = {
    "total_windows": 630,
    "events_detected": 7,
    "post_p_detections": 339,
    "post_p_windows": 344,
    "pre_p_false_alarms": 1,
}


def extract_features_for_window(data_e, data_n, data_z, start_sample, end_sample, sos_filter):
    """Extract 41 features for one window — reused from window_alignment_experiment.py."""
    w_e = preprocess_component(data_e[start_sample:end_sample], sos=sos_filter)
    w_n = preprocess_component(data_n[start_sample:end_sample], sos=sos_filter)
    w_z = preprocess_component(data_z[start_sample:end_sample], sos=sos_filter)

    tf_e, ff_e = _time_features(w_e), _freq_features(w_e, fs=FS)
    tf_n, ff_n = _time_features(w_n), _freq_features(w_n, fs=FS)
    tf_z, ff_z = _time_features(w_z), _freq_features(w_z, fs=FS)
    vm = _vector_magnitude_features(w_e, w_n, w_z)

    feats = {}
    for comp, tf, ff in [("E", tf_e, ff_e), ("N", tf_n, ff_n), ("Z", tf_z, ff_z)]:
        for k, v in tf.items():
            if k != "rms":
                feats[f"{comp}_{k}"] = v
        for k, v in ff.items():
            feats[f"{comp}_{k}"] = v
    feats.update(vm)
    return feats


def download_and_prepare_events(fdsn_client, taup_model):
    """Download all 7 events, rotate to ZNE, resample to 100 Hz, compute P/S arrivals.

    Reuses the data-loading pattern from multi_event_continuous_evaluation.py and
    window_alignment_experiment.py.
    """
    cached = []
    for ev in EVENT_CATALOG:
        ev_id = ev["event_id"]
        t0 = UTCDateTime(ev["start_utc"])
        t1 = UTCDateTime(ev["end_utc"])
        origin_t = UTCDateTime(ev["origin_utc"])

        print(f"  Downloading [{ev_id}] {ev['net']}.{ev['sta']} ...", end=" ", flush=True)

        st = fdsn_client.get_waveforms(ev["net"], ev["sta"], ev["loc"], ev["cha"], t0, t1)
        inv = fdsn_client.get_stations(
            network=ev["net"], station=ev["sta"], location=ev["loc"],
            channel=ev["cha"], level="channel", starttime=t0,
        )
        sta_obj = inv[0][0]

        # Theoretical arrivals via TauP
        dist_deg = locations2degrees(ev["eq_lat"], ev["eq_lon"], sta_obj.latitude, sta_obj.longitude)
        dist_m, _, _ = gps2dist_azimuth(ev["eq_lat"], ev["eq_lon"], sta_obj.latitude, sta_obj.longitude)
        dist_km = dist_m / 1000.0

        arr_p = taup_model.get_travel_times(
            source_depth_in_km=ev["depth_km"], distance_in_degree=dist_deg, phase_list=["P", "p", "Pn"]
        )
        arr_s = taup_model.get_travel_times(
            source_depth_in_km=ev["depth_km"], distance_in_degree=dist_deg, phase_list=["S", "s", "Sn"]
        )
        p_travel = arr_p[0].time if arr_p else None
        s_travel = arr_s[0].time if arr_s else None
        p_rel_s = float((origin_t + p_travel) - t0)
        s_rel_s = float((origin_t + s_travel) - t0) if s_travel else None

        # Rotate BH1/BH2/BHZ → ZNE and resample to 100 Hz
        st.rotate(method="->ZNE", inventory=inv)
        tr_e = st.select(channel="*E")[0].resample(FS)
        tr_n = st.select(channel="*N")[0].resample(FS)
        tr_z = st.select(channel="*Z")[0].resample(FS)

        data_e = tr_e.data.astype(np.float64)
        data_n = tr_n.data.astype(np.float64)
        data_z = tr_z.data.astype(np.float64)
        min_len = min(len(data_e), len(data_n), len(data_z))

        cached.append({
            "ev_meta": ev,
            "data_e": data_e[:min_len],
            "data_n": data_n[:min_len],
            "data_z": data_z[:min_len],
            "min_len": min_len,
            "dist_km": dist_km,
            "p_rel_s": p_rel_s,
            "s_rel_s": s_rel_s,
        })
        print(f"OK (dist={dist_km:.1f} km, P={p_rel_s:.2f}s, samples={min_len})")

    return cached


def classify_window_category(window_start, window_end, p_rel_s):
    """Assign a category to each window relative to the P arrival.

    - pre_P:      window_end <= P time (entire window is before P)
    - contains_P: window straddles the P arrival
    - post_P:     window_start >= P time (entire window is after P)
    """
    if window_end < p_rel_s:
        return "pre_P"
    elif window_start >= p_rel_s:
        return "post_P"
    else:
        return "contains_P"


def merge_consecutive_flags(labels):
    """Count the number of contiguous groups of True values (for false-alarm event counting)."""
    n_events = 0
    in_event = False
    for v in labels:
        if v and not in_event:
            n_events += 1
            in_event = True
        elif not v:
            in_event = False
    return n_events


def run_stride(stride_s, cached_events, rf, feat_cols, sos_filter):
    """Run the frozen model over all 7 events with a given stride. Return (predictions_df, summary_dict)."""
    stride_samples = int(stride_s * FS)
    t_start = time.time()

    all_records = []

    per_event_stats = []

    for item in cached_events:
        ev = item["ev_meta"]
        ev_id = ev["event_id"]
        p_rel_s = item["p_rel_s"]
        data_e = item["data_e"]
        data_n = item["data_n"]
        data_z = item["data_z"]
        min_len = item["min_len"]

        # Build all windows for this event with the given stride
        f_vecs = []
        window_spans = []

        start_sample = 0
        while start_sample + WIN_SAMPLES <= min_len:
            end_sample = start_sample + WIN_SAMPLES
            s_sec = start_sample / FS
            e_sec = end_sample / FS

            f_d = extract_features_for_window(data_e, data_n, data_z, start_sample, end_sample, sos_filter)
            f_vecs.append([f_d[f] for f in feat_cols])
            window_spans.append((s_sec, e_sec))
            start_sample += stride_samples

        if len(f_vecs) == 0:
            continue

        # Batch predict for this event
        probs = rf.predict_proba(f_vecs)[:, 1]
        preds = (probs >= THRESHOLD).astype(int)

        # Build per-window records
        pre_p_flags = []  # for false-alarm event merging
        n_pre_p = 0
        n_pre_p_fa = 0
        n_post_p = 0
        n_post_p_det = 0
        n_contains_p = 0
        contains_p_detected = False
        first_det_delay = None
        eq_detected = False

        for w_idx, ((s_sec, e_sec), prob, pred) in enumerate(zip(window_spans, probs, preds)):
            cat = classify_window_category(s_sec, e_sec, p_rel_s)

            rec = {
                "event": ev_id,
                "station": f"{ev['net']}.{ev['sta']}.{ev['loc']}",
                "window_start": round(s_sec, 2),
                "window_end": round(e_sec, 2),
                "probability": round(float(prob), 4),
                "predicted_label": int(pred),
                "category": cat,
            }
            all_records.append(rec)

            if cat == "pre_P":
                n_pre_p += 1
                is_fa = bool(pred == 1)
                pre_p_flags.append(is_fa)
                if is_fa:
                    n_pre_p_fa += 1
            elif cat == "post_P":
                n_post_p += 1
                if pred == 1:
                    n_post_p_det += 1
                    eq_detected = True
                    if first_det_delay is None:
                        # Delay from window END to P (user request: "median detection delay
                        # measured from window END to P"). But window end > P for post_P windows.
                        # We measure from P to the end of the first detected post-P window.
                        # Actually re-reading: "median detection delay measured from window END to P"
                        # means: window_end - p_rel_s for the first detected window.
                        # But in previous experiments, delay was: window_start - p_rel_s.
                        # The user explicitly says "from window END to P", so: p_rel_s - window_end.
                        # Since for post_P, window_end > p_rel_s, this is negative. That would be
                        # confusing. Let me re-read the request more carefully.
                        #
                        # "median detection delay measured from window END to P"
                        # This means: how far is the end of the first detected window from the P time.
                        # For the first post-P detected window: window_end - p_rel_s gives positive.
                        # But the first detection could be the contains_P window whose end > P.
                        #
                        # To keep consistent: detection delay = first_detected_window_end - p_rel_s.
                        first_det_delay = round(e_sec - p_rel_s, 2)
            elif cat == "contains_P":
                n_contains_p += 1
                if pred == 1:
                    contains_p_detected = True
                    eq_detected = True
                    if first_det_delay is None:
                        first_det_delay = round(e_sec - p_rel_s, 2)

        per_event_stats.append({
            "event_id": ev_id,
            "p_rel_s": p_rel_s,
            "n_pre_p": n_pre_p,
            "n_pre_p_fa": n_pre_p_fa,
            "n_pre_p_fa_events": merge_consecutive_flags(pre_p_flags),
            "n_post_p": n_post_p,
            "n_post_p_det": n_post_p_det,
            "n_contains_p": n_contains_p,
            "contains_p_detected": contains_p_detected,
            "eq_detected": eq_detected,
            "first_det_delay": first_det_delay,
        })

    runtime_s = round(time.time() - t_start, 2)
    pred_df = pd.DataFrame(all_records)

    # --- Aggregate summary ---
    total_windows = len(pred_df)
    events_detected = sum(1 for s in per_event_stats if s["eq_detected"])

    # First-P detection: events where the first window containing P is flagged
    first_p_detected = sum(1 for s in per_event_stats if s["contains_p_detected"])

    # Detection delays (from window_end to P) for all events where detection occurred
    valid_delays = [s["first_det_delay"] for s in per_event_stats if s["first_det_delay"] is not None]
    median_delay = round(float(np.median(valid_delays)), 2) if valid_delays else None

    total_post_p = sum(s["n_post_p"] for s in per_event_stats)
    total_post_p_det = sum(s["n_post_p_det"] for s in per_event_stats)
    # Include contains_P windows in post-P detection rate for consistency with baseline
    total_contains_p = sum(s["n_contains_p"] for s in per_event_stats)
    total_contains_p_det = sum(1 for s in per_event_stats if s["contains_p_detected"])
    total_signal_windows = total_post_p + total_contains_p
    total_signal_detections = total_post_p_det + total_contains_p_det
    post_p_det_rate = round(total_signal_detections / total_signal_windows * 100.0, 2) if total_signal_windows > 0 else 0.0

    total_pre_p = sum(s["n_pre_p"] for s in per_event_stats)
    total_pre_p_fa = sum(s["n_pre_p_fa"] for s in per_event_stats)
    total_pre_p_fa_events = sum(s["n_pre_p_fa_events"] for s in per_event_stats)
    # For false-alarms-per-hour, the denominator is the total unique pre-P
    # observation time. Each window step advances by stride_s seconds of new
    # time, so unique pre-P time ≈ n_pre_p * stride_s.
    # At stride=10: n_pre_p * 10 = same as original multi_event script.
    pre_noise_hours = (total_pre_p * stride_s) / 3600.0
    fa_per_hour = round(total_pre_p_fa / pre_noise_hours, 4) if pre_noise_hours > 0 else 0.0

    summary = {
        "stride_s": stride_s,
        "windows_processed": total_windows,
        "events_detected": events_detected,
        "first_p_detection": first_p_detected,
        "median_detection_delay_window_end_minus_P_s": median_delay,
        "post_p_detection_rate_pct": post_p_det_rate,
        "pre_p_false_alarm_windows": total_pre_p_fa,
        "pre_p_false_alarm_events": total_pre_p_fa_events,
        "false_alarms_per_hour": fa_per_hour,
        "runtime_s": runtime_s,
    }

    return pred_df, summary, per_event_stats


def sanity_check_stride10(pred_df, summary, per_event_stats):
    """Verify that stride=10 reproduces the established baseline exactly.

    Expected baseline (from multi_event_continuous_evaluation.py):
      - 630 total windows
      - 7/7 events detected
      - 339/344 post-P windows detected (includes contains_P)
      - 1 pre-P false alarm window
    """
    errors = []

    if summary["windows_processed"] != BASELINE_STRIDE10["total_windows"]:
        errors.append(
            f"Total windows: got {summary['windows_processed']}, "
            f"expected {BASELINE_STRIDE10['total_windows']}"
        )

    if summary["events_detected"] != BASELINE_STRIDE10["events_detected"]:
        errors.append(
            f"Events detected: got {summary['events_detected']}, "
            f"expected {BASELINE_STRIDE10['events_detected']}"
        )

    if summary["pre_p_false_alarm_windows"] != BASELINE_STRIDE10["pre_p_false_alarms"]:
        errors.append(
            f"Pre-P false alarms: got {summary['pre_p_false_alarm_windows']}, "
            f"expected {BASELINE_STRIDE10['pre_p_false_alarms']}"
        )

    # Post-P detections: count post_P + contains_P that are flagged
    total_signal = sum(s["n_post_p"] + s["n_contains_p"] for s in per_event_stats)
    total_signal_det = sum(s["n_post_p_det"] + (1 if s["contains_p_detected"] else 0) for s in per_event_stats)

    if total_signal != BASELINE_STRIDE10["post_p_windows"]:
        errors.append(
            f"Post-P+contains_P windows: got {total_signal}, "
            f"expected {BASELINE_STRIDE10['post_p_windows']}"
        )

    if total_signal_det != BASELINE_STRIDE10["post_p_detections"]:
        errors.append(
            f"Post-P+contains_P detections: got {total_signal_det}, "
            f"expected {BASELINE_STRIDE10['post_p_detections']}"
        )

    return errors


def main():
    parser = argparse.ArgumentParser(
        description="Stride experiment: evaluate frozen RF with sliding windows at different strides."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--stride", type=int, choices=VALID_STRIDES,
                       help="Stride in seconds (10, 5, 2, or 1)")
    group.add_argument("--all", action="store_true",
                       help="Run all strides: 10, 5, 2, 1")
    args = parser.parse_args()

    strides_to_run = VALID_STRIDES if args.all else [args.stride]

    print("=" * 74)
    print("  EARTHQUAKE GUARD — STRIDE EXPERIMENT")
    print(f"  Window: {WIN_LEN_S:.0f}s | Strides: {strides_to_run} | Threshold: {THRESHOLD}")
    print("=" * 74)
    print()

    # Load frozen model
    print(f"Loading frozen model from: {MODEL_FILE}")
    rf = joblib.load(MODEL_FILE)
    rf.n_jobs = 1  # avoid spawning massive joblib worker pools per predict call
    train_head = pd.read_csv(TRAIN_FEAT_CSV, nrows=1)
    feat_cols = [c for c in train_head.columns if c not in METADATA_COLS and c not in DROPPED_FEATURES]
    print(f"Active features: {len(feat_cols)}")

    taup_model = TauPyModel(model="iasp91")
    fdsn_client = Client("EARTHSCOPE")
    sos_filter = _build_sos_filter(low=1.0, high=20.0, order=4, fs=FS)

    # Download and cache all 7 recordings (done once, reused across all strides)
    print()
    print("[1] DOWNLOADING & PREPARING 3-COMPONENT DATA")
    print("-" * 74)
    cached_events = download_and_prepare_events(fdsn_client, taup_model)
    print(f"\nCached {len(cached_events)} events.\n")

    # Run each stride
    all_summaries = []

    for stride_s in strides_to_run:
        print(f"[STRIDE = {stride_s}s] Running inference ...")
        pred_df, summary, per_event_stats = run_stride(stride_s, cached_events, rf, feat_cols, sos_filter)

        # Sanity check for stride=10
        if stride_s == 10:
            errors = sanity_check_stride10(pred_df, summary, per_event_stats)
            if errors:
                print()
                print("!" * 74)
                print("  SANITY CHECK FAILED — stride=10 does NOT reproduce baseline!")
                print("!" * 74)
                for e in errors:
                    print(f"  ERROR: {e}")
                print()
                print("Stopping. The stride=10 result must exactly match the established baseline:")
                print(f"  Expected: {BASELINE_STRIDE10}")
                print(f"  Got summary: {summary}")
                sys.exit(1)
            else:
                print("  [OK] Sanity check PASSED: stride=10 reproduces baseline exactly.")

        # Save per-stride predictions CSV
        csv_path = OUT_DIR / f"predictions_stride_{stride_s}s.csv"
        pred_df.to_csv(csv_path, index=False)

        # Print summary
        print(f"  Windows processed          : {summary['windows_processed']}")
        print(f"  Events detected            : {summary['events_detected']} / 7")
        print(f"  First-P detection          : {summary['first_p_detection']} / 7")
        print(f"  Median detection delay     : {summary['median_detection_delay_window_end_minus_P_s']} s (window_end - P)")
        print(f"  Post-P detection rate      : {summary['post_p_detection_rate_pct']}%")
        print(f"  Pre-P false-alarm windows  : {summary['pre_p_false_alarm_windows']}")
        print(f"  Pre-P false-alarm events   : {summary['pre_p_false_alarm_events']}")
        print(f"  False alarms per hour      : {summary['false_alarms_per_hour']}")
        print(f"  Runtime                    : {summary['runtime_s']} s")
        print(f"  Saved predictions to       : {csv_path.name}")
        print()

        all_summaries.append(summary)

    # Save summary CSV
    summary_df = pd.DataFrame(all_summaries)
    summary_path = OUT_DIR / "stride_experiment_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary to: {summary_path}")
    print()
    print(summary_df.to_string(index=False))
    print()
    print("Done.")


if __name__ == "__main__":
    main()
