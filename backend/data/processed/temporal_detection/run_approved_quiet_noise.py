"""
run_approved_quiet_noise.py
============================
Downloads and replays the 6 approved quiet-noise windows (18 hours total).

Final approved window catalog (all verified clear by ComCat):
  COR-day   : 2023-10-25 20:00-23:00 UTC  (verified CLEAR)
  COR-night  : 2023-10-22 09:00-12:00 UTC  (verified CLEAR)
  TUC-day   : 2023-11-08 19:00-22:00 UTC  (verified CLEAR)
  TUC-night  : 2023-10-22 08:00-11:00 UTC  (verified CLEAR)
  SSPA-day  : 2023-12-20 17:00-20:00 UTC  (verified CLEAR)
  SSPA-night : 2023-10-29 06:00-09:00 UTC  (verified CLEAR)

Protocol frozen as approved:
  Rules 0, A, B, C | threshold=0.50 | cooldown N=3 | no parameter changes

Gap handling: if any trace has internal gaps, each contiguous segment is
processed separately; total hours actually analysed per station is reported.
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parents[2]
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

MODEL_FILE  = BACKEND_DIR / "data" / "processed" / "models" / "random_forest.joblib"
TRAIN_CSV   = BACKEND_DIR / "data" / "processed" / "instance_features" / "train_features.csv"
OUT_DIR     = BACKEND_DIR / "data" / "processed" / "temporal_detection"
CACHE_DIR   = BACKEND_DIR / "data" / "raw" / "cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METADATA_COLS    = [
    "trace_name","source_id","station_network_code","station_code",
    "station_location_code","station_channels","station_latitude_deg",
    "station_longitude_deg","station_elevation_m","trace_start_time","label","split",
]
DROPPED_FEATURES = ["E_rms", "N_rms", "Z_rms"]

FS           = 100.0
WIN_LEN_S    = 10.0
STRIDE_S     = 5.0
WIN_SAMPLES  = int(WIN_LEN_S * FS)
STRIDE_SAMPS = int(STRIDE_S  * FS)
THRESHOLD    = 0.50
COOLDOWN_N   = 3
RULES        = ["0", "A", "B", "C"]

# -----------------------------------------------------------------------
# Approved window catalog
# -----------------------------------------------------------------------
NOISE_WINDOWS = [
    {"wid": "cor_day_20231025",   "sta": "COR",  "net": "IU", "loc": "00",
     "lat": 44.586, "lon": -123.303, "regime": "day",
     "start": "2023-10-25T20:00:00", "end": "2023-10-25T23:00:00",
     "comcat_A": 0, "comcat_B": 0},

    {"wid": "cor_night_20231022", "sta": "COR",  "net": "IU", "loc": "00",
     "lat": 44.586, "lon": -123.303, "regime": "night",
     "start": "2023-10-22T09:00:00", "end": "2023-10-22T12:00:00",
     "comcat_A": 0, "comcat_B": 0},

    {"wid": "tuc_day_20231108",   "sta": "TUC",  "net": "IU", "loc": "00",
     "lat": 32.310, "lon": -110.785, "regime": "day",
     "start": "2023-11-08T19:00:00", "end": "2023-11-08T22:00:00",
     "comcat_A": 0, "comcat_B": 0},

    {"wid": "tuc_night_20231022", "sta": "TUC",  "net": "IU", "loc": "00",
     "lat": 32.310, "lon": -110.785, "regime": "night",
     "start": "2023-10-22T08:00:00", "end": "2023-10-22T11:00:00",
     "comcat_A": 0, "comcat_B": 0},

    {"wid": "sspa_day_20231220",  "sta": "SSPA", "net": "IU", "loc": "00",
     "lat": 40.636, "lon": -77.888,  "regime": "day",
     "start": "2023-12-20T17:00:00", "end": "2023-12-20T20:00:00",
     "comcat_A": 0, "comcat_B": 0},

    {"wid": "sspa_night_20231029","sta": "SSPA", "net": "IU", "loc": "00",
     "lat": 40.636, "lon": -77.888,  "regime": "night",
     "start": "2023-10-29T06:00:00", "end": "2023-10-29T09:00:00",
     "comcat_A": 0, "comcat_B": 0},
]

# -----------------------------------------------------------------------
# Feature extraction (causal per-window buffer)
# -----------------------------------------------------------------------
def extract_window_features(w_e, w_n, w_z, sos, feat_cols):
    pe = preprocess_component(w_e, sos=sos)
    pn = preprocess_component(w_n, sos=sos)
    pz = preprocess_component(w_z, sos=sos)
    tfe, ffe = _time_features(pe), _freq_features(pe, fs=FS)
    tfn, ffn = _time_features(pn), _freq_features(pn, fs=FS)
    tfz, ffz = _time_features(pz), _freq_features(pz, fs=FS)
    vm = _vector_magnitude_features(pe, pn, pz)
    feats = {}
    for comp, tf, ff in [("E", tfe, ffe), ("N", tfn, ffn), ("Z", tfz, ffz)]:
        for k, v in tf.items():
            if k != "rms":
                feats[f"{comp}_{k}"] = v
        for k, v in ff.items():
            feats[f"{comp}_{k}"] = v
    feats.update(vm)
    return [feats[c] for c in feat_cols]

# -----------------------------------------------------------------------
# Download one window, rotate, resample, return contiguous segments
# -----------------------------------------------------------------------
def download_window(win, client):
    wid  = win["wid"]
    t0   = UTCDateTime(win["start"])
    t1   = UTCDateTime(win["end"])
    cache = CACHE_DIR / f"{wid}_zne_100hz.npz"

    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        segs = list(zip(d["seg_e"], d["seg_n"], d["seg_z"]))
        print(f"  [CACHE] {wid}: {len(segs)} segment(s)")
        return segs

    print(f"  [FDSN]  Downloading {wid} ...", end=" ", flush=True)
    st = client.get_waveforms(win["net"], win["sta"], win["loc"], "BH?", t0, t1)
    inv = client.get_stations(
        network=win["net"], station=win["sta"], location=win["loc"],
        channel="BH?", level="channel", starttime=t0,
    )
    st.rotate(method="->ZNE", inventory=inv)

    # Check for gaps on any component
    st_e = st.select(channel="*E")
    st_n = st.select(channel="*N")
    st_z = st.select(channel="*Z")
    n_gaps = max(len(st_e), len(st_n), len(st_z))
    print(f"({n_gaps} trace(s) per component)")

    # Build contiguous segments (one per continuous block)
    segs = []
    for i in range(min(len(st_e), len(st_n), len(st_z))):
        tre = st_e[i].resample(FS)
        trn = st_n[i].resample(FS)
        trz = st_z[i].resample(FS)
        ml  = min(len(tre.data), len(trn.data), len(trz.data))
        if ml >= WIN_SAMPLES:
            segs.append((
                tre.data[:ml].astype(np.float64),
                trn.data[:ml].astype(np.float64),
                trz.data[:ml].astype(np.float64),
            ))

    # Cache as object array of arrays
    np.savez_compressed(cache,
        seg_e=np.array([s[0] for s in segs], dtype=object),
        seg_n=np.array([s[1] for s in segs], dtype=object),
        seg_z=np.array([s[2] for s in segs], dtype=object),
    )
    return segs

# -----------------------------------------------------------------------
# Replay one segment under all 4 rules simultaneously
# -----------------------------------------------------------------------
def replay_segment(data_e, data_n, data_z, detectors, rf, feat_cols, sos):
    min_len = len(data_e)
    if min_len < WIN_SAMPLES:
        return [], []

    buf_e = np.zeros(WIN_SAMPLES); buf_n = np.zeros(WIN_SAMPLES); buf_z = np.zeros(WIN_SAMPLES)
    buf_e[:] = data_e[:WIN_SAMPLES]
    buf_n[:] = data_n[:WIN_SAMPLES]
    buf_z[:] = data_z[:WIN_SAMPLES]

    records       = []
    compute_times = []
    cur_end       = WIN_SAMPLES
    step          = 0

    while cur_end <= min_len:
        ws = (cur_end - WIN_SAMPLES) / FS
        we = cur_end / FS

        t0    = time.perf_counter()
        fvec  = extract_window_features(buf_e, buf_n, buf_z, sos, feat_cols)
        prob  = float(rf.predict_proba([fvec])[0, 1])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        compute_times.append(dt_ms)

        raw_flag = int(prob >= THRESHOLD)
        states   = {}
        for rule_name, det in detectors.items():
            states[rule_name] = det.process_window(prob, ws, we).value

        records.append({
            "window_start":   round(ws, 2),
            "window_end":     round(we, 2),
            "probability":    round(prob, 4),
            "raw_flag":       raw_flag,
            "state_0":        "EARTHQUAKE_ACTIVE" if raw_flag else "NORMAL",
            "state_A":        states["A"],
            "state_B":        states["B"],
            "state_C":        states["C"],
            "compute_time_ms": round(dt_ms, 2),
        })

        next_end = cur_end + STRIDE_SAMPS
        if next_end <= min_len:
            buf_e[:-STRIDE_SAMPS] = buf_e[STRIDE_SAMPS:]
            buf_n[:-STRIDE_SAMPS] = buf_n[STRIDE_SAMPS:]
            buf_z[:-STRIDE_SAMPS] = buf_z[STRIDE_SAMPS:]
            buf_e[-STRIDE_SAMPS:] = data_e[cur_end:next_end]
            buf_n[-STRIDE_SAMPS:] = data_n[cur_end:next_end]
            buf_z[-STRIDE_SAMPS:] = data_z[cur_end:next_end]
        cur_end = next_end
        step   += 1

    return records, compute_times

# -----------------------------------------------------------------------
# Alarm ComCat lookup
# -----------------------------------------------------------------------
def comcat_lookup_alarm(win, w_start_s, w_end_s):
    import json, urllib.request, unicodedata
    base_t0 = UTCDateTime(win["start"])
    alarm_t0 = (base_t0 + w_start_s).isoformat().split(".")[0]
    alarm_t1 = (base_t0 + w_end_s  ).isoformat().split(".")[0]
    lat, lon = win["lat"], win["lon"]
    url = (f"https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson"
           f"&starttime={alarm_t0}&endtime={alarm_t1}&latitude={lat}&longitude={lon}&maxradius=10.0")
    try:
        data = json.loads(urllib.request.urlopen(url, timeout=15).read())
        evs  = data["features"]
        def af(s): return unicodedata.normalize("NFKD",s).encode("ascii","replace").decode("ascii")
        return url, [(f["properties"]["mag"], af(f["properties"]["place"])) for f in evs]
    except Exception as e:
        return url, [f"ERROR: {e}"]

# -----------------------------------------------------------------------
# Compute per-window neighbours text
# -----------------------------------------------------------------------
def neighbour_probs(records, idx):
    probs = [r["probability"] for r in records]
    prev2 = probs[idx-2] if idx >= 2 else None
    prev1 = probs[idx-1] if idx >= 1 else None
    next1 = probs[idx+1] if idx+1 < len(probs) else None
    next2 = probs[idx+2] if idx+2 < len(probs) else None
    return prev2, prev1, next1, next2

# -----------------------------------------------------------------------
# Merge consecutive ACTIVE windows into events
# -----------------------------------------------------------------------
def count_merged_alarms(records, state_key):
    alarms = 0; in_ev = False
    for r in records:
        if r[state_key] == "EARTHQUAKE_ACTIVE":
            if not in_ev:
                alarms += 1; in_ev = True
        else:
            in_ev = False
    return alarms

# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main():
    print("=" * 78)
    print("  EARTHQUAKE GUARD -- APPROVED QUIET-NOISE EVALUATION (18 hours)")
    print(f"  Rules: 0, A, B, C | Threshold: {THRESHOLD} | Cooldown N: {COOLDOWN_N}")
    print("=" * 78)

    rf = joblib.load(MODEL_FILE); rf.n_jobs = 1
    head      = pd.read_csv(TRAIN_CSV, nrows=1)
    feat_cols = [c for c in head.columns if c not in METADATA_COLS and c not in DROPPED_FEATURES]
    sos       = _build_sos_filter(low=1.0, high=20.0, order=4, fs=FS)
    client    = Client("EARTHSCOPE")
    print(f"Active features: {len(feat_cols)}\n")

    all_rows   = []   # flat per-window records (all 6 windows)
    per_win    = []   # summary per window

    for win in NOISE_WINDOWS:
        print(f"--- {win['wid']} ({win['sta']}, {win['regime']}) ---")
        segs = download_window(win, client)

        detectors = {r: TemporalDetector(rule=r, threshold=THRESHOLD, cooldown_windows=COOLDOWN_N)
                     for r in ["A", "B", "C"]}

        all_recs    = []
        all_ctimes  = []
        hours_done  = 0.0

        for seg_idx, (de, dn, dz) in enumerate(segs):
            seg_recs, ctimes = replay_segment(de, dn, dz, detectors, rf, feat_cols, sos)
            # Tag records
            for r in seg_recs:
                r["wid"]     = win["wid"]
                r["sta"]     = win["sta"]
                r["regime"]  = win["regime"]
                r["seg"]     = seg_idx
            all_recs.extend(seg_recs)
            all_ctimes.extend(ctimes)
            hours_done += (len(seg_recs) * STRIDE_S) / 3600.0

        all_rows.extend(all_recs)

        # Per-rule metrics for this window
        n_raw   = sum(1 for r in all_recs if r["raw_flag"] == 1)
        row = {
            "wid":            win["wid"],
            "sta":            win["sta"],
            "regime":         win["regime"],
            "hours_analysed": round(hours_done, 3),
            "total_windows":  len(all_recs),
            "raw_flagged_windows": n_raw,
        }
        for rule in ["0", "A", "B", "C"]:
            sk = f"state_{rule}"
            n_active  = sum(1 for r in all_recs if r[sk] == "EARTHQUAKE_ACTIVE")
            n_merged  = count_merged_alarms(all_recs, sk)
            fa_rate   = round(n_merged / hours_done, 3) if hours_done > 0 else 0.0
            # 95% Poisson upper bound: 3/hours when 0 alarms
            upper95   = round(3.0 / hours_done, 3) if (n_merged == 0 and hours_done > 0) else None
            row[f"rule{rule}_active_windows"] = n_active
            row[f"rule{rule}_merged_alarms"]  = n_merged
            row[f"rule{rule}_fa_per_hour"]    = fa_rate
            row[f"rule{rule}_upper95_fa_hr"]  = upper95

        per_win.append(row)

        # Print per-window flagged windows detail
        flagged = [r for r in all_recs if r["raw_flag"] == 1]
        if flagged:
            print(f"  Raw flagged windows (P>=0.5): {len(flagged)}")
            for i, r in enumerate(all_recs):
                if r["raw_flag"] == 1:
                    idx   = all_recs.index(r)
                    p2,p1,n1,n2 = neighbour_probs(all_recs, idx)
                    print(f"    Window {r['window_start']:.1f}-{r['window_end']:.1f}s  "
                          f"P={r['probability']}  "
                          f"neighbours=[{p2},{p1}|{r['probability']}|{n1},{n2}]  "
                          f"A:{r['state_A']} B:{r['state_B']} C:{r['state_C']}")
        else:
            print(f"  No raw flagged windows.")

        # ComCat lookup for every EARTHQUAKE_ACTIVE window in any rule
        alarm_windows = set()
        for r in all_recs:
            for rule in ["A", "B", "C"]:
                if r[f"state_{rule}"] == "EARTHQUAKE_ACTIVE":
                    alarm_windows.add((r["window_start"], r["window_end"]))
        if alarm_windows:
            print(f"  ComCat lookup for {len(alarm_windows)} alarm window(s):")
            for ws, we in sorted(alarm_windows):
                url, evs = comcat_lookup_alarm(win, ws, we)
                print(f"    [{ws:.1f}-{we:.1f}s] URL: {url}")
                if evs:
                    for ev in evs:
                        print(f"      -> {ev}")
                else:
                    print(f"      -> 0 events returned")

        print(f"  Hours analysed: {row['hours_analysed']:.3f}h | "
              f"Mean compute: {np.mean(all_ctimes):.1f} ms\n")

    # -----------------------------------------------------------------------
    # Summary CSV and report
    # -----------------------------------------------------------------------
    df_flat = pd.DataFrame(all_rows)
    df_flat.to_csv(OUT_DIR / "quiet_noise_predictions.csv", index=False)

    df_summary = pd.DataFrame(per_win)
    df_summary.to_csv(OUT_DIR / "quiet_noise_summary.csv", index=False)

    # Totals per station + regime
    print("=" * 78)
    print("  PER-WINDOW SUMMARY")
    print("=" * 78)
    cols = ["wid","sta","regime","hours_analysed","raw_flagged_windows",
            "rule0_merged_alarms","ruleA_merged_alarms","ruleB_merged_alarms","ruleC_merged_alarms",
            "ruleA_fa_per_hour","ruleB_fa_per_hour","ruleC_fa_per_hour",
            "ruleA_upper95_fa_hr","ruleB_upper95_fa_hr","ruleC_upper95_fa_hr"]
    print(df_summary[cols].to_string(index=False))

    print(f"\nSaved: quiet_noise_predictions.csv  quiet_noise_summary.csv")
    print("Done.")

if __name__ == "__main__":
    main()
