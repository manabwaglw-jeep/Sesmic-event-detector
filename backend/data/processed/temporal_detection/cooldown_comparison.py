"""
cooldown_comparison.py
======================
Evaluates Rule A on the 7 development events across cooldown values: N = 1, 2, 3, 5.
Measures ACTIVE/ENDED flips per event.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND_DIR))

from app.detection.temporal_detector import TemporalDetector

PRED_A = BACKEND_DIR / "data" / "processed" / "temporal_detection" / "predictions_rule_A.csv"
df = pd.read_csv(PRED_A)
df_7 = df[~df["event_id"].str.startswith("quiet")].copy()

COOLDOWNS = [1, 2, 3, 5]
events = df_7["event_id"].unique()

results = []

for N in COOLDOWNS:
    row = {"cooldown_windows": N}
    total_flips = 0
    for ev_id in events:
        sub = df_7[df_7["event_id"] == ev_id]
        det = TemporalDetector(rule="A", threshold=0.50, cooldown_windows=N)
        for _, r in sub.iterrows():
            det.process_window(r["probability"], r["window_start"], r["window_end"])
        row[ev_id] = det.active_ended_flips
        total_flips += det.active_ended_flips
    row["total_flips"] = total_flips
    results.append(row)

res_df = pd.DataFrame(results)
print("=" * 76)
print("COOLDOWN COMPARISON ON 7 EVENTS (RULE A)")
print("=" * 76)
print(res_df.to_string(index=False))
print("=" * 76)

out_csv = BACKEND_DIR / "data" / "processed" / "temporal_detection" / "cooldown_comparison.csv"
res_df.to_csv(out_csv, index=False)
print(f"Saved to: {out_csv.name}")
