"""
difficult_events_analysis.py
============================
Deep investigation of why the Random Forest misses earthquakes from
source IDs: 1122781, 1107051, 1112961.

Compares these difficult events against well-detected earthquakes
using INSTANCE metadata + validation features + RF predictions.

Outputs
-------
backend/data/processed/error_analysis/
    difficult_events_analysis.csv
    difficult_events_report.txt
    09_difficult_vs_easy_features.png
    10_difficult_events_magnitude_depth.png
    11_difficult_events_distance.png
    12_difficult_events_crest_factor.png
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

EVENTS_META_CSV = BACKEND_DIR / "data" / "instance" / "metadata" / "metadata_Instance_events_10k.csv"
VAL_FEATS_CSV   = BACKEND_DIR / "data" / "processed" / "instance_features" / "val_features.csv"
VAL_PREDS_CSV   = BACKEND_DIR / "data" / "processed" / "models"            / "val_predictions.csv"
OUT_DIR         = BACKEND_DIR / "data" / "processed" / "error_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METADATA_COLS = [
    "trace_name", "source_id", "station_network_code", "station_code",
    "station_location_code", "station_channels",
    "station_latitude_deg", "station_longitude_deg", "station_elevation_m",
    "trace_start_time", "label", "split",
]

# The three difficult source_ids identified in error analysis
DIFFICULT_IDS = ["1122781", "1107051", "1112961"]

# Physical characteristic columns available in INSTANCE events metadata
SOURCE_COLS = [
    "source_magnitude", "source_depth_km", "source_magnitude_type",
    "source_latitude_deg", "source_longitude_deg",
    "path_ep_distance_km", "path_hyp_distance_km",
]

# INSTANCE P/S timing columns (check which are available)
TIMING_COLS_CHECK = [
    "trace_p_arrival_sample", "trace_s_arrival_sample",
    "trace_p_status", "trace_s_status",
    "trace_pP_arrival_sample", "trace_sS_arrival_sample",
]

# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------
lines: list[str] = []

def R(text: str = "") -> None:
    print(text)
    lines.append(text)

def sep(char: str = "-", w: int = 68) -> None:
    R(char * w)

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
R("=" * 68)
R("  EARTHQUAKE GUARD — DIFFICULT EVENT INVESTIGATION")
R("  Focus: source_ids 1122781, 1107051, 1112961")
R("=" * 68)
R()
R("[1] LOADING DATA")
sep()

meta_df  = pd.read_csv(EVENTS_META_CSV)
feats_df = pd.read_csv(VAL_FEATS_CSV)
preds_df = pd.read_csv(VAL_PREDS_CSV)

# Keep only EQ validation traces
feats_eq = feats_df[feats_df["label"] == 1].copy()
feat_cols = [c for c in feats_df.columns if c not in METADATA_COLS]

# Join preds onto features
preds_eq = preds_df[preds_df["label"] == 1][["trace_name", "pred_rf", "prob_eq_rf"]]
val_eq = feats_eq.merge(preds_eq, on="trace_name", how="left")

# Bring in source metadata (one row per trace)
meta_cols_to_join = ["trace_name"] + [c for c in SOURCE_COLS if c in meta_df.columns]
timing_avail = [c for c in TIMING_COLS_CHECK if c in meta_df.columns]
meta_cols_to_join += timing_avail
val_eq = val_eq.merge(meta_df[meta_cols_to_join], on="trace_name", how="left")

R(f"  Events metadata columns available: {len(meta_df.columns)}")
R(f"  Source characteristic columns used: {[c for c in SOURCE_COLS if c in meta_df.columns]}")
R(f"  Timing columns available: {timing_avail}")
R(f"  Val EQ traces: {len(val_eq):,}  |  unique source_ids: {val_eq['source_id'].nunique()}")
R()

# Classify each trace
val_eq["is_fn"] = (val_eq["pred_rf"] == 0)
val_eq["is_tp"] = (val_eq["pred_rf"] == 1)
val_eq["source_id_str"] = val_eq["source_id"].astype(str)

# ---------------------------------------------------------------------------
# 2. Source-level summary for ALL events in validation
# ---------------------------------------------------------------------------
R("[2] SOURCE-LEVEL SUMMARY — ALL VALIDATION EARTHQUAKE EVENTS")
sep()

def source_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-source statistics for a set of val EQ traces."""
    agg = (
        df.groupby("source_id_str")
        .agg(
            n_traces          = ("trace_name", "count"),
            n_fn              = ("is_fn", "sum"),
            n_tp              = ("is_tp", "sum"),
            mean_prob_eq      = ("prob_eq_rf", "mean"),
            # Source properties (same for all traces of an event)
            magnitude         = ("source_magnitude", "first"),
            depth_km          = ("source_depth_km", "first"),
            # Path properties
            mean_ep_dist_km   = ("path_ep_distance_km", "mean"),
            max_ep_dist_km    = ("path_ep_distance_km", "max"),
            min_ep_dist_km    = ("path_ep_distance_km", "min"),
            mean_hyp_dist_km  = ("path_hyp_distance_km", "mean"),
            # Waveform features
            mean_z_crest      = ("Z_crest_factor", "mean"),
            median_z_crest    = ("Z_crest_factor", "median"),
            mean_n_crest      = ("N_crest_factor", "mean"),
            mean_e_crest      = ("E_crest_factor", "mean"),
            mean_z_std        = ("Z_std", "mean"),
            mean_n_std        = ("N_std", "mean"),
            mean_z_p2p        = ("Z_peak_to_peak", "mean"),
            mean_n_p2p        = ("N_peak_to_peak", "mean"),
            mean_z_dom_freq   = ("Z_dominant_freq", "mean"),
            mean_z_band_1_5   = ("Z_band_energy_1_5Hz", "mean"),
            mean_z_band_5_10  = ("Z_band_energy_5_10Hz", "mean"),
            mean_z_band_10_20 = ("Z_band_energy_10_20Hz", "mean"),
            mean_vm_rms       = ("vm_rms", "mean"),
        )
        .reset_index()
    )
    agg["fn_rate"] = (agg["n_fn"] / agg["n_traces"]).round(3)
    agg = agg.sort_values("fn_rate", ascending=False).reset_index(drop=True)
    return agg

all_source_df = source_summary(val_eq)

# Save full source summary
all_source_df.to_csv(OUT_DIR / "difficult_events_analysis.csv", index=False)
R(f"  Saved: difficult_events_analysis.csv  ({len(all_source_df)} events)")

# ---------------------------------------------------------------------------
# 3. Detailed per-source profile for the three difficult events
# ---------------------------------------------------------------------------
R()
R("[3] DETAILED PROFILE — THREE DIFFICULT EVENTS")
sep()

difficult_rows = all_source_df[all_source_df["source_id_str"].isin(DIFFICULT_IDS)]

# Build a comparison table: difficult vs easy (fn_rate == 0.0)
easy_df   = val_eq[~val_eq["source_id_str"].isin(DIFFICULT_IDS) & val_eq["is_tp"]]
diff_df   = val_eq[val_eq["source_id_str"].isin(DIFFICULT_IDS)]

R()
R("  PHYSICAL CHARACTERISTICS OF DIFFICULT EVENTS:")
R()
R(f"  {'source_id':<12} {'Mag':>5} {'Depth(km)':>10} {'Type':>6} {'n_traces':>8} "
  f"{'n_FN':>6} {'FN rate':>8} {'mean ep_dist(km)':>16} {'mean hyp_dist(km)':>17}")
sep("-", 95)
for sid in DIFFICULT_IDS:
    rows = all_source_df[all_source_df["source_id_str"] == sid]
    if len(rows) == 0:
        R(f"  {sid:<12}  NOT FOUND IN VALIDATION SET")
        continue
    r = rows.iloc[0]
    R(f"  {sid:<12} {r['magnitude']:>5.1f} {r['depth_km']:>10.1f} "
      f"{'':>6} {int(r['n_traces']):>8} {int(r['n_fn']):>6} "
      f"{r['fn_rate']:>8.2f} {r['mean_ep_dist_km']:>16.1f} {r['mean_hyp_dist_km']:>17.1f}")

R()
R("  WAVEFORM FEATURE MEANS — DIFFICULT EVENTS:")
R()
feat_report = [
    ("Z_crest_factor",      "Z_crest"),
    ("N_crest_factor",      "N_crest"),
    ("E_crest_factor",      "E_crest"),
    ("Z_std",               "Z_std"),
    ("N_std",               "N_std"),
    ("Z_peak_to_peak",      "Z_p2p"),
    ("N_peak_to_peak",      "N_p2p"),
    ("Z_dominant_freq",     "Z_domF"),
    ("prob_eq_rf",          "mean_P(EQ)"),
]
R(f"  {'source_id':<12}  " + "  ".join(f"{short:>12}" for _, short in feat_report))
sep("-", 12 + 14*len(feat_report))
for sid in DIFFICULT_IDS:
    subset = val_eq[val_eq["source_id_str"] == sid]
    if len(subset) == 0:
        continue
    vals = [f"{subset[col].mean():>12.3f}" for col, _ in feat_report]
    R(f"  {sid:<12}  " + "  ".join(vals))

# Also report "easy" events as reference
R()
R("  REFERENCE — ALL WELL-DETECTED EQ EVENTS (fn_rate = 0.0):")
easy_sources = all_source_df[all_source_df["fn_rate"] == 0.0]
R(f"  Count: {len(easy_sources)} events  ({len(easy_df)} traces)")
if len(easy_sources) > 0:
    ref_subset = val_eq[val_eq["source_id_str"].isin(easy_sources["source_id_str"])]
    vals = [f"{ref_subset[col].mean():>12.3f}" for col, _ in feat_report]
    R(f"  {'easy_events':<12}  " + "  ".join(vals))

R()
R("  REFERENCE — ALL CORRECTLY DETECTED EQ TRACES (TP):")
tp_subset = val_eq[val_eq["is_tp"]]
fn_subset = val_eq[val_eq["is_fn"]]
vals_tp = [f"{tp_subset[col].mean():>12.3f}" for col, _ in feat_report]
vals_fn = [f"{fn_subset[col].mean():>12.3f}" for col, _ in feat_report]
R(f"  {'ALL TP':<12}  " + "  ".join(vals_tp))
R(f"  {'ALL FN':<12}  " + "  ".join(vals_fn))

# ---------------------------------------------------------------------------
# 4. Per-trace details for the three difficult events
# ---------------------------------------------------------------------------
R()
R("[4] PER-TRACE BREAKDOWN — DIFFICULT EVENTS")
sep()

for sid in DIFFICULT_IDS:
    subset = val_eq[val_eq["source_id_str"] == sid].copy()
    if len(subset) == 0:
        continue
    mag   = subset["source_magnitude"].iloc[0]
    depth = subset["source_depth_km"].iloc[0]
    R()
    R(f"  source_id={sid}  Magnitude={mag:.1f}  Depth={depth:.1f} km")
    R(f"  {'trace_name':<40} {'ep_dist':>8} {'Z_crest':>8} {'N_crest':>8} "
      f"{'Z_p2p':>12} {'P(EQ)':>7} {'pred':>5}")
    sep("-", 95)
    for _, row in subset.sort_values("prob_eq_rf").iterrows():
        pred_str = "TP" if row["pred_rf"] == 1 else "FN"
        ep_d = row.get("path_ep_distance_km", float("nan"))
        R(f"  {str(row['trace_name']):<40} {ep_d:>8.1f} "
          f"{row.get('Z_crest_factor', float('nan')):>8.3f} "
          f"{row.get('N_crest_factor', float('nan')):>8.3f} "
          f"{row.get('Z_peak_to_peak', float('nan')):>12.1f} "
          f"{row['prob_eq_rf']:>7.4f} {pred_str:>5}")

# ---------------------------------------------------------------------------
# 5. Statistical comparison: difficult vs well-detected events
# ---------------------------------------------------------------------------
R()
R("[5] STATISTICAL COMPARISON — DIFFICULT vs WELL-DETECTED EVENTS")
sep()

compare_features = [
    "source_magnitude", "source_depth_km", "path_ep_distance_km",
    "path_hyp_distance_km",
    "Z_crest_factor", "N_crest_factor", "E_crest_factor",
    "Z_std", "N_std", "Z_peak_to_peak", "N_peak_to_peak",
    "Z_dominant_freq", "prob_eq_rf",
]
compare_features = [f for f in compare_features if f in val_eq.columns]

diff_traces = val_eq[val_eq["source_id_str"].isin(DIFFICULT_IDS)]
easy_traces = val_eq[~val_eq["source_id_str"].isin(DIFFICULT_IDS)]

R(f"  {'Feature':<30}  {'Difficult mean':>15}  {'Difficult med':>13}  "
  f"{'Easy mean':>10}  {'Easy med':>10}")
sep("-", 85)
for feat in compare_features:
    d_mean = diff_traces[feat].mean()
    d_med  = diff_traces[feat].median()
    e_mean = easy_traces[feat].mean()
    e_med  = easy_traces[feat].median()
    R(f"  {feat:<30}  {d_mean:>15.3f}  {d_med:>13.3f}  "
      f"{e_mean:>10.3f}  {e_med:>10.3f}")

# ---------------------------------------------------------------------------
# 6. Magnitude/depth distribution of all val events
# ---------------------------------------------------------------------------
R()
R("[6] MAGNITUDE AND DEPTH OF ALL VALIDATION EVENTS")
sep()

R(f"  {'Metric':<20}  {'Difficult events':>18}  {'All other val EQ events':>23}")
sep("-", 70)
for feat, label in [("source_magnitude","Magnitude"), ("source_depth_km","Depth (km)")]:
    if feat not in val_eq.columns:
        continue
    d_mean  = diff_traces[feat].mean()
    d_range = (diff_traces[feat].min(), diff_traces[feat].max())
    e_mean  = easy_traces[feat].mean()
    e_range = (easy_traces[feat].min(), easy_traces[feat].max())
    R(f"  {label+' mean':<20}  {d_mean:>18.2f}  {e_mean:>23.2f}")
    R(f"  {label+' range':<20}  {str(d_range):>18}  {str(e_range):>23}")

# ---------------------------------------------------------------------------
# 7. Visualizations
# ---------------------------------------------------------------------------
R()
R("[7] GENERATING VISUALIZATIONS")
sep()

COLORS = {
    "1122781": "#d62728",   # red  — deep
    "1107051": "#ff7f0e",   # orange — very deep
    "1112961": "#9467bd",   # purple — shallow
    "easy":    "#1f77b4",   # blue  — reference
    "all_fn":  "#e377c2",   # pink  — all FN
}

# -- Plot 9: Difficult vs easy — key feature comparison (boxplot) --
compare_box_feats = [
    "Z_crest_factor", "N_crest_factor",
    "Z_peak_to_peak", "N_peak_to_peak",
    "Z_dominant_freq", "path_ep_distance_km",
    "source_magnitude", "source_depth_km",
]
compare_box_feats = [f for f in compare_box_feats if f in val_eq.columns]

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle(
    "Difficult Events vs Well-Detected Events — Key Features\n"
    "Red/Orange/Purple = difficult source IDs | Blue = all other TP EQ",
    fontsize=13, fontweight="bold"
)

for ax, feat in zip(axes.flat, compare_box_feats):
    groups_data = []
    group_labels = []
    group_colors = []

    for sid in DIFFICULT_IDS:
        subset = val_eq[val_eq["source_id_str"] == sid][feat].dropna().values
        if len(subset) > 0:
            groups_data.append(subset)
            group_labels.append(f"{sid}\n(n={len(subset)})")
            group_colors.append(COLORS[sid])

    # easy TP traces
    easy_tp = easy_traces[easy_traces["is_tp"]][feat].dropna().values
    groups_data.append(easy_tp)
    group_labels.append(f"Easy TP\n(n={len(easy_tp)})")
    group_colors.append(COLORS["easy"])

    bp = ax.boxplot(groups_data, patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", markersize=2, alpha=0.3),
                    medianprops=dict(color="black", linewidth=2))
    for patch, col in zip(bp["boxes"], group_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    ax.set_xticks(range(1, len(group_labels)+1))
    ax.set_xticklabels(group_labels, fontsize=7)
    short = feat.replace("source_", "").replace("path_", "").replace("_factor","_cf")
    ax.set_title(short, fontsize=9)
    ax.tick_params(labelsize=7)

plt.tight_layout()
plt.savefig(OUT_DIR / "09_difficult_vs_easy_features.png", dpi=150, bbox_inches="tight")
plt.close()
R("  Saved: 09_difficult_vs_easy_features.png")

# -- Plot 10: Magnitude vs depth scatter (all events, highlight difficult) --
if "source_magnitude" in all_source_df.columns and "depth_km" in all_source_df.columns:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Event Magnitude vs Depth — All Validation Earthquake Events",
                 fontsize=13, fontweight="bold")

    for ax_idx, (ax, color_by) in enumerate(zip(axes, ["fn_rate", "n_traces"])):
        easy_s = all_source_df[~all_source_df["source_id_str"].isin(DIFFICULT_IDS)]
        sc = ax.scatter(
            easy_s["depth_km"], easy_s["magnitude"],
            c=easy_s[color_by], cmap="YlOrRd",
            s=easy_s["n_traces"] * 2 + 10,
            alpha=0.6, edgecolors="grey", linewidths=0.3,
            label="Other events",
            vmin=0, vmax=1 if color_by == "fn_rate" else easy_s["n_traces"].max()
        )
        plt.colorbar(sc, ax=ax, label=color_by)

        # Overlay the three difficult events
        for sid in DIFFICULT_IDS:
            drow = all_source_df[all_source_df["source_id_str"] == sid]
            if len(drow) == 0:
                continue
            r = drow.iloc[0]
            ax.scatter(r["depth_km"], r["magnitude"],
                       s=r["n_traces"] * 3 + 40,
                       c=COLORS[sid], marker="*",
                       edgecolors="black", linewidths=0.8, zorder=5,
                       label=f"source {sid} (FN={int(r['n_fn'])})")

        ax.set_xlabel("Depth (km)", fontsize=11)
        ax.set_ylabel("Magnitude", fontsize=11)
        ax.set_title(f"Colored by {color_by} (bubble size = n_traces)", fontsize=10)
        ax.legend(fontsize=7, loc="upper right")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "10_difficult_events_magnitude_depth.png", dpi=150)
    plt.close()
    R("  Saved: 10_difficult_events_magnitude_depth.png")

# -- Plot 11: Epicentral distance vs RF probability for difficult events --
if "path_ep_distance_km" in val_eq.columns:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Source-Station Epicentral Distance vs RF Prediction Probability\n"
                 "(Stars = FN, Circles = TP)", fontsize=12, fontweight="bold")

    for ax, sid in zip(axes, DIFFICULT_IDS):
        subset = val_eq[val_eq["source_id_str"] == sid]
        tp_sub = subset[subset["is_tp"]]
        fn_sub = subset[subset["is_fn"]]

        ax.scatter(tp_sub["path_ep_distance_km"], tp_sub["prob_eq_rf"],
                   c=COLORS["easy"], s=40, alpha=0.7, label=f"TP (n={len(tp_sub)})",
                   edgecolors="black", linewidths=0.4)
        ax.scatter(fn_sub["path_ep_distance_km"], fn_sub["prob_eq_rf"],
                   c=COLORS[sid], s=80, marker="*", alpha=0.9,
                   label=f"FN (n={len(fn_sub)})", edgecolors="black", linewidths=0.5,
                   zorder=5)

        ax.axhline(0.5, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
        mag   = val_eq[val_eq["source_id_str"] == sid]["source_magnitude"].iloc[0]
        depth = val_eq[val_eq["source_id_str"] == sid]["source_depth_km"].iloc[0]
        ax.set_title(f"source_id={sid}\nM={mag:.1f}  depth={depth:.0f} km", fontsize=9)
        ax.set_xlabel("Epicentral distance (km)", fontsize=9)
        ax.set_ylabel("RF P(EQ=1)")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "11_difficult_events_distance.png", dpi=150)
    plt.close()
    R("  Saved: 11_difficult_events_distance.png")

# -- Plot 12: Crest factor comparison: difficult events vs all --
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Crest Factor Distribution — Difficult Events vs All Val EQ Traces",
             fontsize=12, fontweight="bold")

for ax, comp in zip(axes, ["E", "N", "Z"]):
    feat = f"{comp}_crest_factor"
    if feat not in val_eq.columns:
        continue
    # All TP as background
    ax.hist(easy_traces[easy_traces["is_tp"]][feat].dropna(),
            bins=40, density=True, color=COLORS["easy"], alpha=0.4,
            label="All other TP EQ", edgecolor="none")

    for sid in DIFFICULT_IDS:
        sub = val_eq[val_eq["source_id_str"] == sid][feat].dropna()
        ax.hist(sub, bins=20, density=True, color=COLORS[sid], alpha=0.55,
                label=f"{sid} (M={val_eq[val_eq['source_id_str']==sid]['source_magnitude'].iloc[0]:.1f},"
                      f" d={val_eq[val_eq['source_id_str']==sid]['source_depth_km'].iloc[0]:.0f}km)",
                edgecolor="none")

    ax.set_title(f"Component {comp}", fontsize=11)
    ax.set_xlabel(f"{comp}_crest_factor")
    ax.set_ylabel("Density")
    ax.legend(fontsize=6.5)

plt.tight_layout()
plt.savefig(OUT_DIR / "12_difficult_events_crest_factor.png", dpi=150)
plt.close()
R("  Saved: 12_difficult_events_crest_factor.png")

# ---------------------------------------------------------------------------
# 8. Key findings
# ---------------------------------------------------------------------------
R()
R("[8] KEY FINDINGS")
sep("=", 68)

for sid in DIFFICULT_IDS:
    row = all_source_df[all_source_df["source_id_str"] == sid]
    if len(row) == 0:
        continue
    r = row.iloc[0]
    R()
    R(f"  source_id = {sid}")
    R(f"    Magnitude      : {r['magnitude']:.1f}")
    R(f"    Depth          : {r['depth_km']:.1f} km")
    R(f"    Val traces     : {int(r['n_traces'])}  (FN={int(r['n_fn'])}, FN rate={r['fn_rate']:.0%})")
    R(f"    Mean ep dist   : {r['mean_ep_dist_km']:.1f} km  (range {r['min_ep_dist_km']:.0f}-{r['max_ep_dist_km']:.0f} km)")
    R(f"    Mean Z_crest   : {r['mean_z_crest']:.3f}  (all-TP mean ~= {tp_subset['Z_crest_factor'].mean():.3f})")
    R(f"    Mean prob_EQ   : {r['mean_prob_eq']:.4f}")

R()
R("  COMPARISON CONTEXT:")
R(f"    All-TP Z_crest mean       : {val_eq[val_eq['is_tp']]['Z_crest_factor'].mean():.3f}")
R(f"    All-FN Z_crest mean       : {val_eq[val_eq['is_fn']]['Z_crest_factor'].mean():.3f}")
if "source_magnitude" in val_eq.columns:
    R(f"    All val EQ magnitude mean : {val_eq['source_magnitude'].mean():.2f}")
if "source_depth_km" in val_eq.columns:
    R(f"    All val EQ depth mean     : {val_eq['source_depth_km'].mean():.1f} km")

# ---------------------------------------------------------------------------
# 9. Save report
# ---------------------------------------------------------------------------
report_text = "\n".join(lines)
with open(OUT_DIR / "difficult_events_report.txt", "w", encoding="utf-8") as f:
    f.write(report_text)
R()
R(f"  Report saved: difficult_events_report.txt")
R(f"  CSV saved   : difficult_events_analysis.csv")
R(f"  All outputs : {OUT_DIR}")
R("=" * 68)
