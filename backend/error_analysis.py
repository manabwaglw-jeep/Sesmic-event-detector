"""
error_analysis.py
=================
Random Forest error analysis on the validation set.

Inputs
------
    backend/data/processed/models/val_predictions.csv
    backend/data/processed/instance_features/val_features.csv

Outputs
-------
    backend/data/processed/error_analysis/
        error_analysis_report.txt
        false_positives.csv
        false_negatives.csv
        true_positives_sample.csv
        true_negatives_sample.csv
        01_prediction_group_counts.png
        02_crest_factor_by_group.png
        03_fp_feature_profile.png
        04_fn_feature_profile.png
        05_fn_source_id_distribution.png
        06_fp_station_characteristics.png
        07_prob_distribution.png
        08_fn_vs_tp_features.png

IMPORTANT: Test set is never touched. No model is retrained.
"""

import sys
import warnings
from pathlib import Path
from io import StringIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR  = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

VAL_PREDS_CSV   = BACKEND_DIR / "data" / "processed" / "models"    / "val_predictions.csv"
VAL_FEATS_CSV   = BACKEND_DIR / "data" / "processed" / "instance_features" / "val_features.csv"
OUT_DIR         = BACKEND_DIR / "data" / "processed" / "error_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METADATA_COLS = [
    "trace_name", "source_id", "station_network_code", "station_code",
    "station_location_code", "station_channels",
    "station_latitude_deg", "station_longitude_deg", "station_elevation_m",
    "trace_start_time", "label", "split",
]

# Features of particular interest (from EDA)
KEY_FEATURES = [
    "E_crest_factor", "N_crest_factor", "Z_crest_factor",
    "E_peak_to_peak", "N_peak_to_peak", "Z_peak_to_peak",
    "E_dominant_freq", "N_dominant_freq", "Z_dominant_freq",
    "E_band_energy_1_5Hz",  "N_band_energy_1_5Hz",  "Z_band_energy_1_5Hz",
    "E_band_energy_5_10Hz", "N_band_energy_5_10Hz", "Z_band_energy_5_10Hz",
    "E_band_energy_10_20Hz","N_band_energy_10_20Hz","Z_band_energy_10_20Hz",
    "E_std", "N_std", "Z_std",
    "E_zero_crossing_rate", "N_zero_crossing_rate", "Z_zero_crossing_rate",
    "vm_rms", "vm_peak_to_peak",
]

# Shorter aliases for plot labels
SHORT_NAME = {
    "E_crest_factor": "E_crest", "N_crest_factor": "N_crest",
    "Z_crest_factor": "Z_crest",
    "E_peak_to_peak": "E_p2p",  "N_peak_to_peak": "N_p2p",
    "Z_peak_to_peak": "Z_p2p",
    "E_dominant_freq": "E_domF", "N_dominant_freq": "N_domF",
    "Z_dominant_freq": "Z_domF",
}

# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------
lines: list[str] = []

def R(text: str = "") -> None:
    print(text)
    lines.append(text)

def sep(char: str = "-", width: int = 60) -> None:
    R(char * width)

# ---------------------------------------------------------------------------
# 1. Load and join data
# ---------------------------------------------------------------------------
R("=" * 68)
R("  EARTHQUAKE GUARD — RANDOM FOREST ERROR ANALYSIS (Validation Set)")
R("=" * 68)
R()
R("[1] LOADING DATA")
sep()

preds_df = pd.read_csv(VAL_PREDS_CSV)
feats_df = pd.read_csv(VAL_FEATS_CSV)

# Join features onto predictions using trace_name
feat_cols = [c for c in feats_df.columns if c not in METADATA_COLS]
feat_subset = feats_df[["trace_name"] + feat_cols].copy()
df = preds_df.merge(feat_subset, on="trace_name", how="left")

R(f"  val_predictions.csv : {len(preds_df):,} rows")
R(f"  val_features.csv    : {len(feats_df):,} rows")
R(f"  After merge         : {len(df):,} rows  ({df['trace_name'].isna().sum()} unmatched)")
R(f"  Feature columns     : {len(feat_cols)}")

# ---------------------------------------------------------------------------
# 2. Assign prediction groups
# ---------------------------------------------------------------------------
R()
R("[2] PREDICTION GROUPS")
sep()

y_true = df["label"].values
y_pred = df["pred_rf"].values
y_prob = df["prob_eq_rf"].values

tp_mask = (y_true == 1) & (y_pred == 1)
tn_mask = (y_true == 0) & (y_pred == 0)
fp_mask = (y_true == 0) & (y_pred == 1)   # noise predicted as earthquake
fn_mask = (y_true == 1) & (y_pred == 0)   # earthquake predicted as noise

df_tp = df[tp_mask].copy().reset_index(drop=True)
df_tn = df[tn_mask].copy().reset_index(drop=True)
df_fp = df[fp_mask].copy().reset_index(drop=True)
df_fn = df[fn_mask].copy().reset_index(drop=True)

n_eq    = int((y_true == 1).sum())
n_noise = int((y_true == 0).sum())

R(f"  Total val traces: {len(df):,}   ({n_eq} EQ  +  {n_noise} noise)")
R()
R(f"  {'Group':<18} {'Count':>6}  {'% of class':>12}  {'Interpretation'}")
R(f"  {'-'*70}")
R(f"  {'TP (correct EQ)':<18} {len(df_tp):>6}  {100*len(df_tp)/n_eq:>11.1f}%  Earthquake correctly detected")
R(f"  {'TN (correct noise)':<18} {len(df_tn):>6}  {100*len(df_tn)/n_noise:>11.1f}%  Noise correctly identified")
R(f"  {'FP (false alarm)':<18} {len(df_fp):>6}  {100*len(df_fp)/n_noise:>11.1f}%  Noise misclassified as earthquake")
R(f"  {'FN (missed EQ)':<18} {len(df_fn):>6}  {100*len(df_fn)/n_eq:>11.1f}%  Earthquake misclassified as noise")

# ---------------------------------------------------------------------------
# 3. Feature statistics per group
# ---------------------------------------------------------------------------
R()
R("[3] KEY FEATURE STATISTICS BY PREDICTION GROUP")
sep()

groups = {
    "TP (Correct EQ)":   df_tp,
    "TN (Correct Noise)": df_tn,
    "FP (False Alarm)":  df_fp,
    "FN (Missed EQ)":    df_fn,
}

for feat in KEY_FEATURES:
    if feat not in df.columns:
        continue
    R(f"\n  Feature: {feat}")
    R(f"  {'Group':<22}  {'N':>5}  {'mean':>10}  {'median':>10}  {'std':>10}  {'min':>10}  {'max':>10}")
    R(f"  {'-'*82}")
    for gname, gdf in groups.items():
        if len(gdf) == 0:
            continue
        v = gdf[feat].dropna().values
        R(f"  {gname:<22}  {len(v):>5}  {np.mean(v):>10.4f}  {np.median(v):>10.4f}  "
          f"{np.std(v):>10.4f}  {np.min(v):>10.4f}  {np.max(v):>10.4f}")

# ---------------------------------------------------------------------------
# 4. High-confidence errors
# ---------------------------------------------------------------------------
R()
R("[4] HIGH-CONFIDENCE ERRORS")
sep()

# False Positives sorted by descending RF earthquake probability
df_fp_sorted = df_fp.sort_values("prob_eq_rf", ascending=False).reset_index(drop=True)
# False Negatives sorted by ascending RF earthquake probability (most confident wrong)
df_fn_sorted = df_fn.sort_values("prob_eq_rf", ascending=True).reset_index(drop=True)

R()
R("  TOP 15 FALSE POSITIVES (noise predicted as EQ with highest confidence):")
R(f"  {'#':<4} {'trace_name':<35} {'source_id':<15} {'prob_eq_rf':>10} {'Z_crest':>9} {'N_crest':>9}")
R(f"  {'-'*90}")
for i, row in df_fp_sorted.head(15).iterrows():
    z_c = row.get("Z_crest_factor", float("nan"))
    n_c = row.get("N_crest_factor", float("nan"))
    R(f"  {i+1:<4} {str(row['trace_name']):<35} {str(row.get('source_id','?')):<15} "
      f"{row['prob_eq_rf']:>10.4f} {z_c:>9.3f} {n_c:>9.3f}")

R()
R("  TOP 15 FALSE NEGATIVES (earthquakes predicted as noise with lowest EQ confidence):")
R(f"  {'#':<4} {'trace_name':<35} {'source_id':<15} {'prob_eq_rf':>10} {'Z_crest':>9} {'N_crest':>9}")
R(f"  {'-'*90}")
for i, row in df_fn_sorted.head(15).iterrows():
    z_c = row.get("Z_crest_factor", float("nan"))
    n_c = row.get("N_crest_factor", float("nan"))
    R(f"  {i+1:<4} {str(row['trace_name']):<35} {str(row.get('source_id','?')):<15} "
      f"{row['prob_eq_rf']:>10.4f} {z_c:>9.3f} {n_c:>9.3f}")

# ---------------------------------------------------------------------------
# 5. FN clustering by source_id
# ---------------------------------------------------------------------------
R()
R("[5] FALSE NEGATIVES — SOURCE_ID CLUSTERING")
sep()
R("  Are missed earthquakes concentrated in particular events?")
R()

fn_by_source = (
    df_fn.groupby("source_id")
    .agg(
        fn_count=("trace_name", "count"),
        mean_prob_eq=("prob_eq_rf", "mean"),
        mean_z_crest=("Z_crest_factor", "mean"),
    )
    .sort_values("fn_count", ascending=False)
    .reset_index()
)

# Also get total traces per source_id in validation (from full df)
val_by_source = df[df["label"] == 1].groupby("source_id").size().reset_index(name="total_traces")
fn_by_source = fn_by_source.merge(val_by_source, on="source_id", how="left")
fn_by_source["fn_rate"] = (fn_by_source["fn_count"] / fn_by_source["total_traces"]).round(3)

R(f"  Total source_ids with >=1 FN: {len(fn_by_source)}")
R(f"  Source_ids with >=2 FN:")
multi_fn = fn_by_source[fn_by_source["fn_count"] >= 2]
R(f"  {len(multi_fn)} events have 2+ missed traces")
R()
R(f"  {'source_id':<15}  {'FN count':>8}  {'of total':>8}  {'FN rate':>8}  {'mean prob_EQ':>12}  {'mean Z_crest':>12}")
R(f"  {'-'*72}")
for _, row in fn_by_source.head(20).iterrows():
    R(f"  {str(row['source_id']):<15}  {int(row['fn_count']):>8}  {int(row['total_traces']):>8}  "
      f"{row['fn_rate']:>8.2f}  {row['mean_prob_eq']:>12.4f}  {row['mean_z_crest']:>12.4f}")

# Events where ALL traces were missed (100% FN rate)
all_missed = fn_by_source[fn_by_source["fn_rate"] >= 1.0]
R()
R(f"  Events where ALL validation traces were missed: {len(all_missed)}")
if len(all_missed) > 0:
    for _, row in all_missed.iterrows():
        R(f"    source_id={row['source_id']}  traces={int(row['total_traces'])}")

# ---------------------------------------------------------------------------
# 6. FP station characteristics
# ---------------------------------------------------------------------------
R()
R("[6] FALSE POSITIVES — STATION CHARACTERISTICS")
sep()

if "station_network_code" in df_fp.columns:
    R("  Network distribution of false positives:")
    fp_net = df_fp["station_network_code"].value_counts()
    tn_net = df_tn["station_network_code"].value_counts()
    for net, cnt in fp_net.items():
        tn_cnt = tn_net.get(net, 0)
        R(f"    {net:<6}  FP={cnt}  TN={tn_cnt}")

if "station_code" in df_fp.columns:
    R()
    R("  Stations appearing in FALSE POSITIVES (top 10):")
    fp_sta = df_fp["station_code"].value_counts().head(10)
    for sta, cnt in fp_sta.items():
        R(f"    {sta:<10}  {cnt} false alarms")

R()
R("  False positive feature summary (vs True Negative):")
for feat in ["Z_crest_factor", "N_crest_factor", "E_crest_factor",
             "Z_dominant_freq", "N_dominant_freq",
             "Z_band_energy_5_10Hz", "N_band_energy_5_10Hz"]:
    if feat not in df_fp.columns:
        continue
    fp_mean = df_fp[feat].mean()
    tn_mean = df_tn[feat].mean() if len(df_tn) > 0 else float("nan")
    R(f"    {feat:<30}  FP mean={fp_mean:.4f}   TN mean={tn_mean:.4f}")

# ---------------------------------------------------------------------------
# 7. Save CSVs
# ---------------------------------------------------------------------------
R()
R("[7] SAVING CSV FILES")
sep()

df_fp.to_csv(OUT_DIR / "false_positives.csv", index=False)
df_fn.to_csv(OUT_DIR / "false_negatives.csv", index=False)
df_tp.head(200).to_csv(OUT_DIR / "true_positives_sample.csv", index=False)
df_tn.to_csv(OUT_DIR / "true_negatives_sample.csv", index=False)
fn_by_source.to_csv(OUT_DIR / "fn_by_source_id.csv", index=False)

R(f"  Saved: false_positives.csv    ({len(df_fp)} rows)")
R(f"  Saved: false_negatives.csv    ({len(df_fn)} rows)")
R(f"  Saved: true_positives_sample.csv  (200-row sample)")
R(f"  Saved: true_negatives_sample.csv  ({len(df_tn)} rows)")
R(f"  Saved: fn_by_source_id.csv    ({len(fn_by_source)} events)")

# ---------------------------------------------------------------------------
# 8. Visualizations
# ---------------------------------------------------------------------------
R()
R("[8] GENERATING VISUALIZATIONS")
sep()

GROUP_COLORS = {
    "TP": "#2ca02c",   # green
    "TN": "#1f77b4",   # blue
    "FP": "#ff7f0e",   # orange
    "FN": "#d62728",   # red
}

# -- 8.1 Prediction group bar chart --
fig, ax = plt.subplots(figsize=(6, 4))
counts = [len(df_tp), len(df_tn), len(df_fp), len(df_fn)]
labels = ["TP\n(correct EQ)", "TN\n(correct noise)", "FP\n(false alarm)", "FN\n(missed EQ)"]
colors = [GROUP_COLORS["TP"], GROUP_COLORS["TN"], GROUP_COLORS["FP"], GROUP_COLORS["FN"]]
bars = ax.bar(labels, counts, color=colors, edgecolor="black", linewidth=0.7)
for bar, cnt in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            str(cnt), ha="center", va="bottom", fontsize=10)
ax.set_title("Random Forest Prediction Groups — Validation Set",
             fontsize=11, fontweight="bold")
ax.set_ylabel("Number of traces")
ax.set_ylim(0, max(counts) * 1.12)
plt.tight_layout()
plt.savefig(OUT_DIR / "01_prediction_group_counts.png", dpi=150)
plt.close()
R("  Saved: 01_prediction_group_counts.png")

# -- 8.2 Crest factor by group (all 3 components) --
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Crest Factor Distribution by Prediction Group",
             fontsize=13, fontweight="bold")
group_dfs = {"TP": df_tp, "TN": df_tn, "FP": df_fp, "FN": df_fn}

for ax, comp in zip(axes, ["E", "N", "Z"]):
    feat = f"{comp}_crest_factor"
    data_by_group = []
    group_labels  = []
    for gkey, gdf in group_dfs.items():
        if feat in gdf.columns and len(gdf) > 0:
            data_by_group.append(gdf[feat].dropna().values)
            group_labels.append(f"{gkey}\n(n={len(gdf)})")

    bp = ax.boxplot(data_by_group, patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", markersize=2, alpha=0.4),
                    medianprops=dict(color="black", linewidth=2))
    for patch, gkey in zip(bp["boxes"], group_dfs.keys()):
        patch.set_facecolor(GROUP_COLORS[gkey])
        patch.set_alpha(0.7)
    ax.set_xticklabels(group_labels, fontsize=9)
    ax.set_title(f"Component {comp}", fontsize=11)
    ax.set_ylabel("Crest Factor")

plt.tight_layout()
plt.savefig(OUT_DIR / "02_crest_factor_by_group.png", dpi=150)
plt.close()
R("  Saved: 02_crest_factor_by_group.png")

# -- 8.3 FP feature profile (FP vs TN) --
fp_tn_feats = [
    "Z_crest_factor", "N_crest_factor", "E_crest_factor",
    "Z_dominant_freq", "N_dominant_freq", "E_dominant_freq",
    "Z_band_energy_5_10Hz", "N_band_energy_5_10Hz",
    "Z_std", "N_std",
]
fp_tn_feats = [f for f in fp_tn_feats if f in df.columns]

fig, axes = plt.subplots(2, 5, figsize=(18, 8))
fig.suptitle("False Positives vs True Negatives — Key Feature Distributions\n"
             "(FP = noise the RF predicted as earthquake)",
             fontsize=12, fontweight="bold")
for ax, feat in zip(axes.flat, fp_tn_feats):
    fp_v = df_fp[feat].dropna().values if feat in df_fp.columns else np.array([])
    tn_v = df_tn[feat].dropna().values if feat in df_tn.columns else np.array([])
    bp = ax.boxplot([fp_v, tn_v], patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", markersize=2, alpha=0.3),
                    medianprops=dict(color="black", linewidth=2))
    bp["boxes"][0].set_facecolor(GROUP_COLORS["FP"]); bp["boxes"][0].set_alpha(0.7)
    bp["boxes"][1].set_facecolor(GROUP_COLORS["TN"]); bp["boxes"][1].set_alpha(0.7)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"FP\n(n={len(fp_v)})", f"TN\n(n={len(tn_v)})"], fontsize=8)
    short = feat.replace("_band_energy_", "\nbe_").replace("_zero_crossing_rate", "\nzcr")
    ax.set_title(short, fontsize=8)
    ax.tick_params(labelsize=7)
plt.tight_layout()
plt.savefig(OUT_DIR / "03_fp_feature_profile.png", dpi=150, bbox_inches="tight")
plt.close()
R("  Saved: 03_fp_feature_profile.png")

# -- 8.4 FN feature profile (FN vs TP) --
fn_tp_feats = fp_tn_feats   # same features for comparison

fig, axes = plt.subplots(2, 5, figsize=(18, 8))
fig.suptitle("False Negatives vs True Positives — Key Feature Distributions\n"
             "(FN = earthquake the RF predicted as noise)",
             fontsize=12, fontweight="bold")
for ax, feat in zip(axes.flat, fn_tp_feats):
    fn_v = df_fn[feat].dropna().values if feat in df_fn.columns else np.array([])
    tp_v = df_tp[feat].dropna().values if feat in df_tp.columns else np.array([])
    bp = ax.boxplot([fn_v, tp_v], patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", markersize=2, alpha=0.3),
                    medianprops=dict(color="black", linewidth=2))
    bp["boxes"][0].set_facecolor(GROUP_COLORS["FN"]); bp["boxes"][0].set_alpha(0.7)
    bp["boxes"][1].set_facecolor(GROUP_COLORS["TP"]); bp["boxes"][1].set_alpha(0.7)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"FN\n(n={len(fn_v)})", f"TP\n(n={len(tp_v)})"], fontsize=8)
    short = feat.replace("_band_energy_", "\nbe_").replace("_zero_crossing_rate", "\nzcr")
    ax.set_title(short, fontsize=8)
    ax.tick_params(labelsize=7)
plt.tight_layout()
plt.savefig(OUT_DIR / "04_fn_feature_profile.png", dpi=150, bbox_inches="tight")
plt.close()
R("  Saved: 04_fn_feature_profile.png")

# -- 8.5 FN distribution by source_id (top events) --
top_fn_sources = fn_by_source.head(20)
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(range(len(top_fn_sources)),
       top_fn_sources["fn_count"].values,
       color=GROUP_COLORS["FN"], edgecolor="black", linewidth=0.5, alpha=0.8)
ax.bar(range(len(top_fn_sources)),
       top_fn_sources["total_traces"].values - top_fn_sources["fn_count"].values,
       bottom=top_fn_sources["fn_count"].values,
       color=GROUP_COLORS["TP"], edgecolor="black", linewidth=0.5, alpha=0.5,
       label="Correctly detected (TP)")
ax.set_xticks(range(len(top_fn_sources)))
ax.set_xticklabels(top_fn_sources["source_id"].astype(str).values,
                   rotation=60, ha="right", fontsize=7)
ax.set_ylabel("Number of validation traces")
ax.set_title("False Negatives by Source ID (top 20 earthquake events)\n"
             "Red = missed (FN), Green = detected (TP)",
             fontsize=11, fontweight="bold")
from matplotlib.patches import Patch
ax.legend(handles=[
    Patch(facecolor=GROUP_COLORS["FN"], label="Missed (FN)"),
    Patch(facecolor=GROUP_COLORS["TP"], alpha=0.5, label="Detected (TP)"),
], fontsize=9)
plt.tight_layout()
plt.savefig(OUT_DIR / "05_fn_source_id_distribution.png", dpi=150)
plt.close()
R("  Saved: 05_fn_source_id_distribution.png")

# -- 8.6 FP station network breakdown --
if "station_network_code" in df_fp.columns:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    # FP by network
    fp_net_counts = df_fp["station_network_code"].value_counts()
    tn_net_counts = df_tn["station_network_code"].value_counts()
    all_nets = sorted(set(list(fp_net_counts.index) + list(tn_net_counts.index)))
    x = np.arange(len(all_nets))
    w = 0.35
    axes[0].bar(x - w/2, [fp_net_counts.get(n, 0) for n in all_nets], w,
                color=GROUP_COLORS["FP"], label="FP", alpha=0.8, edgecolor="k", lw=0.5)
    axes[0].bar(x + w/2, [tn_net_counts.get(n, 0) for n in all_nets], w,
                color=GROUP_COLORS["TN"], label="TN", alpha=0.8, edgecolor="k", lw=0.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(all_nets, rotation=30, ha="right", fontsize=8)
    axes[0].set_title("FP vs TN by Network Code", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Count"); axes[0].legend(fontsize=8)

    # FP crest factor (noise that fooled the model) histogram
    axes[1].hist(df_fp["Z_crest_factor"].dropna(), bins=15,
                 color=GROUP_COLORS["FP"], alpha=0.7, edgecolor="black", lw=0.5,
                 label="FP (noise → EQ)", density=False)
    axes[1].hist(df_tn["Z_crest_factor"].dropna(), bins=15,
                 color=GROUP_COLORS["TN"], alpha=0.5, edgecolor="black", lw=0.5,
                 label="TN (noise → noise)", density=False)
    axes[1].set_xlabel("Z_crest_factor")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Z Crest Factor: FP vs TN Noise Traces", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "06_fp_station_characteristics.png", dpi=150)
    plt.close()
    R("  Saved: 06_fp_station_characteristics.png")

# -- 8.7 Probability score distributions by group --
fig, ax = plt.subplots(figsize=(9, 5))
bins = np.linspace(0, 1, 41)
for gkey, gdf in group_dfs.items():
    if len(gdf) == 0: continue
    ax.hist(gdf["prob_eq_rf"].values, bins=bins, alpha=0.5,
            color=GROUP_COLORS[gkey], label=f"{gkey} (n={len(gdf)})",
            edgecolor="none", density=True)
ax.axvline(0.5, color="black", linestyle="--", linewidth=1.2, label="threshold = 0.5")
ax.set_xlabel("RF Predicted Probability P(EQ=1)", fontsize=12)
ax.set_ylabel("Density")
ax.set_title("Predicted Probability Distributions by Group — Validation Set",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(OUT_DIR / "07_prob_distribution.png", dpi=150)
plt.close()
R("  Saved: 07_prob_distribution.png")

# -- 8.8 FN vs TP scatter: Z_crest_factor vs Z_dominant_freq --
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Missed Earthquakes (FN) vs Detected Earthquakes (TP)\n"
             "Scatter plots of top discriminating features",
             fontsize=12, fontweight="bold")

for ax, (xfeat, yfeat) in zip(axes, [
    ("Z_crest_factor", "Z_dominant_freq"),
    ("Z_crest_factor", "Z_band_energy_5_10Hz"),
]):
    if xfeat in df_tp.columns and yfeat in df_tp.columns:
        ax.scatter(df_tp[xfeat], df_tp[yfeat], c=GROUP_COLORS["TP"],
                   alpha=0.15, s=8, label=f"TP (n={len(df_tp)})")
        ax.scatter(df_fn[xfeat], df_fn[yfeat], c=GROUP_COLORS["FN"],
                   alpha=0.7, s=18, marker="x", label=f"FN (n={len(df_fn)})")
        ax.set_xlabel(xfeat, fontsize=10)
        ax.set_ylabel(yfeat, fontsize=10)
        ax.legend(fontsize=9)
        ax.set_title(f"{xfeat.split('_',1)[1]} vs {yfeat.split('_',1)[1]}", fontsize=10)

plt.tight_layout()
plt.savefig(OUT_DIR / "08_fn_vs_tp_scatter.png", dpi=150)
plt.close()
R("  Saved: 08_fn_vs_tp_scatter.png")

# ---------------------------------------------------------------------------
# 9. Summary section
# ---------------------------------------------------------------------------
R()
R("[9] SUMMARY FINDINGS")
sep("=", 68)

R()
R("  FALSE POSITIVES (noise misclassified as earthquake):")
R(f"    Count        : {len(df_fp)} of {n_noise} noise traces ({100*len(df_fp)/n_noise:.1f}%)")
if "Z_crest_factor" in df_fp.columns:
    fp_cf_mean = df_fp["Z_crest_factor"].mean()
    tn_cf_mean = df_tn["Z_crest_factor"].mean() if len(df_tn) > 0 else float("nan")
    R(f"    Z_crest mean : FP={fp_cf_mean:.3f}  TN={tn_cf_mean:.3f}  "
      f"(FP noise has higher crest factor than correctly-identified noise)")

R()
R("  FALSE NEGATIVES (earthquakes misclassified as noise):")
R(f"    Count        : {len(df_fn)} of {n_eq} EQ traces ({100*len(df_fn)/n_eq:.1f}%)")
if "Z_crest_factor" in df_fn.columns:
    fn_cf_mean = df_fn["Z_crest_factor"].mean()
    tp_cf_mean = df_tp["Z_crest_factor"].mean()
    R(f"    Z_crest mean : FN={fn_cf_mean:.3f}  TP={tp_cf_mean:.3f}  "
      f"(missed EQ have lower crest factor — weaker impulsive arrivals)")
R(f"    Unique source_ids with FN : {df_fn['source_id'].nunique()}")
R(f"    Events with ALL traces missed : {len(all_missed)}")

# ---------------------------------------------------------------------------
# 10. Write report
# ---------------------------------------------------------------------------
report_text = "\n".join(lines)
with open(OUT_DIR / "error_analysis_report.txt", "w", encoding="utf-8") as f:
    f.write(report_text)
R()
R(f"  Report saved: error_analysis_report.txt")
R(f"  All outputs : {OUT_DIR}")
R("=" * 68)
