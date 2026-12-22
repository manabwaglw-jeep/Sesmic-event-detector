"""
feature_analysis.py
====================
Exploratory analysis of the INSTANCE feature matrix (TRAINING SET ONLY).

Outputs
-------
backend/data/processed/feature_analysis/
    feature_summary.csv          — per-class statistics for every feature
    feature_correlations.csv     — full feature-to-feature correlation matrix
    high_correlations.csv        — correlated pairs with |r| >= 0.90
    effect_sizes.csv             — Cohen's d per feature (separation statistic)
    suspicious_features.csv      — nearly-constant / redundant flags
    feature_analysis_report.txt  — human-readable text report
    01_class_distribution.png
    02_top_features_boxplot.png
    03_freq_features_violin.png
    04_band_energy_boxplot.png
    05_dominant_freq_hist.png
    06_correlation_heatmap.png
"""

import sys
import warnings
from pathlib import Path
from io import StringIO

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent
TRAIN_CSV   = BACKEND_DIR / "data" / "processed" / "instance_features" / "train_features.csv"
VAL_CSV     = BACKEND_DIR / "data" / "processed" / "instance_features" / "val_features.csv"
TEST_CSV    = BACKEND_DIR / "data" / "processed" / "instance_features" / "test_features.csv"
OUT_DIR     = BACKEND_DIR / "data" / "processed" / "feature_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METADATA_COLS = [
    "trace_name", "source_id", "station_network_code", "station_code",
    "station_location_code", "station_channels",
    "station_latitude_deg", "station_longitude_deg", "station_elevation_m",
    "trace_start_time", "label", "split",
]

HIGH_CORR_THRESHOLD = 0.90
NEAR_CONSTANT_CV_THRESHOLD = 0.01   # coefficient of variation < 1% → flagged
OUTLIER_IQR_MULTIPLIER = 10.0       # fence = median ± 10×IQR → flagged as extreme

# ---------------------------------------------------------------------------
# Helper: collect report lines
# ---------------------------------------------------------------------------
report_lines: list[str] = []

def report(text: str = "") -> None:
    print(text)
    report_lines.append(text)

# ---------------------------------------------------------------------------
# 1. Load and validate
# ---------------------------------------------------------------------------
report("=" * 72)
report("  EARTHQUAKE GUARD — FEATURE VALIDATION & EXPLORATORY ANALYSIS")
report("  Training set only.  Date: feature_analysis.py")
report("=" * 72)

report("\n[1] LOADING DATA")
report("-" * 50)

df_train = pd.read_csv(TRAIN_CSV)
report(f"  train_features.csv loaded:  {df_train.shape[0]:,} rows × {df_train.shape[1]} columns")

# Identify feature vs metadata columns
feat_cols = [c for c in df_train.columns if c not in METADATA_COLS]
meta_cols_present = [c for c in METADATA_COLS if c in df_train.columns]

n_eq    = int((df_train["label"] == 1).sum())
n_noise = int((df_train["label"] == 0).sum())
report(f"  Earthquake traces : {n_eq:,}  (label = 1)")
report(f"  Noise traces      : {n_noise:,}  (label = 0)")
report(f"  Metadata columns  : {len(meta_cols_present)}")
report(f"  Feature columns   : {len(feat_cols)}")

# dtype check
report("\n  Feature data types:")
dtype_counts: dict[str, int] = {}
for c in feat_cols:
    dt = str(df_train[c].dtype)
    dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
for dt, cnt in dtype_counts.items():
    report(f"    {dt}: {cnt} features")

# NaN / Inf check
nan_total = int(df_train[feat_cols].isna().sum().sum())
inf_total = int(np.isinf(df_train[feat_cols].select_dtypes("number")).sum().sum())
report(f"\n  NaN values in features : {nan_total}")
report(f"  Inf values in features : {inf_total}")
if nan_total == 0 and inf_total == 0:
    report("  [PASS] Feature matrix is clean (no NaN or Inf).")
else:
    report("  [WARN] Non-finite values detected — review required.")

# Sanity check val and test row counts only
for split_name, split_csv in [("val", VAL_CSV), ("test", TEST_CSV)]:
    tmp = pd.read_csv(split_csv)
    tmp_feat = [c for c in tmp.columns if c not in METADATA_COLS]
    nan_c = int(tmp[tmp_feat].isna().sum().sum())
    inf_c = int(np.isinf(tmp[tmp_feat].select_dtypes("number")).sum().sum())
    report(f"  Sanity check [{split_name}]: {len(tmp):,} rows, NaN={nan_c}, Inf={inf_c}")

report(f"\n  Feature names ({len(feat_cols)}):")
for i, f in enumerate(feat_cols, 1):
    report(f"    {i:>3}. {f}")

# ---------------------------------------------------------------------------
# 2. Per-class statistics
# ---------------------------------------------------------------------------
report("\n[2] PER-CLASS STATISTICS (train set)")
report("-" * 50)

df_eq    = df_train[df_train["label"] == 1][feat_cols]
df_noise = df_train[df_train["label"] == 0][feat_cols]

stat_rows = []
for col in feat_cols:
    eq_vals    = df_eq[col].dropna().values.astype(float)
    noise_vals = df_noise[col].dropna().values.astype(float)
    stat_rows.append({
        "feature":     col,
        "eq_mean":     float(np.mean(eq_vals)),
        "eq_median":   float(np.median(eq_vals)),
        "eq_std":      float(np.std(eq_vals, ddof=1)),
        "eq_min":      float(np.min(eq_vals)),
        "eq_max":      float(np.max(eq_vals)),
        "noise_mean":  float(np.mean(noise_vals)),
        "noise_median":float(np.median(noise_vals)),
        "noise_std":   float(np.std(noise_vals, ddof=1)),
        "noise_min":   float(np.min(noise_vals)),
        "noise_max":   float(np.max(noise_vals)),
    })

stats_df = pd.DataFrame(stat_rows)
stats_df.to_csv(OUT_DIR / "feature_summary.csv", index=False)
report(f"  Saved: feature_summary.csv  ({len(stats_df)} rows)")

# ---------------------------------------------------------------------------
# 3. Effect sizes (Cohen's d)
# ---------------------------------------------------------------------------
report("\n[3] UNIVARIATE SEPARATION — COHEN'S d")
report("-" * 50)
report("  Interpretation: Cohen's d = (mu_EQ - mu_noise) / pooled_std")
report("  |d| < 0.2: negligible   0.2–0.5: small   0.5–0.8: medium   >0.8: large")

effect_rows = []
for col in feat_cols:
    eq_v    = df_eq[col].dropna().values.astype(float)
    noise_v = df_noise[col].dropna().values.astype(float)

    n1, n2  = len(eq_v), len(noise_v)
    mean1, mean2 = np.mean(eq_v), np.mean(noise_v)
    var1,  var2  = np.var(eq_v,  ddof=1), np.var(noise_v, ddof=1)

    # Pooled standard deviation (Hedges' pooled form)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    cohens_d   = (mean1 - mean2) / pooled_std if pooled_std > 0 else 0.0

    # Mann-Whitney U p-value (robust rank-based test, no normality assumption)
    try:
        u_stat, p_val = stats.mannwhitneyu(eq_v, noise_v, alternative="two-sided")
    except Exception:
        u_stat, p_val = np.nan, np.nan

    size_label = (
        "large"    if abs(cohens_d) >= 0.8 else
        "medium"   if abs(cohens_d) >= 0.5 else
        "small"    if abs(cohens_d) >= 0.2 else
        "negligible"
    )
    effect_rows.append({
        "feature":          col,
        "cohens_d":         round(float(cohens_d), 4),
        "abs_cohens_d":     round(abs(float(cohens_d)), 4),
        "effect_size":      size_label,
        "mann_whitney_p":   float(p_val) if not np.isnan(p_val) else None,
    })

effect_df = pd.DataFrame(effect_rows).sort_values("abs_cohens_d", ascending=False)
effect_df.to_csv(OUT_DIR / "effect_sizes.csv", index=False)
report(f"\n  Top 15 most separating features (|Cohen's d|):")
for _, row in effect_df.head(15).iterrows():
    report(f"    {row['feature']:<35}  d = {row['cohens_d']:+.3f}  ({row['effect_size']})")

report(f"\n  Bottom 10 least separating features:")
for _, row in effect_df.tail(10).iterrows():
    report(f"    {row['feature']:<35}  d = {row['cohens_d']:+.3f}  ({row['effect_size']})")

large_sep  = effect_df[effect_df["effect_size"] == "large"]
medium_sep = effect_df[effect_df["effect_size"] == "medium"]
small_sep  = effect_df[effect_df["effect_size"] == "small"]
neg_sep    = effect_df[effect_df["effect_size"] == "negligible"]
report(f"\n  Summary: {len(large_sep)} large | {len(medium_sep)} medium | "
       f"{len(small_sep)} small | {len(neg_sep)} negligible effect sizes")
report(f"  Saved: effect_sizes.csv")

# ---------------------------------------------------------------------------
# 4. Correlation analysis
# ---------------------------------------------------------------------------
report("\n[4] FEATURE CORRELATIONS")
report("-" * 50)

corr_matrix = df_train[feat_cols].corr(method="pearson")
corr_matrix.to_csv(OUT_DIR / "feature_correlations.csv")
report(f"  Full {len(feat_cols)}×{len(feat_cols)} Pearson correlation matrix saved.")

# Find high-correlation pairs (upper triangle only, excluding diagonal)
high_corr_pairs = []
for i in range(len(feat_cols)):
    for j in range(i + 1, len(feat_cols)):
        r = corr_matrix.iloc[i, j]
        if abs(r) >= HIGH_CORR_THRESHOLD:
            high_corr_pairs.append({
                "feature_a": feat_cols[i],
                "feature_b": feat_cols[j],
                "pearson_r": round(float(r), 4),
                "abs_r":     round(abs(float(r)), 4),
            })

high_corr_df = pd.DataFrame(high_corr_pairs).sort_values("abs_r", ascending=False)
high_corr_df.to_csv(OUT_DIR / "high_correlations.csv", index=False)

report(f"\n  Correlated pairs with |r| >= {HIGH_CORR_THRESHOLD}:  {len(high_corr_df)}")
if len(high_corr_df) > 0:
    for _, row in high_corr_df.iterrows():
        report(f"    r = {row['pearson_r']:+.4f}   {row['feature_a']}  <->  {row['feature_b']}")
else:
    report("  None found.")

# ---------------------------------------------------------------------------
# 5. Suspicious feature checks
# ---------------------------------------------------------------------------
report("\n[5] SUSPICIOUS FEATURE CHECKS")
report("-" * 50)

suspicious_rows = []

for col in feat_cols:
    vals = df_train[col].dropna().values.astype(float)
    overall_mean = np.mean(vals)
    overall_std  = np.std(vals, ddof=1)
    overall_cv   = overall_std / abs(overall_mean) if abs(overall_mean) > 0 else np.inf
    median_val   = np.median(vals)
    q1           = np.percentile(vals, 25)
    q3           = np.percentile(vals, 75)
    iqr          = q3 - q1
    fence_lo     = median_val - OUTLIER_IQR_MULTIPLIER * iqr
    fence_hi     = median_val + OUTLIER_IQR_MULTIPLIER * iqr
    n_extreme    = int(np.sum((vals < fence_lo) | (vals > fence_hi)))
    pct_extreme  = 100.0 * n_extreme / len(vals)

    # Near-constant: CV < threshold
    is_near_constant = (overall_cv < NEAR_CONSTANT_CV_THRESHOLD)

    # Extreme outliers: >1% of values outside 10×IQR fence
    has_extreme_outliers = (pct_extreme > 1.0)

    # Negligible separation (Cohen's d < 0.2)
    d_val = float(effect_df[effect_df["feature"] == col]["abs_cohens_d"].values[0])
    has_low_separation = (d_val < 0.2)

    suspicious_rows.append({
        "feature":           col,
        "cv":                round(float(overall_cv), 4),
        "near_constant":     is_near_constant,
        "n_extreme_outliers":n_extreme,
        "pct_extreme":       round(pct_extreme, 2),
        "has_extreme_outliers": has_extreme_outliers,
        "abs_cohens_d":      round(d_val, 4),
        "low_separation":    has_low_separation,
        "any_flag":          is_near_constant or has_extreme_outliers or has_low_separation,
    })

suspicious_df = pd.DataFrame(suspicious_rows)
suspicious_df.to_csv(OUT_DIR / "suspicious_features.csv", index=False)

flagged = suspicious_df[suspicious_df["any_flag"]]
near_const = suspicious_df[suspicious_df["near_constant"]]
extreme_out = suspicious_df[suspicious_df["has_extreme_outliers"]]
low_sep = suspicious_df[suspicious_df["low_separation"]]

report(f"  Near-constant features (CV < {NEAR_CONSTANT_CV_THRESHOLD}):  {len(near_const)}")
for _, row in near_const.iterrows():
    report(f"    {row['feature']:<35}  CV = {row['cv']:.4f}")

report(f"\n  Features with extreme outliers (>1% beyond 10×IQR):  {len(extreme_out)}")
for _, row in extreme_out.head(15).iterrows():
    report(f"    {row['feature']:<35}  {row['n_extreme_outliers']} outliers ({row['pct_extreme']:.1f}%)")

report(f"\n  Low-separation features (|d| < 0.2):  {len(low_sep)}")
for _, row in low_sep.iterrows():
    report(f"    {row['feature']:<35}  |d| = {row['abs_cohens_d']:.4f}")

report(f"\n  Saved: suspicious_features.csv")

# ---------------------------------------------------------------------------
# 6. 1–20 Hz filter analysis
# ---------------------------------------------------------------------------
report("\n[6] FILTER CHOICE ANALYSIS (1 – 20 Hz)")
report("-" * 50)

for comp in ("E", "N", "Z"):
    dom_col = f"{comp}_dominant_freq"
    band_cols = [f"{comp}_band_energy_1_5Hz", f"{comp}_band_energy_5_10Hz",
                 f"{comp}_band_energy_10_20Hz"]
    total_col = f"{comp}_total_spectral_power"

    report(f"\n  Component: {comp}")

    for label_val, label_name in [(1, "EQ"), (0, "Noise")]:
        subset = df_train[df_train["label"] == label_val]
        dom_vals = subset[dom_col].values
        total_power = subset[total_col].values

        report(f"    [{label_name}]  dominant_freq: "
               f"mean={np.mean(dom_vals):.2f} Hz  "
               f"median={np.median(dom_vals):.2f} Hz  "
               f"[{np.percentile(dom_vals,5):.2f}, {np.percentile(dom_vals,95):.2f}] Hz (5–95 pct)")

        for bc in band_cols:
            band_power = subset[bc].values
            # Fraction of total spectral power in this band
            frac = band_power / np.where(total_power > 0, total_power, np.nan)
            report(f"      {bc:<40}  mean frac = {np.nanmean(frac)*100:.1f}%  "
                   f"std = {np.nanstd(frac)*100:.1f}%")

# Check if any band is nearly always zero
report("\n  Band energy near-zero check (fraction of traces where band < 1% of total):")
for comp in ("E", "N", "Z"):
    total_col = f"{comp}_total_spectral_power"
    for lo, hi in [(1, 5), (5, 10), (10, 20)]:
        bc = f"{comp}_band_energy_{lo}_{hi}Hz"
        total_power = df_train[total_col].values
        band_power  = df_train[bc].values
        frac = band_power / np.where(total_power > 0, total_power, np.nan)
        pct_near_zero = float(np.nanmean(frac < 0.01)) * 100
        report(f"    {bc:<40}  {pct_near_zero:.1f}% of traces have < 1% of total power here")

# ---------------------------------------------------------------------------
# 7. Visualizations
# ---------------------------------------------------------------------------
report("\n[7] GENERATING VISUALIZATIONS")
report("-" * 50)
COLORS = {"EQ": "#d62728", "Noise": "#1f77b4"}

# -- 7.1 Class distribution --
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["Earthquake (1)", "Noise (0)"], [n_eq, n_noise],
       color=["#d62728", "#1f77b4"], edgecolor="black", linewidth=0.8)
ax.set_title("Class Distribution — Training Set", fontsize=13, fontweight="bold")
ax.set_ylabel("Number of traces")
for i, v in enumerate([n_eq, n_noise]):
    ax.text(i, v + 30, f"{v:,}", ha="center", fontsize=10)
ax.set_ylim(0, max(n_eq, n_noise) * 1.12)
plt.tight_layout()
plt.savefig(OUT_DIR / "01_class_distribution.png", dpi=150)
plt.close()
report("  Saved: 01_class_distribution.png")

# -- 7.2 Top-16 features boxplot (by |Cohen's d|) --
top_feats = list(effect_df.head(16)["feature"])
fig, axes = plt.subplots(4, 4, figsize=(18, 14))
fig.suptitle("Top 16 Most Separating Features — Boxplots (Training Set)",
             fontsize=14, fontweight="bold", y=1.01)

for ax, feat in zip(axes.flat, top_feats):
    eq_v    = df_eq[feat].dropna().values
    noise_v = df_noise[feat].dropna().values

    d_val = float(effect_df[effect_df["feature"] == feat]["cohens_d"].values[0])

    bp = ax.boxplot(
        [eq_v, noise_v],
        patch_artist=True,
        showfliers=False,         # suppress flier dots for readability
        widths=0.5,
        medianprops=dict(color="black", linewidth=2),
    )
    bp["boxes"][0].set_facecolor("#ffaaaa")
    bp["boxes"][1].set_facecolor("#aad4ff")
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["EQ", "Noise"], fontsize=9)
    short_name = feat.replace("_band_energy_", "\nband_")
    ax.set_title(f"{short_name}\n(d={d_val:+.2f})", fontsize=8)
    ax.tick_params(labelsize=7)

plt.tight_layout()
plt.savefig(OUT_DIR / "02_top_features_boxplot.png", dpi=150, bbox_inches="tight")
plt.close()
report("  Saved: 02_top_features_boxplot.png")

# -- 7.3 Dominant frequency distributions (violin) --
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Dominant Frequency Distribution by Component — EQ vs Noise",
             fontsize=13, fontweight="bold")
for ax, comp in zip(axes, ("E", "N", "Z")):
    col = f"{comp}_dominant_freq"
    eq_v    = df_eq[col].values
    noise_v = df_noise[col].values

    parts = ax.violinplot([eq_v, noise_v], positions=[1, 2],
                          showmedians=True, showextrema=True)
    parts["bodies"][0].set_facecolor("#d62728"); parts["bodies"][0].set_alpha(0.5)
    parts["bodies"][1].set_facecolor("#1f77b4"); parts["bodies"][1].set_alpha(0.5)
    parts["cmedians"].set_color("black")

    ax.set_title(f"Component {comp}", fontsize=11)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["EQ", "Noise"])
    ax.set_ylabel("Dominant Frequency (Hz)")
    ax.set_xlabel("")

plt.tight_layout()
plt.savefig(OUT_DIR / "03_dominant_freq_violin.png", dpi=150)
plt.close()
report("  Saved: 03_dominant_freq_violin.png")

# -- 7.4 Band energy distributions (stacked bar of mean fraction) --
band_labels = ["1–5 Hz", "5–10 Hz", "10–20 Hz"]
band_suffixes = ["band_energy_1_5Hz", "band_energy_5_10Hz", "band_energy_10_20Hz"]
comp_list = ["E", "N", "Z"]

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Mean Band-Energy Fraction (proportion of total passband power)",
             fontsize=13, fontweight="bold")

for ax, comp in zip(axes, comp_list):
    total_col = f"{comp}_total_spectral_power"
    fracs_eq, fracs_noise = [], []
    for bs in band_suffixes:
        bc = f"{comp}_{bs}"
        tp_eq    = df_eq[total_col].values
        tp_noise = df_noise[total_col].values
        frac_eq  = np.nanmean(df_eq[bc].values / np.where(tp_eq > 0, tp_eq, np.nan)) * 100
        frac_no  = np.nanmean(df_noise[bc].values / np.where(tp_noise > 0, tp_noise, np.nan)) * 100
        fracs_eq.append(frac_eq)
        fracs_noise.append(frac_no)

    x = np.arange(len(band_labels))
    w = 0.35
    ax.bar(x - w/2, fracs_eq,    w, label="EQ",    color="#d62728", alpha=0.8, edgecolor="k", lw=0.6)
    ax.bar(x + w/2, fracs_noise, w, label="Noise", color="#1f77b4", alpha=0.8, edgecolor="k", lw=0.6)
    ax.set_title(f"Component {comp}", fontsize=11)
    ax.set_xticks(x); ax.set_xticklabels(band_labels, fontsize=9)
    ax.set_ylabel("% of total spectral power")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUT_DIR / "04_band_energy_fractions.png", dpi=150)
plt.close()
report("  Saved: 04_band_energy_fractions.png")

# -- 7.5 Dominant freq histogram (pooled, both classes, Z component) --
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Dominant Frequency Histograms (EQ vs Noise)", fontsize=13, fontweight="bold")
bins = np.linspace(1, 20, 40)
for ax, comp in zip(axes, comp_list):
    col = f"{comp}_dominant_freq"
    ax.hist(df_eq[col], bins=bins, alpha=0.6, color="#d62728", label="EQ",    density=True)
    ax.hist(df_noise[col], bins=bins, alpha=0.6, color="#1f77b4", label="Noise", density=True)
    ax.set_title(f"Component {comp}", fontsize=11)
    ax.set_xlabel("Dominant Frequency (Hz)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUT_DIR / "05_dominant_freq_histogram.png", dpi=150)
plt.close()
report("  Saved: 05_dominant_freq_histogram.png")

# -- 7.6 Correlation heatmap --
fig, ax = plt.subplots(figsize=(18, 16))
corr_vals = corr_matrix.values

im = ax.imshow(corr_vals, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Pearson r")
ax.set_xticks(range(len(feat_cols)))
ax.set_yticks(range(len(feat_cols)))
ax.set_xticklabels(feat_cols, rotation=90, fontsize=5.5)
ax.set_yticklabels(feat_cols, fontsize=5.5)
ax.set_title("Feature Correlation Heatmap (Training Set)", fontsize=13, fontweight="bold", pad=14)
plt.tight_layout()
plt.savefig(OUT_DIR / "06_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
report("  Saved: 06_correlation_heatmap.png")

# ---------------------------------------------------------------------------
# 8. Final summary in report
# ---------------------------------------------------------------------------
report("\n[8] READINESS ASSESSMENT")
report("-" * 50)

report(f"\n  Total features validated : {len(feat_cols)}")
report(f"  All finite?              : {'YES' if nan_total == 0 and inf_total == 0 else 'NO'}")
report(f"  Near-constant features   : {len(near_const)}")
report(f"  Features w/ ext. outliers: {len(extreme_out)}")
report(f"  Low-separation features  : {len(low_sep)}")

report(f"\n  Most separating features (|d| >= 0.8 = 'large'):")
for _, row in effect_df[effect_df["effect_size"] == "large"].iterrows():
    report(f"    {row['feature']:<35}  |d| = {row['abs_cohens_d']:.3f}")

report(f"\n  High-correlation groups (|r| >= {HIGH_CORR_THRESHOLD}):")
if len(high_corr_df) > 0:
    for _, row in high_corr_df.iterrows():
        report(f"    r = {row['pearson_r']:+.4f}   {row['feature_a']}  <->  {row['feature_b']}")
else:
    report("    None.")

# ---------------------------------------------------------------------------
# 9. Save text report
# ---------------------------------------------------------------------------
report_text = "\n".join(report_lines)
with open(OUT_DIR / "feature_analysis_report.txt", "w", encoding="utf-8") as f:
    f.write(report_text)

print("\n  Report saved: feature_analysis_report.txt")
print(f"\n  All outputs in: {OUT_DIR}")
