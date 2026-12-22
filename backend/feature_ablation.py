"""
feature_ablation.py
====================
Feature-ablation experiment on the INSTANCE Random Forest pipeline.

Four experiments with identical RF hyperparameters and the same
event-level train/val split. Only the feature subset changes.

Experiments
-----------
1. TIME_DOMAIN    — 22 features: amplitude, shape, and crossing statistics
2. FREQ_DOMAIN    — 18 features: spectral features only
3. CREST_ONLY     — 3 features:  E/N/Z crest_factor
4. COMBINED       — 41 features: same as the validated baseline

RF config (identical across all experiments)
--------------------------------------------
    n_estimators   = 300
    max_depth      = None  (full trees)
    min_samples_leaf = 2
    class_weight   = "balanced"
    random_state   = 42
    n_jobs         = -1

NO test set is used. NO thresholds are tuned. NO preprocessing changed.

Outputs
-------
backend/data/processed/feature_ablation/
    ablation_results.csv
    ablation_report.txt
    confusion_matrix_<experiment>.png  (x4)
    roc_curves_all.png
    comparison_bar_chart.png
"""

import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

FEATURES_DIR = BACKEND_DIR / "data" / "processed" / "instance_features"
OUT_DIR      = BACKEND_DIR / "data" / "processed" / "feature_ablation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = FEATURES_DIR / "train_features.csv"
VAL_CSV   = FEATURES_DIR / "val_features.csv"

METADATA_COLS = [
    "trace_name", "source_id", "station_network_code", "station_code",
    "station_location_code", "station_channels",
    "station_latitude_deg", "station_longitude_deg", "station_elevation_m",
    "trace_start_time", "label", "split",
]
TARGET_COL = "label"
RANDOM_SEED = 42
POS_LABEL = 1

# ---------------------------------------------------------------------------
# Feature group definitions
# ---------------------------------------------------------------------------

# Removed from ALL experiments (exact duplicates of *_std after demeaning)
ALWAYS_DROP = ["E_rms", "N_rms", "Z_rms"]

TIME_DOMAIN_FEATS = []
for comp in ("E", "N", "Z"):
    TIME_DOMAIN_FEATS += [
        f"{comp}_mean", f"{comp}_std",
        f"{comp}_min",  f"{comp}_max",
        f"{comp}_peak_to_peak", f"{comp}_crest_factor",
        f"{comp}_zero_crossing_rate",
    ]
TIME_DOMAIN_FEATS += ["vm_rms", "vm_peak_to_peak"]

FREQ_DOMAIN_FEATS = []
for comp in ("E", "N", "Z"):
    FREQ_DOMAIN_FEATS += [
        f"{comp}_dominant_freq",
        f"{comp}_spectral_centroid",
        f"{comp}_total_spectral_power",
        f"{comp}_band_energy_1_5Hz",
        f"{comp}_band_energy_5_10Hz",
        f"{comp}_band_energy_10_20Hz",
    ]

CREST_ONLY_FEATS = ["E_crest_factor", "N_crest_factor", "Z_crest_factor"]

# COMBINED = all available features minus the always-dropped duplicates
# (resolved after loading the CSV)

EXPERIMENTS = {
    "TIME_DOMAIN":  TIME_DOMAIN_FEATS,
    "FREQ_DOMAIN":  FREQ_DOMAIN_FEATS,
    "CREST_ONLY":   CREST_ONLY_FEATS,
    "COMBINED":     None,   # filled after CSV load
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def get_X_y(df: pd.DataFrame, feat_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X = df[feat_list].values.astype(np.float64)
    y = df[TARGET_COL].values.astype(int)
    return X, y


def train_rf(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    return rf


def evaluate(y_true, y_pred, y_prob, name: str) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "experiment":  name,
        "accuracy":    round(accuracy_score(y_true, y_pred), 4),
        "precision":   round(precision_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0), 4),
        "recall":      round(recall_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0), 4),
        "f1":          round(f1_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0), 4),
        "roc_auc":     round(roc_auc_score(y_true, y_prob), 4),
        "TP":          int(tp), "TN": int(tn),
        "FP":          int(fp), "FN": int(fn),
        "cm":          cm.tolist(),
    }


def plot_cm(cm_list: list, name: str, out_path: Path) -> None:
    disp = ConfusionMatrixDisplay(
        confusion_matrix=np.array(cm_list),
        display_labels=["Noise (0)", "EQ (1)"],
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format="d")
    ax.set_title(f"Confusion Matrix — {name}\n(Validation Set)",
                 fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------
lines: list[str] = []

def R(text: str = "") -> None:
    print(text)
    lines.append(text)

def sep(char: str = "-", w: int = 70) -> None:
    R(char * w)

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
R("=" * 70)
R("  EARTHQUAKE GUARD — FEATURE ABLATION EXPERIMENT")
R("=" * 70)
R()
R("[1] LOADING DATA")
sep()

df_train = load_data(TRAIN_CSV)
df_val   = load_data(VAL_CSV)

all_feat_cols = [
    c for c in df_train.columns
    if c not in METADATA_COLS and c not in ALWAYS_DROP
]
EXPERIMENTS["COMBINED"] = all_feat_cols

n_train_eq    = int((df_train[TARGET_COL] == 1).sum())
n_train_noise = int((df_train[TARGET_COL] == 0).sum())
n_val_eq      = int((df_val[TARGET_COL]   == 1).sum())
n_val_noise   = int((df_val[TARGET_COL]   == 0).sum())

R(f"  Train: {len(df_train):,}  ({n_train_eq:,} EQ + {n_train_noise:,} noise)")
R(f"  Val  : {len(df_val):,}  ({n_val_eq:,} EQ + {n_val_noise:,} noise)")
R()
R("  Experiment feature counts:")
for exp_name, feat_list in EXPERIMENTS.items():
    R(f"    {exp_name:<16} {len(feat_list):>3} features")

# Validate all requested features exist in the CSVs
for exp_name, feat_list in EXPERIMENTS.items():
    missing = [f for f in feat_list if f not in df_train.columns]
    if missing:
        raise ValueError(f"[{exp_name}] Features missing from CSV: {missing}")
R()
R("  All feature names validated — no missing columns.")

# ---------------------------------------------------------------------------
# Run experiments
# ---------------------------------------------------------------------------
R()
R("[2] RUNNING EXPERIMENTS")
sep()

results: list[dict] = []
roc_data: dict[str, tuple] = {}   # name -> (fpr, tpr, auc)

y_val = df_val[TARGET_COL].values.astype(int)

for exp_name, feat_list in EXPERIMENTS.items():
    R()
    R(f"  --- {exp_name} ({len(feat_list)} features) ---")

    X_train, y_train = get_X_y(df_train, feat_list)
    X_val,   _       = get_X_y(df_val,   feat_list)

    t0 = time.perf_counter()
    rf = train_rf(X_train, y_train)
    train_time = time.perf_counter() - t0

    y_pred = rf.predict(X_val)
    y_prob = rf.predict_proba(X_val)[:, 1]

    metrics = evaluate(y_val, y_pred, y_prob, exp_name)
    metrics["n_features"]   = len(feat_list)
    metrics["train_time_s"] = round(train_time, 3)
    results.append(metrics)

    fpr, tpr, _ = roc_curve(y_val, y_prob, pos_label=1)
    roc_data[exp_name] = (fpr, tpr, metrics["roc_auc"])

    R(f"    Accuracy  : {metrics['accuracy']:.4f}")
    R(f"    Precision : {metrics['precision']:.4f}")
    R(f"    Recall    : {metrics['recall']:.4f}")
    R(f"    F1        : {metrics['f1']:.4f}")
    R(f"    ROC-AUC   : {metrics['roc_auc']:.4f}")
    R(f"    TP={metrics['TP']}  FP={metrics['FP']}  FN={metrics['FN']}  TN={metrics['TN']}")
    R(f"    Train time: {train_time:.2f}s")
    R()
    R("    Classification Report:")
    rpt = classification_report(
        y_val, y_pred,
        target_names=["Noise (0)", "EQ (1)"],
        zero_division=0,
    )
    for line in rpt.split("\n"):
        R(f"      {line}")

    # Confusion matrix plot
    plot_cm(
        metrics["cm"], exp_name,
        OUT_DIR / f"confusion_matrix_{exp_name.lower()}.png",
    )
    R(f"    Saved: confusion_matrix_{exp_name.lower()}.png")

# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------
R()
R("[3] SIDE-BY-SIDE COMPARISON TABLE")
sep("=", 70)
R()

metrics_to_show = [
    ("n_features",   "N features"),
    ("accuracy",     "Accuracy"),
    ("precision",    "Precision (EQ=1)"),
    ("recall",       "Recall (EQ=1)"),
    ("f1",           "F1-score (EQ=1)"),
    ("roc_auc",      "ROC-AUC"),
    ("TP",           "TP"),
    ("TN",           "TN"),
    ("FP",           "FP"),
    ("FN",           "FN (missed EQ)"),
    ("train_time_s", "Train time (s)"),
]

col_w = 18
header = f"  {'Metric':<20}" + "".join(f"{r['experiment']:>{col_w}}" for r in results)
R(header)
sep("-", len(header) - 2)
for key, label in metrics_to_show:
    row = f"  {label:<20}"
    for r in results:
        val = r[key]
        if isinstance(val, float):
            row += f"{val:>{col_w}.4f}"
        else:
            row += f"{val:>{col_w}}"
    R(row)

# ---------------------------------------------------------------------------
# Save results CSV
# ---------------------------------------------------------------------------
results_df = pd.DataFrame([
    {k: v for k, v in r.items() if k != "cm"} for r in results
])
results_df.to_csv(OUT_DIR / "ablation_results.csv", index=False)
R()
R(f"  Saved: ablation_results.csv")

# ---------------------------------------------------------------------------
# ROC curves — all experiments on one plot
# ---------------------------------------------------------------------------
COLORS_EXP = {
    "TIME_DOMAIN":  "#d62728",
    "FREQ_DOMAIN":  "#1f77b4",
    "CREST_ONLY":   "#ff7f0e",
    "COMBINED":     "#2ca02c",
}
LINESTYLES = {
    "TIME_DOMAIN": "-",
    "FREQ_DOMAIN": "--",
    "CREST_ONLY":  ":",
    "COMBINED":    "-.",
}

fig, ax = plt.subplots(figsize=(8, 7))
for exp_name, (fpr, tpr, auc_score) in roc_data.items():
    n_feat = next(r["n_features"] for r in results if r["experiment"] == exp_name)
    ax.plot(
        fpr, tpr,
        color=COLORS_EXP[exp_name],
        lw=2,
        linestyle=LINESTYLES[exp_name],
        label=f"{exp_name} ({n_feat} feats, AUC={auc_score:.4f})",
    )
ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Random baseline (AUC=0.50)")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate (Recall)", fontsize=12)
ax.set_title("Feature Ablation — ROC Curves (Validation Set)\nPositive class: Earthquake = 1",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=9)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
plt.tight_layout()
plt.savefig(OUT_DIR / "roc_curves_all.png", dpi=150)
plt.close()
R(f"  Saved: roc_curves_all.png")

# ---------------------------------------------------------------------------
# Comparison bar chart (key metrics)
# ---------------------------------------------------------------------------
bar_metrics  = ["recall", "precision", "f1", "roc_auc"]
bar_labels   = ["Recall (EQ)", "Precision (EQ)", "F1 (EQ)", "ROC-AUC"]
exp_names    = [r["experiment"] for r in results]
x            = np.arange(len(bar_metrics))
n_exp        = len(results)
width        = 0.8 / n_exp

fig, ax = plt.subplots(figsize=(11, 6))
for i, r in enumerate(results):
    vals   = [r[m] for m in bar_metrics]
    offset = (i - n_exp / 2 + 0.5) * width
    bars   = ax.bar(x + offset, vals, width,
                    label=f"{r['experiment']} ({r['n_features']} feats)",
                    color=COLORS_EXP[r["experiment"]], alpha=0.85,
                    edgecolor="black", linewidth=0.4)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=6.5)

ax.set_xticks(x); ax.set_xticklabels(bar_labels, fontsize=11)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Score", fontsize=12)
ax.set_title("Feature Ablation — Metric Comparison (Validation Set)",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=9)
ax.axhline(1.0, color="gray", lw=0.5, ls="--")
plt.tight_layout()
plt.savefig(OUT_DIR / "comparison_bar_chart.png", dpi=150)
plt.close()
R(f"  Saved: comparison_bar_chart.png")

# FN comparison bar
fig, ax = plt.subplots(figsize=(8, 4))
fn_vals = [r["FN"] for r in results]
colors  = [COLORS_EXP[r["experiment"]] for r in results]
bars = ax.bar(exp_names, fn_vals, color=colors, edgecolor="black", linewidth=0.5, alpha=0.85)
for bar, val in zip(bars, fn_vals):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.5,
            str(val), ha="center", fontsize=10)
ax.set_ylabel("False Negatives (missed earthquakes)")
ax.set_title("Feature Ablation — Missed Earthquakes (FN) per Experiment\n"
             "Lower is better for detection safety", fontsize=11, fontweight="bold")
ax.set_ylim(0, max(fn_vals) * 1.15)
plt.tight_layout()
plt.savefig(OUT_DIR / "fn_comparison.png", dpi=150)
plt.close()
R(f"  Saved: fn_comparison.png")

# ---------------------------------------------------------------------------
# Key findings
# ---------------------------------------------------------------------------
R()
R("[4] KEY FINDINGS")
sep("=", 70)
R()
R("  (All findings based on validation set only. No test set used.)")
R()
sorted_by_recall = sorted(results, key=lambda r: r["recall"], reverse=True)
sorted_by_auc    = sorted(results, key=lambda r: r["roc_auc"], reverse=True)
sorted_by_fn     = sorted(results, key=lambda r: r["FN"])

R("  Ranked by Recall (earthquake detection rate):")
for i, r in enumerate(sorted_by_recall, 1):
    R(f"    {i}. {r['experiment']:<16} Recall={r['recall']:.4f}  FN={r['FN']}")

R()
R("  Ranked by ROC-AUC (overall discrimination):")
for i, r in enumerate(sorted_by_auc, 1):
    R(f"    {i}. {r['experiment']:<16} AUC={r['roc_auc']:.4f}")

R()
R("  Fewest missed earthquakes (FN):")
for i, r in enumerate(sorted_by_fn, 1):
    R(f"    {i}. {r['experiment']:<16} FN={r['FN']}  Recall={r['recall']:.4f}")

R()
R("  Note on the 10:1 class imbalance:")
R("  Accuracy alone is misleading. A model that predicts EQ for every")
R("  trace would get accuracy = n_EQ/(n_EQ+n_noise) = 91% trivially.")
R("  Recall and FN count are the primary safety-relevant metrics here.")

# ---------------------------------------------------------------------------
# Save report
# ---------------------------------------------------------------------------
report_text = "\n".join(lines)
with open(OUT_DIR / "ablation_report.txt", "w", encoding="utf-8") as f:
    f.write(report_text)
R()
R(f"  Report saved : ablation_report.txt")
R(f"  All outputs  : {OUT_DIR}")
R("=" * 70)
