"""
train_baseline.py
=================
Baseline classifier experiment for the INSTANCE seismic dataset.

Trains TWO classifiers on train_features.csv and evaluates on val_features.csv.
The test set is NOT touched.

Models
------
1. Logistic Regression   — with StandardScaler (fitted on train only)
2. Random Forest         — tree-based, no scaling required

Class Imbalance
---------------
Training set ratio ≈ 9.7:1  (6,809 EQ vs 700 noise).
Both models use class_weight="balanced" so the minority class
(noise) is up-weighted proportional to its inverse frequency.

Feature Preparation
-------------------
Three exact duplicate features are removed before training:
    E_rms, N_rms, Z_rms
These are mathematically identical to E_std, N_std, Z_std after
the demean step in the preprocessing pipeline (std == rms when mean == 0).
Remaining features: 41.

Outputs
-------
backend/data/processed/models/
    logistic_regression.joblib      — fitted LR pipeline (scaler + classifier)
    random_forest.joblib            — fitted RF classifier
    val_predictions.csv             — val rows + predicted class + probabilities
    metrics.json                    — all evaluation metrics for both models
    metrics_comparison.csv          — side-by-side metrics table
    confusion_matrix_lr.png
    confusion_matrix_rf.png
    roc_curves.png

Usage
-----
    .venv/Scripts/python.exe backend/train_baseline.py
"""

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

FEATURES_DIR = BACKEND_DIR / "data" / "processed" / "instance_features"
MODELS_DIR   = BACKEND_DIR / "data" / "processed" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = FEATURES_DIR / "train_features.csv"
VAL_CSV   = FEATURES_DIR / "val_features.csv"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# Features removed — mathematically identical to *_std after demeaning
DROPPED_FEATURES = ["E_rms", "N_rms", "Z_rms"]

METADATA_COLS = [
    "trace_name", "source_id", "station_network_code", "station_code",
    "station_location_code", "station_channels",
    "station_latitude_deg", "station_longitude_deg", "station_elevation_m",
    "trace_start_time", "label", "split",
]

TARGET_COL = "label"

# Positive class = Earthquake (1)
POS_LABEL = 1

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_features(path: Path) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """
    Load a feature CSV, drop the duplicate RMS features, return (X_df, y, feat_names).
    """
    df = pd.read_csv(path)
    feat_cols = [
        c for c in df.columns
        if c not in METADATA_COLS and c not in DROPPED_FEATURES
    ]
    X = df[feat_cols].values.astype(np.float64)
    y = df[TARGET_COL].values.astype(int)
    return df, X, y, feat_cols


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_prob: np.ndarray, model_name: str) -> dict:
    """
    Compute the full evaluation metric suite.

    Parameters
    ----------
    y_true : ground-truth labels (0 or 1)
    y_pred : predicted class labels
    y_prob : predicted probability for the positive class (EQ = 1)
    model_name : string label for the report

    Returns
    -------
    dict with all metrics
    """
    cm = confusion_matrix(y_true, y_pred)
    # Unpack assuming binary: [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = cm.ravel()

    acc      = accuracy_score(y_true, y_pred)
    prec     = precision_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)
    rec      = recall_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)
    f1       = f1_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)
    roc_auc  = roc_auc_score(y_true, y_prob)

    return {
        "model":     model_name,
        "accuracy":  round(acc,  4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "f1":        round(f1,   4),
        "roc_auc":   round(roc_auc, 4),
        "TP":        int(tp),
        "TN":        int(tn),
        "FP":        int(fp),
        "FN":        int(fn),
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrix(cm: list, model_name: str, out_path: Path) -> None:
    """Save a confusion-matrix heatmap."""
    cm_arr = np.array(cm)
    labels = ["Noise (0)", "Earthquake (1)"]
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_arr, display_labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format="d")
    ax.set_title(f"Confusion Matrix — {model_name}\n(Validation Set)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def print_banner(text: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {text}")
    print(f"{'=' * 60}")


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print_banner("EARTHQUAKE GUARD — BASELINE CLASSIFIER TRAINING")

print(f"\n[1] LOADING DATA")
print(f"  Train : {TRAIN_CSV}")
print(f"  Val   : {VAL_CSV}")
print(f"  Dropped features (exact duplicates of *_std): {DROPPED_FEATURES}")

df_train, X_train, y_train, feat_cols = load_features(TRAIN_CSV)
df_val,   X_val,   y_val,   _         = load_features(VAL_CSV)

n_train_eq    = int((y_train == 1).sum())
n_train_noise = int((y_train == 0).sum())
n_val_eq      = int((y_val   == 1).sum())
n_val_noise   = int((y_val   == 0).sum())

print(f"\n  Train : {len(y_train):,} traces  ({n_train_eq:,} EQ  +  {n_train_noise:,} noise)")
print(f"  Val   : {len(y_val):,} traces  ({n_val_eq:,} EQ  +  {n_val_noise:,} noise)")
print(f"  Features used : {len(feat_cols)}  (after dropping {len(DROPPED_FEATURES)} duplicates)")
print(f"  Feature list  : {feat_cols}")

# ---------------------------------------------------------------------------
# Model 1: Logistic Regression
# ---------------------------------------------------------------------------
print_banner("MODEL 1: Logistic Regression")

t0 = time.perf_counter()

# StandardScaler fitted ONLY on training data, then applied to val
lr_pipeline = Pipeline([
    ("scaler",     StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        solver="lbfgs",
        C=1.0,
        random_state=RANDOM_SEED,
    )),
])

lr_pipeline.fit(X_train, y_train)
lr_train_time = time.perf_counter() - t0

y_pred_lr = lr_pipeline.predict(X_val)
y_prob_lr = lr_pipeline.predict_proba(X_val)[:, 1]   # P(EQ=1)

metrics_lr = compute_metrics(y_val, y_pred_lr, y_prob_lr, "Logistic Regression")
metrics_lr["train_time_s"] = round(lr_train_time, 3)

print(f"\n  Training time    : {lr_train_time:.2f}s")
print(f"  Accuracy         : {metrics_lr['accuracy']:.4f}")
print(f"  Precision (EQ=1) : {metrics_lr['precision']:.4f}")
print(f"  Recall    (EQ=1) : {metrics_lr['recall']:.4f}")
print(f"  F1-score  (EQ=1) : {metrics_lr['f1']:.4f}")
print(f"  ROC-AUC          : {metrics_lr['roc_auc']:.4f}")
print(f"\n  Confusion Matrix:")
print(f"    TP={metrics_lr['TP']}  FN={metrics_lr['FN']}")
print(f"    FP={metrics_lr['FP']}  TN={metrics_lr['TN']}")
print(f"\n  Classification Report:")
print(classification_report(y_val, y_pred_lr, target_names=["Noise (0)", "Earthquake (1)"]))

# Save model
joblib.dump(lr_pipeline, MODELS_DIR / "logistic_regression.joblib")
print(f"  Saved: logistic_regression.joblib")

# Confusion matrix plot
plot_confusion_matrix(
    metrics_lr["confusion_matrix"], "Logistic Regression",
    MODELS_DIR / "confusion_matrix_lr.png"
)
print(f"  Saved: confusion_matrix_lr.png")

# ---------------------------------------------------------------------------
# Model 2: Random Forest
# ---------------------------------------------------------------------------
print_banner("MODEL 2: Random Forest")

t0 = time.perf_counter()

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,        # grow full trees
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

rf.fit(X_train, y_train)
rf_train_time = time.perf_counter() - t0

y_pred_rf = rf.predict(X_val)
y_prob_rf = rf.predict_proba(X_val)[:, 1]

metrics_rf = compute_metrics(y_val, y_pred_rf, y_prob_rf, "Random Forest")
metrics_rf["train_time_s"] = round(rf_train_time, 3)

# RF feature importances
importances = rf.feature_importances_
feat_importance_df = pd.DataFrame({
    "feature":    feat_cols,
    "importance": importances,
}).sort_values("importance", ascending=False).reset_index(drop=True)

print(f"\n  Training time    : {rf_train_time:.2f}s")
print(f"  Accuracy         : {metrics_rf['accuracy']:.4f}")
print(f"  Precision (EQ=1) : {metrics_rf['precision']:.4f}")
print(f"  Recall    (EQ=1) : {metrics_rf['recall']:.4f}")
print(f"  F1-score  (EQ=1) : {metrics_rf['f1']:.4f}")
print(f"  ROC-AUC          : {metrics_rf['roc_auc']:.4f}")
print(f"\n  Confusion Matrix:")
print(f"    TP={metrics_rf['TP']}  FN={metrics_rf['FN']}")
print(f"    FP={metrics_rf['FP']}  TN={metrics_rf['TN']}")
print(f"\n  Top 15 Feature Importances:")
for _, row in feat_importance_df.head(15).iterrows():
    bar = "#" * int(row["importance"] * 200)
    print(f"    {row['feature']:<35}  {row['importance']:.4f}  {bar}")
print(f"\n  Classification Report:")
print(classification_report(y_val, y_pred_rf, target_names=["Noise (0)", "Earthquake (1)"]))

# Save model
joblib.dump(rf, MODELS_DIR / "random_forest.joblib")
print(f"  Saved: random_forest.joblib")

# Save feature importances
feat_importance_df.to_csv(MODELS_DIR / "rf_feature_importances.csv", index=False)
print(f"  Saved: rf_feature_importances.csv")

# Confusion matrix plot
plot_confusion_matrix(
    metrics_rf["confusion_matrix"], "Random Forest",
    MODELS_DIR / "confusion_matrix_rf.png"
)
print(f"  Saved: confusion_matrix_rf.png")

# ---------------------------------------------------------------------------
# ROC curves (both models on one plot)
# ---------------------------------------------------------------------------
print_banner("SAVING OUTPUTS")

fpr_lr, tpr_lr, _ = roc_curve(y_val, y_prob_lr, pos_label=1)
fpr_rf, tpr_rf, _ = roc_curve(y_val, y_prob_rf, pos_label=1)

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr_lr, tpr_lr, color="#d62728", lw=2,
        label=f"Logistic Regression  (AUC = {metrics_lr['roc_auc']:.4f})")
ax.plot(fpr_rf, tpr_rf, color="#1f77b4", lw=2,
        label=f"Random Forest        (AUC = {metrics_rf['roc_auc']:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random baseline")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate (Recall)", fontsize=12)
ax.set_title("ROC Curves — Validation Set\n(Positive class: Earthquake = 1)",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
plt.tight_layout()
plt.savefig(MODELS_DIR / "roc_curves.png", dpi=150)
plt.close()
print(f"  Saved: roc_curves.png")

# ---------------------------------------------------------------------------
# RF feature importance bar chart (top 20)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 7))
top20 = feat_importance_df.head(20)
ax.barh(top20["feature"][::-1], top20["importance"][::-1],
        color="#1f77b4", edgecolor="black", linewidth=0.5)
ax.set_xlabel("Mean Decrease in Impurity (Feature Importance)", fontsize=11)
ax.set_title("Random Forest — Top 20 Feature Importances\n(Training Set)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(MODELS_DIR / "rf_feature_importances.png", dpi=150)
plt.close()
print(f"  Saved: rf_feature_importances.png")

# ---------------------------------------------------------------------------
# Validation predictions CSV
# ---------------------------------------------------------------------------
val_preds_df = df_val[
    [c for c in METADATA_COLS if c in df_val.columns]
].copy()
val_preds_df["pred_lr"]       = y_pred_lr
val_preds_df["prob_eq_lr"]    = y_prob_lr.round(6)
val_preds_df["pred_rf"]       = y_pred_rf
val_preds_df["prob_eq_rf"]    = y_prob_rf.round(6)

val_preds_df.to_csv(MODELS_DIR / "val_predictions.csv", index=False)
print(f"  Saved: val_predictions.csv")

# ---------------------------------------------------------------------------
# Metrics JSON + CSV
# ---------------------------------------------------------------------------
all_metrics = {
    "experiment": {
        "random_seed":       RANDOM_SEED,
        "dropped_features":  DROPPED_FEATURES,
        "n_features_used":   len(feat_cols),
        "train_rows":        len(y_train),
        "val_rows":          len(y_val),
        "train_eq":          n_train_eq,
        "train_noise":       n_train_noise,
        "val_eq":            n_val_eq,
        "val_noise":         n_val_noise,
        "class_weight":      "balanced",
    },
    "logistic_regression": metrics_lr,
    "random_forest":        metrics_rf,
}

with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(all_metrics, f, indent=2)
print(f"  Saved: metrics.json")

# Side-by-side CSV
metrics_compare = pd.DataFrame([
    {
        "metric":              "Accuracy",
        "logistic_regression": metrics_lr["accuracy"],
        "random_forest":       metrics_rf["accuracy"],
    },
    {
        "metric":              "Precision (EQ=1)",
        "logistic_regression": metrics_lr["precision"],
        "random_forest":       metrics_rf["precision"],
    },
    {
        "metric":              "Recall (EQ=1)",
        "logistic_regression": metrics_lr["recall"],
        "random_forest":       metrics_rf["recall"],
    },
    {
        "metric":              "F1-score (EQ=1)",
        "logistic_regression": metrics_lr["f1"],
        "random_forest":       metrics_rf["f1"],
    },
    {
        "metric":              "ROC-AUC",
        "logistic_regression": metrics_lr["roc_auc"],
        "random_forest":       metrics_rf["roc_auc"],
    },
    {
        "metric":              "TP",
        "logistic_regression": metrics_lr["TP"],
        "random_forest":       metrics_rf["TP"],
    },
    {
        "metric":              "TN",
        "logistic_regression": metrics_lr["TN"],
        "random_forest":       metrics_rf["TN"],
    },
    {
        "metric":              "FP",
        "logistic_regression": metrics_lr["FP"],
        "random_forest":       metrics_rf["FP"],
    },
    {
        "metric":              "FN",
        "logistic_regression": metrics_lr["FN"],
        "random_forest":       metrics_rf["FN"],
    },
    {
        "metric":              "Train time (s)",
        "logistic_regression": metrics_lr["train_time_s"],
        "random_forest":       metrics_rf["train_time_s"],
    },
])
metrics_compare.to_csv(MODELS_DIR / "metrics_comparison.csv", index=False)
print(f"  Saved: metrics_comparison.csv")

# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------
print_banner("VALIDATION SET COMPARISON SUMMARY")

print(f"""
  Feature setup
  -------------
  Total features     : {len(feat_cols)} (removed: {DROPPED_FEATURES})
  Class weight       : balanced  (EQ ratio = {n_train_eq}/{n_train_noise} = {n_train_eq/n_train_noise:.1f}:1)
  Scaler             : StandardScaler (LR only, fitted on train)

  {'Metric':<24}  {'Log. Regression':>18}  {'Random Forest':>15}
  {'-'*62}
  {'Accuracy':<24}  {metrics_lr['accuracy']:>18.4f}  {metrics_rf['accuracy']:>15.4f}
  {'Precision (EQ=1)':<24}  {metrics_lr['precision']:>18.4f}  {metrics_rf['precision']:>15.4f}
  {'Recall    (EQ=1)':<24}  {metrics_lr['recall']:>18.4f}  {metrics_rf['recall']:>15.4f}
  {'F1-score  (EQ=1)':<24}  {metrics_lr['f1']:>18.4f}  {metrics_rf['f1']:>15.4f}
  {'ROC-AUC':<24}  {metrics_lr['roc_auc']:>18.4f}  {metrics_rf['roc_auc']:>15.4f}
  {'TP':<24}  {metrics_lr['TP']:>18}  {metrics_rf['TP']:>15}
  {'TN':<24}  {metrics_lr['TN']:>18}  {metrics_rf['TN']:>15}
  {'FP':<24}  {metrics_lr['FP']:>18}  {metrics_rf['FP']:>15}
  {'FN (missed EQ)':<24}  {metrics_lr['FN']:>18}  {metrics_rf['FN']:>15}
  {'Train time (s)':<24}  {metrics_lr['train_time_s']:>18}  {metrics_rf['train_time_s']:>15}

  Note: FN = missed earthquakes. In a detection context this is the
  most safety-critical metric. All interpretation is deferred to the
  user; no model is declared the winner here.

  All outputs saved to: {MODELS_DIR}
""")
