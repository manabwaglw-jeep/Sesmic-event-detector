"""
evaluate_test.py
================
Final test-set evaluation of the trained Random Forest model on unseen events.

Constraints:
- Model is loaded as-is from backend/data/processed/models/random_forest.joblib.
- Features loaded from backend/data/processed/instance_features/test_features.csv.
- Exact same 41 features used (dropped: E_rms, N_rms, Z_rms).
- No retraining, no threshold tuning, no modifications to test data.
- Outputs saved to backend/data/processed/test_evaluation/ and backend/data/processed/models/.
"""

import json
import sys
import shutil
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent
MODELS_DIR = BACKEND_DIR / "data" / "processed" / "models"
SPLITS_DIR = BACKEND_DIR / "data" / "processed" / "instance_splits"
FEATURES_DIR = BACKEND_DIR / "data" / "processed" / "instance_features"
OUT_DIR = BACKEND_DIR / "data" / "processed" / "test_evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODELS_DIR / "random_forest.joblib"
METRICS_JSON_VAL = MODELS_DIR / "metrics.json"

TRAIN_SPLIT_CSV = SPLITS_DIR / "train.csv"
VAL_SPLIT_CSV = SPLITS_DIR / "val.csv"
TEST_SPLIT_CSV = SPLITS_DIR / "test.csv"
TEST_FEATS_CSV = FEATURES_DIR / "test_features.csv"

DROPPED_FEATURES = ["E_rms", "N_rms", "Z_rms"]
METADATA_COLS = [
    "trace_name", "source_id", "station_network_code", "station_code",
    "station_location_code", "station_channels",
    "station_latitude_deg", "station_longitude_deg", "station_elevation_m",
    "trace_start_time", "label", "split",
]
TARGET_COL = "label"
POS_LABEL = 1

lines: list[str] = []

def R(text: str = "") -> None:
    print(text)
    lines.append(text)

def sep(char: str = "-", w: int = 70) -> None:
    R(char * w)


def main():
    R("=" * 70)
    R("  EARTHQUAKE GUARD — FINAL TEST SET EVALUATION")
    R("  Model: Random Forest (trained on train split, evaluated on unseen test)")
    R("=" * 70)
    R()

    # -----------------------------------------------------------------------
    # 1. Event-level integrity verification
    # -----------------------------------------------------------------------
    R("[1] EVENT-LEVEL INTEGRITY VERIFICATION")
    sep()

    train_split_df = pd.read_csv(TRAIN_SPLIT_CSV)
    val_split_df = pd.read_csv(VAL_SPLIT_CSV)
    test_split_df = pd.read_csv(TEST_SPLIT_CSV)

    train_eq = train_split_df[train_split_df[TARGET_COL] == 1]
    val_eq = val_split_df[val_split_df[TARGET_COL] == 1]
    test_eq = test_split_df[test_split_df[TARGET_COL] == 1]

    train_source_ids = set(train_eq["source_id"].dropna().astype(str))
    val_source_ids = set(val_eq["source_id"].dropna().astype(str))
    test_source_ids = set(test_eq["source_id"].dropna().astype(str))

    train_traces = set(train_split_df["trace_name"].dropna().astype(str))
    test_traces = set(test_split_df["trace_name"].dropna().astype(str))

    overlap_train_test = test_source_ids.intersection(train_source_ids)
    overlap_val_test = test_source_ids.intersection(val_source_ids)
    overlap_traces = test_traces.intersection(train_traces)

    num_test_events = len(test_source_ids)

    R(f"  Earthquake events in Train : {len(train_source_ids)}")
    R(f"  Earthquake events in Val   : {len(val_source_ids)}")
    R(f"  Earthquake events in Test  : {num_test_events}")
    R(f"  Overlap (Test & Train source_ids): {len(overlap_train_test)} -> {'[PASS]' if len(overlap_train_test) == 0 else '[FAIL]'}")
    R(f"  Overlap (Test & Val source_ids)  : {len(overlap_val_test)} -> {'[PASS]' if len(overlap_val_test) == 0 else '[FAIL]'}")
    R(f"  Overlap (Test traces in Train)   : {len(overlap_traces)} -> {'[PASS]' if len(overlap_traces) == 0 else '[FAIL]'}")
    R(f"  Total test traces                : {len(test_split_df)} (EQ: {len(test_eq)}, Noise: {len(test_split_df) - len(test_eq)})")
    
    assert len(overlap_train_test) == 0, "Test set shares source_ids with training set!"
    assert len(overlap_val_test) == 0, "Test set shares source_ids with validation set!"
    assert len(overlap_traces) == 0, "Test set shares traces with training set!"
    assert num_test_events == 45, f"Expected 45 earthquake events in test, got {num_test_events}"

    R("  [CONFIRMED] Complete event-level isolation verified across all splits.")
    R()

    # -----------------------------------------------------------------------
    # 2. Load model and test features
    # -----------------------------------------------------------------------
    R("[2] LOADING MODEL AND TEST FEATURES")
    sep()
    R(f"  Loading model from: {MODEL_FILE}")
    rf = joblib.load(MODEL_FILE)
    R(f"  Model loaded: {type(rf).__name__} (n_estimators={rf.n_estimators})")

    R(f"  Loading test features from: {TEST_FEATS_CSV}")
    test_df = pd.read_csv(TEST_FEATS_CSV)

    feat_cols = [
        c for c in test_df.columns
        if c not in METADATA_COLS and c not in DROPPED_FEATURES
    ]
    R(f"  Feature count: {len(feat_cols)} (dropped: {DROPPED_FEATURES})")

    X_test = test_df[feat_cols].values.astype(np.float64)
    y_test = test_df[TARGET_COL].values.astype(int)

    n_eq_test = int(np.sum(y_test == 1))
    n_noise_test = int(np.sum(y_test == 0))
    R(f"  Test rows: {len(y_test):,}  |  Earthquakes: {n_eq_test:,}  |  Noise: {n_noise_test:,}")
    R()

    # -----------------------------------------------------------------------
    # 3. Model evaluation on test set
    # -----------------------------------------------------------------------
    R("[3] MODEL EVALUATION ON UNSEEN TEST SET")
    sep()

    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=POS_LABEL, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)

    eq_detection_rate = rec  # TP / (TP + FN)
    noise_rejection_rate = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    test_metrics = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "total_earthquake_traces": n_eq_test,
        "total_noise_traces": n_noise_test,
        "earthquake_detection_rate": round(eq_detection_rate, 4),
        "noise_rejection_rate": round(noise_rejection_rate, 4),
        "false_positive_rate": round(false_positive_rate, 4),
        "false_negative_rate": round(false_negative_rate, 4),
    }

    R(f"  Accuracy                  : {acc:.4f}")
    R(f"  Precision (EQ=1)          : {prec:.4f}")
    R(f"  Recall (EQ=1)             : {rec:.4f}")
    R(f"  F1-score (EQ=1)           : {f1:.4f}")
    R(f"  ROC-AUC                   : {roc_auc:.4f}")
    R()
    R(f"  Confusion Matrix:")
    R(f"    TP (detected EQ)        : {tp:>5} / {n_eq_test}")
    R(f"    TN (rejected noise)     : {tn:>5} / {n_noise_test}")
    R(f"    FP (false alarms)       : {fp:>5} / {n_noise_test}")
    R(f"    FN (missed EQ)          : {fn:>5} / {n_eq_test}")
    R()
    R(f"  Derived Operational Rates:")
    R(f"    Earthquake Detection Rate : {eq_detection_rate * 100:.2f}%")
    R(f"    Noise Rejection Rate      : {noise_rejection_rate * 100:.2f}%")
    R(f"    False Positive Rate (FPR) : {false_positive_rate * 100:.2f}%")
    R(f"    False Negative Rate (FNR) : {false_negative_rate * 100:.2f}%")
    R()
    R("  Detailed Classification Report:")
    report_str = classification_report(y_test, y_pred, target_names=["Noise (0)", "Earthquake (1)"], digits=4)
    for l in report_str.split("\n"):
        R(f"    {l}")
    R()

    # -----------------------------------------------------------------------
    # 4. Validation vs Test comparison
    # -----------------------------------------------------------------------
    R("[4] VALIDATION VS TEST COMPARISON")
    sep()

    with open(METRICS_JSON_VAL, "r") as f:
        val_data = json.load(f)
    val_rf = val_data["random_forest"]

    comparison_records = [
        {"Metric": "Accuracy",  "Validation": val_rf["accuracy"],  "Test": acc},
        {"Metric": "Precision", "Validation": val_rf["precision"], "Test": prec},
        {"Metric": "Recall",    "Validation": val_rf["recall"],    "Test": rec},
        {"Metric": "F1-score",  "Validation": val_rf["f1"],        "Test": f1},
        {"Metric": "ROC-AUC",   "Validation": val_rf["roc_auc"],   "Test": roc_auc},
        {"Metric": "TP",        "Validation": val_rf["TP"],        "Test": tp},
        {"Metric": "TN",        "Validation": val_rf["TN"],        "Test": tn},
        {"Metric": "FP",        "Validation": val_rf["FP"],        "Test": fp},
        {"Metric": "FN",        "Validation": val_rf["FN"],        "Test": fn},
    ]

    for rec_dict in comparison_records:
        val_v = rec_dict["Validation"]
        test_v = rec_dict["Test"]
        diff = test_v - val_v
        rec_dict["Difference"] = round(diff, 4)
        if val_v != 0:
            rec_dict["Pct_Change"] = round((diff / val_v) * 100.0, 2)
        else:
            rec_dict["Pct_Change"] = 0.0

    comp_df = pd.DataFrame(comparison_records)
    comp_df.to_csv(OUT_DIR / "validation_vs_test.csv", index=False)
    R(f"  {'Metric':<14} {'Validation':>12} {'Test':>12} {'Difference':>12} {'% Change':>12}")
    sep("-", 66)
    for _, row in comp_df.iterrows():
        m = row["Metric"]
        if isinstance(row["Validation"], float):
            R(f"  {m:<14} {row['Validation']:>12.4f} {row['Test']:>12.4f} {row['Difference']:>+12.4f} {row['Pct_Change']:>+11.2f}%")
        else:
            R(f"  {m:<14} {row['Validation']:>12} {row['Test']:>12} {row['Difference']:>+12} {row['Pct_Change']:>+11.2f}%")
    R()

    # Generalization flags
    R("[5] GENERALIZATION ASSESSMENT")
    sep()
    for _, row in comp_df.head(5).iterrows():
        pct = abs(row["Pct_Change"])
        flag = "STABLE" if pct < 3.0 else ("MODERATE DIFFERENCE" if pct < 10.0 else "LARGE DIFFERENCE")
        R(f"  {row['Metric']:<12}: Validation = {row['Validation']:.4f}, Test = {row['Test']:.4f} ({row['Pct_Change']:+.2f}%) -> {flag}")
    R()

    # -----------------------------------------------------------------------
    # 5. Visualizations
    # -----------------------------------------------------------------------
    R("[6] SAVING VISUALIZATIONS & ARTIFACTS")
    sep()

    # Confusion matrix
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Noise (0)", "Earthquake (1)"])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    disp.plot(ax=ax, colorbar=True, cmap="Blues", values_format="d")
    ax.set_title("Random Forest — Test Confusion Matrix\n(Unseen Earthquake Events)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    cm_path_models = MODELS_DIR / "test_confusion_matrix.png"
    cm_path_eval = OUT_DIR / "test_confusion_matrix.png"
    plt.savefig(cm_path_models, dpi=150)
    plt.savefig(cm_path_eval, dpi=150)
    plt.close()
    R(f"  Saved confusion matrix to: {cm_path_models}")
    R(f"  Saved confusion matrix to: {cm_path_eval}")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob, pos_label=1)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"Test Set (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Random baseline (AUC = 0.50)")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.set_title("Random Forest — Test Set ROC Curve\n(Unseen Events)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    plt.tight_layout()
    roc_path_models = MODELS_DIR / "test_roc_curve.png"
    roc_path_eval = OUT_DIR / "test_roc_curve.png"
    plt.savefig(roc_path_models, dpi=150)
    plt.savefig(roc_path_eval, dpi=150)
    plt.close()
    R(f"  Saved ROC curve to: {roc_path_models}")
    R(f"  Saved ROC curve to: {roc_path_eval}")

    # Predictions CSV
    preds_df = pd.DataFrame({
        "trace_name": test_df["trace_name"],
        "source_id": test_df["source_id"],
        "true_label": y_test,
        "predicted_label": y_pred,
        "probability_EQ": np.round(y_prob, 6),
    })
    preds_csv_path = OUT_DIR / "test_predictions.csv"
    preds_df.to_csv(preds_csv_path, index=False)
    R(f"  Saved test predictions to: {preds_csv_path}")

    # Test metrics JSON
    with open(OUT_DIR / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)
    R(f"  Saved test metrics to: {OUT_DIR / 'test_metrics.json'}")

    # -----------------------------------------------------------------------
    # 6. Final report summary
    # -----------------------------------------------------------------------
    R()
    R("[7] SUMMARY")
    sep("=", 70)
    R(f"  - Model evaluated on {len(y_test):,} unseen traces ({n_eq_test:,} EQ across 45 unique events, {n_noise_test:,} noise).")
    R(f"  - Accuracy on test: {acc:.4f} (Validation: {val_rf['accuracy']:.4f}, diff: {acc - val_rf['accuracy']:+.4f})")
    R(f"  - Recall on test  : {rec:.4f} (Validation: {val_rf['recall']:.4f}, diff: {rec - val_rf['recall']:+.4f})")
    R(f"  - Precision on test: {prec:.4f} (Validation: {val_rf['precision']:.4f}, diff: {prec - val_rf['precision']:+.4f})")
    R(f"  - F1-score on test: {f1:.4f} (Validation: {val_rf['f1']:.4f}, diff: {f1 - val_rf['f1']:+.4f})")
    R(f"  - ROC-AUC on test : {roc_auc:.4f} (Validation: {val_rf['roc_auc']:.4f}, diff: {roc_auc - val_rf['roc_auc']:+.4f})")
    R(f"  - Missed earthquakes (FN): {fn} of {n_eq_test} (FNR: {false_negative_rate * 100:.2f}%)")
    R(f"  - False alarms (FP)      : {fp} of {n_noise_test} (FPR: {false_positive_rate * 100:.2f}%)")
    R("=" * 70)

    # Write report text
    with open(OUT_DIR / "test_evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    R(f"\nReport written to: {OUT_DIR / 'test_evaluation_report.txt'}")


if __name__ == "__main__":
    main()
