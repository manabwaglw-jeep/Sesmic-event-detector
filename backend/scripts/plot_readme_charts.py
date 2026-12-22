"""
plot_readme_charts.py
=====================
Generates clean visual charts directly from saved CSV summaries for README display:
  1. backend/data/processed/stride_experiment/stride_experiment_tradeoff.png
  2. backend/data/processed/temporal_detection/temporal_rules_comparison.png
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STRIDE_CSV = ROOT / "backend" / "data" / "processed" / "stride_experiment" / "stride_experiment_summary.csv"
TEMPORAL_CSV = ROOT / "backend" / "data" / "processed" / "temporal_detection" / "temporal_detection_summary.csv"

STRIDE_PNG = ROOT / "backend" / "data" / "processed" / "stride_experiment" / "stride_experiment_tradeoff.png"
TEMPORAL_PNG = ROOT / "backend" / "data" / "processed" / "temporal_detection" / "temporal_rules_comparison.png"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "font.size": 10,
})


def make_stride_chart():
    df = pd.read_csv(STRIDE_CSV)
    labels = [f"{int(s)}s stride" for s in df["stride_s"]]
    x = np.arange(len(df))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=160)
    fig.suptitle(
        "Sliding-Window Stride Experiment (10 s Window, 7 Earthquake Recordings)",
        fontsize=13, fontweight="bold", y=1.02
    )

    # Panel 1: Median detection delay
    bars1 = axes[0].bar(x, df["median_detection_delay_window_end_minus_P_s"], color="#2563eb", width=0.55)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Seconds after theoretical P")
    axes[0].set_title("Median Detection Delay\n(Lower = Faster Alert)")
    axes[0].set_ylim(0, max(df["median_detection_delay_window_end_minus_P_s"]) * 1.22)
    for b, fp in zip(bars1, df["first_p_detection"]):
        axes[0].text(
            b.get_x() + b.get_width() / 2, b.get_height() + 0.18,
            f"{b.get_height():.2f}s\n({int(fp)}/7 first-P)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold"
        )

    # Panel 2: Pre-P false alarm windows
    colors2 = ["#16a34a" if v <= 1 else "#dc2626" for v in df["pre_p_false_alarm_windows"]]
    bars2 = axes[1].bar(x, df["pre_p_false_alarm_windows"], color=colors2, width=0.55)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Flagged windows before P")
    axes[1].set_title("Pre-P False-Alarm Windows\n(Raw P(EQ) >= 0.50)")
    axes[1].set_ylim(0, max(df["pre_p_false_alarm_windows"]) + 1.2)
    for b, rate in zip(bars2, df["false_alarms_per_hour"]):
        axes[1].text(
            b.get_x() + b.get_width() / 2, b.get_height() + 0.08,
            f"{int(b.get_height())} win\n({rate:.2f}/hr)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold"
        )

    # Panel 3: Runtime vs Windows processed
    bars3 = axes[2].bar(x, df["runtime_s"], color="#7c3aed", width=0.55)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("Total replay runtime (seconds)")
    axes[2].set_title("Compute Cost\n(Windows Processed & Runtime)")
    axes[2].set_ylim(0, max(df["runtime_s"]) * 1.24)
    for b, nwin in zip(bars3, df["windows_processed"]):
        axes[2].text(
            b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
            f"{b.get_height():.2f}s\n({int(nwin):,} win)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold"
        )

    plt.tight_layout()
    fig.savefig(STRIDE_PNG, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {STRIDE_PNG}")


def make_temporal_chart():
    df = pd.read_csv(TEMPORAL_CSV)
    short_labels = [
        "Rule 0\n(Raw >=0.5)",
        "Rule A\n(2 consec.)",
        "Rule B\n(2 of last 3)",
        "Rule C\n(3 consec.)",
    ]
    x = np.arange(len(df))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)
    fig.suptitle(
        "Temporal Confirmation Rules (10 s Window, 5 s Stride, Causal Ring Buffer)",
        fontsize=13, fontweight="bold", y=1.02
    )

    # Panel 1: Detection Delay vs Post-P Active Rate
    bars1 = axes[0].bar(x, df["median_detection_delay_s"], color=["#64748b", "#2563eb", "#0891b2", "#4f46e5"], width=0.52)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=9)
    axes[0].set_xlim(-0.65, len(df) - 0.35)
    axes[0].set_ylabel("Median detection delay (s after P)")
    axes[0].set_title("Confirmation Speed\n(7/7 Events Detected for All Rules)")
    axes[0].set_ylim(0, max(df["median_detection_delay_s"]) * 1.28)
    for b, rate in zip(bars1, df["post_signal_active_rate_pct"]):
        axes[0].text(
            b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
            f"+{b.get_height():.2f}s\n({rate:.1f}%)",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold"
        )

    # Panel 2: Combined False Alarms (0.79h pre-P + 6.0h PRELIMINARY quiet noise)
    w = 0.36
    b_prep = axes[1].bar(x - w / 2, df["pre_p_merged_fa_strict"], width=w, label="Pre-P noise (0.79 h)", color="#f59e0b")
    b_quiet = axes[1].bar(x + w / 2, df["quiet_merged_fa"], width=w, label="Quiet noise [PRELIM] (6.0 h)", color="#dc2626")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=9)
    axes[1].set_ylabel("Merged false-alarm events")
    axes[1].set_title("False Alarms Eliminated\n(6.79 h Combined Noise)")
    axes[1].set_ylim(0, max(df["quiet_merged_fa"].max(), df["pre_p_merged_fa_strict"].max()) + 1.0)
    axes[1].legend(fontsize=8, loc="upper right")
    for bars in (b_prep, b_quiet):
        for b in bars:
            axes[1].text(
                b.get_x() + b.get_width() / 2, b.get_height() + 0.05,
                f"{int(b.get_height())}",
                ha="center", va="bottom", fontsize=9, fontweight="bold"
            )

    # Panel 3: Per-window causal compute latency vs 5000 ms budget
    bars3 = axes[2].bar(x, df["mean_compute_ms"], color="#16a34a", width=0.55, label="Mean compute")
    axes[2].scatter(x, df["max_compute_ms"], color="#dc2626", zorder=5, label="Max spike")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_labels, fontsize=9)
    axes[2].set_ylabel("Milliseconds per window")
    axes[2].set_title("Causal Compute Latency\n(Real-Time Budget = 5,000 ms)")
    axes[2].set_ylim(0, max(df["max_compute_ms"]) * 1.18)
    axes[2].legend(fontsize=8, loc="upper left")
    for b, mx in zip(bars3, df["max_compute_ms"]):
        axes[2].text(
            b.get_x() + b.get_width() / 2, b.get_height() + 2.5,
            f"{b.get_height():.1f}ms",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold"
        )

    plt.tight_layout()
    fig.savefig(TEMPORAL_PNG, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {TEMPORAL_PNG}")


if __name__ == "__main__":
    make_stride_chart()
    make_temporal_chart()
