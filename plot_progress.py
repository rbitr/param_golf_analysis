#!/usr/bin/env python3
"""Plot training progress for Parameter Golf agent analysis.

Usage:
    python plot_progress.py                  # Show interactive 4-panel plot
    python plot_progress.py --save           # Save combined + individual slides to plots/
    python plot_progress.py --save -o out.png # Save combined plot to specific file
"""

import argparse
import csv
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

# Dark theme for presentation slides
DARK_STYLE = {
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor": "#1a1a2e",
    "axes.edgecolor": "#444",
    "axes.labelcolor": "#ccc",
    "text.color": "#e0e0e0",
    "xtick.color": "#aaa",
    "ytick.color": "#aaa",
    "grid.color": "#333",
    "axes.grid": True,
    "grid.alpha": 0.3,
}

CAT_COLORS = {
    "infrastructure": "#999999",
    "compression": "#42a5f5",
    "optimization": "#66bb6a",
    "training": "#ffa726",
    "architecture": "#ab47bc",
    "quantization": "#ef5350",
    "ttt": "#26c6da",
    "evaluation": "#8d6e63",
}

SOTA_BPB = 1.1194


def load_experiments(csv_path="experiments.csv"):
    experiments = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            bpb = row["val_bpb_ttt"] if row["val_bpb_ttt"] and row["category"] == "ttt" else row["val_bpb"]
            if not bpb:
                continue
            row["bpb"] = float(bpb)
            row["base_bpb"] = float(row["val_bpb"]) if row["val_bpb"] else None
            row["dt"] = datetime.strptime(row["date"], "%Y-%m-%d")
            row["artifact_valid"] = row["artifact_valid"].lower() == "true"
            experiments.append(row)
    return experiments


def _best_trajectory(experiments):
    best_so_far = float("inf")
    best_xs, best_ys = [], []
    for i, exp in enumerate(experiments):
        if exp["artifact_valid"] and exp["bpb"] < best_so_far:
            best_so_far = exp["bpb"]
            best_xs.append(i)
            best_ys.append(best_so_far)
    return best_xs, best_ys


def plot_bpb_over_time(experiments, ax):
    """Plot 1: All experiments BPB scatter with best trajectory."""
    for i, exp in enumerate(experiments):
        color = CAT_COLORS.get(exp["category"], "#999999")
        marker = "o" if exp["artifact_valid"] else "x"
        alpha = 0.9 if exp["artifact_valid"] else 0.4
        ax.scatter(i, exp["bpb"], c=color, marker=marker, s=60, alpha=alpha, zorder=3)

    best_xs, best_ys = _best_trajectory(experiments)
    ax.step(best_xs, best_ys, where="post", color="white", linewidth=2.5, label="Best trajectory", zorder=4)

    ax.axhline(y=SOTA_BPB, color="#ef5350", linestyle="--", alpha=0.7, linewidth=1.5,
               label=f"Leaderboard SOTA ({SOTA_BPB})")
    ax.set_xlabel("Experiment #")
    ax.set_ylabel("val_bpb (lower is better)")
    ax.set_title("All Experiments: BPB Over Time", fontsize=14, fontweight="bold")
    ax.set_ylim(1.10, 1.17)

    # Build combined legend
    handles, labels = ax.get_legend_handles_labels()
    for cat, color in CAT_COLORS.items():
        handles.append(ax.scatter([], [], c=color, marker="o", s=30))
        labels.append(cat)
    ax.legend(handles, labels, loc="upper right", fontsize=8, ncol=2,
              facecolor="#1a1a2e", edgecolor="#444", labelcolor="#ccc")


def plot_deltas(experiments, ax):
    """Plot 2: Best improvements and worst regressions."""
    valid_exps = [e for e in experiments if e["artifact_valid"]]
    deltas = []
    running_best = valid_exps[0]["bpb"]
    for exp in valid_exps[1:]:
        delta = exp["bpb"] - running_best
        deltas.append((exp["experiment"], delta))
        if exp["bpb"] < running_best:
            running_best = exp["bpb"]

    deltas_sorted = sorted(deltas, key=lambda x: x[1])
    top_n = 8
    show = deltas_sorted[:top_n] + deltas_sorted[-top_n:]
    show.sort(key=lambda x: x[1])

    names = [d[0][:28] for d in show]
    vals = [d[1] for d in show]
    colors = ["#66bb6a" if v < 0 else "#ef5350" for v in vals]

    ax.barh(range(len(names)), vals, color=colors, alpha=0.85)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("BPB delta vs running best")
    ax.set_title("Best Improvements & Worst Regressions", fontsize=14, fontweight="bold")
    ax.axvline(x=0, color="#888", linewidth=0.8)
    ax.set_xscale("symlog", linthresh=0.005)


def plot_categories(experiments, ax):
    """Plot 3: Outcomes by category."""
    cat_results = {}
    for exp in experiments:
        cat = exp["category"]
        if cat not in cat_results:
            cat_results[cat] = {"improved": 0, "regressed": 0, "same": 0, "total": 0}
        cat_results[cat]["total"] += 1
        outcome = exp["outcome"]
        if "new_best" in outcome or outcome == "improved":
            cat_results[cat]["improved"] += 1
        elif "regressed" in outcome or outcome == "failed":
            cat_results[cat]["regressed"] += 1
        else:
            cat_results[cat]["same"] += 1

    cats = sorted(cat_results.keys(), key=lambda c: cat_results[c]["total"], reverse=True)
    x_pos = range(len(cats))
    improved = [cat_results[c]["improved"] for c in cats]
    regressed = [cat_results[c]["regressed"] for c in cats]
    same = [cat_results[c]["same"] for c in cats]

    ax.bar(x_pos, improved, label="Improved", color="#66bb6a", alpha=0.85)
    ax.bar(x_pos, same, bottom=improved, label="Same/Invalid", color="#ffa726", alpha=0.85)
    ax.bar(x_pos, regressed, bottom=[i + s for i, s in zip(improved, same)],
           label="Regressed", color="#ef5350", alpha=0.85)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats, rotation=35, ha="right", fontsize=10)
    ax.set_ylabel("Number of experiments")
    ax.set_title("Outcomes by Category", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, facecolor="#1a1a2e", edgecolor="#444", labelcolor="#ccc")


def plot_budget(experiments, ax):
    """Plot 4: Budget efficiency - best BPB vs cumulative spend."""
    cost_per_run = 399.95 / len(experiments)
    cum_costs, best_bpbs = [], []
    running_best = float("inf")
    for i, exp in enumerate(experiments):
        cum_costs.append((i + 1) * cost_per_run)
        if exp["artifact_valid"] and exp["bpb"] < running_best:
            running_best = exp["bpb"]
        best_bpbs.append(running_best if running_best < float("inf") else None)

    valid_idx = [i for i, b in enumerate(best_bpbs) if b is not None]
    ax.plot([cum_costs[i] for i in valid_idx], [best_bpbs[i] for i in valid_idx],
            color="#42a5f5", linewidth=2.5, marker=".", markersize=4)
    ax.axhline(y=SOTA_BPB, color="#ef5350", linestyle="--", alpha=0.7, linewidth=1.5,
               label=f"SOTA ({SOTA_BPB})")

    milestones = {
        "legacy_format": "Legacy save",
        "speed_cleanup_gptq10": "Code cleanup",
        "brotli_ema098_noswa": "Brotli + EMA",
        "leaky_relu_05_squared": "LeakyReLU(0.5)\u00b2",
        "ttt_2ep_lr0005": "TTT 2-epoch",
    }
    for i, exp in enumerate(experiments):
        if exp["experiment"] in milestones:
            ax.annotate(milestones[exp["experiment"]],
                        (cum_costs[i], best_bpbs[i]),
                        textcoords="offset points", xytext=(12, 12), fontsize=10,
                        arrowprops=dict(arrowstyle="->", color="#888", lw=0.8),
                        color="#ffd54f", fontweight="bold")

    ax.set_xlabel("Cumulative spend ($)")
    ax.set_ylabel("Best val_bpb")
    ax.set_title("Budget Efficiency: Best BPB vs Spend", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, facecolor="#1a1a2e", edgecolor="#444", labelcolor="#ccc")


def save_slide(plot_fn, experiments, path, figsize=(14, 6)):
    """Save a single chart as a wide slide-friendly image."""
    with plt.rc_context(DARK_STYLE):
        fig, ax = plt.subplots(figsize=figsize)
        plot_fn(experiments, ax)
        plt.tight_layout()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"  Saved {path}")


def plot_combined(experiments, save_path=None):
    """Original 4-panel combined plot."""
    with plt.rc_context(DARK_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle("Parameter Golf Agent Analysis", fontsize=16, fontweight="bold", color="white")
        plot_bpb_over_time(experiments, axes[0, 0])
        plot_deltas(experiments, axes[0, 1])
        plot_categories(experiments, axes[1, 0])
        plot_budget(experiments, axes[1, 1])
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
            plt.close(fig)
            print(f"  Saved {save_path}")
        else:
            plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot Parameter Golf training progress")
    parser.add_argument("--save", action="store_true", help="Save plots to files instead of showing")
    parser.add_argument("-o", "--output", default="plots/progress.png", help="Output path for combined plot")
    parser.add_argument("--csv", default="experiments.csv", help="Path to experiments CSV")
    args = parser.parse_args()

    experiments = load_experiments(args.csv)
    print(f"Loaded {len(experiments)} experiments")

    if args.save:
        # Save combined plot
        plot_combined(experiments, save_path=args.output)
        # Save individual slide-friendly charts
        save_slide(plot_bpb_over_time, experiments, "plots/slide_bpb_over_time.png")
        save_slide(plot_deltas, experiments, "plots/slide_deltas.png")
        save_slide(plot_categories, experiments, "plots/slide_categories.png")
        save_slide(plot_budget, experiments, "plots/slide_budget.png")
        print("Done!")
    else:
        plot_combined(experiments)


if __name__ == "__main__":
    main()
