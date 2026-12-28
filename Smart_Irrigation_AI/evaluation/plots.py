"""Publication-ready Matplotlib visualizations for report & presentation slides."""

from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DEFAULT_CROP, PLOTS_DIR, RESULTS_DIR

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def plot_learning_curves(crop: str = DEFAULT_CROP, results_dir: str = RESULTS_DIR, out_dir: str = PLOTS_DIR) -> str | None:
    os.makedirs(out_dir, exist_ok=True)
    paths = {
        "Q-Learning (Fault-Aware)": os.path.join(results_dir, f"train_qlearning_fault_aware_{crop}.csv"),
        "Q-Learning (Naive)": os.path.join(results_dir, f"train_qlearning_naive_{crop}.csv"),
    }
    found = {k: v for k, v in paths.items() if os.path.exists(v)}
    if not found:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, path in found.items():
        df = pd.read_csv(path)
        smooth_r = df["reward"].rolling(25, min_periods=1).mean()
        smooth_h = df["healthy_pct"].rolling(25, min_periods=1).mean()
        axes[0].plot(df["episode"], smooth_r, linewidth=2.0, label=label)
        axes[1].plot(df["episode"], smooth_h, linewidth=2.0, label=label)

    axes[0].set_title(f"Training Reward Curve ({crop.title()})")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Episode Reward (25-ep MA)")
    axes[0].legend()

    axes[1].set_title(f"Healthy Soil Moisture Time ({crop.title()})")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Time in Healthy Band (%)")
    axes[1].legend()

    plt.tight_layout()
    out_path = os.path.join(out_dir, f"learning_curves_{crop}.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fault_comparison(crop: str = DEFAULT_CROP, results_dir: str = RESULTS_DIR, out_dir: str = PLOTS_DIR) -> str | None:
    summary_path = os.path.join(results_dir, f"benchmark_summary_{crop}.csv")
    if not os.path.exists(summary_path):
        return None
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(summary_path)
    mixed = df[df["fault_scenario"] == "mixed"].sort_values("reward_mean", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    y = np.arange(len(mixed))
    colors = ["#2b9348" if fa else "#d9534f" for fa in mixed["fault_aware"]]
    colors = ["#3b82f6" if "Oracle" in name else c for name, c in zip(mixed["agent"], colors)]

    axes[0].barh(y, mixed["water_liters_mean"], color=colors)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(mixed["agent"])
    axes[0].set_title("Total Water Used (L) — Lower Better")
    axes[0].set_xlabel("Liters / 30-day cycle")

    axes[1].barh(y, mixed["healthy_pct_mean"], color=colors)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(y))
    axes[1].set_title("Healthy Soil Band (%) — Higher Better")
    axes[1].set_xlabel("% of Time Steps")

    axes[2].barh(y, mixed["unnecessary_pct_mean"], color=colors)
    axes[2].set_yticks(y)
    axes[2].set_yticklabels([""] * len(y))
    axes[2].set_title("Unnecessary Watering (%) — Lower Better")
    axes[2].set_xlabel("% of Time Steps")

    fig.suptitle(f"Agent Comparison under Mixed Sensor Faults ({crop.title()})", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(out_dir, f"mixed_fault_comparison_{crop}.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_water_vs_stress_pareto(crop: str = DEFAULT_CROP, results_dir: str = RESULTS_DIR, out_dir: str = PLOTS_DIR) -> str | None:
    summary_path = os.path.join(results_dir, f"benchmark_summary_{crop}.csv")
    if not os.path.exists(summary_path):
        return None
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(summary_path)
    agg = df.groupby(["agent", "fault_aware"], as_index=False)[["water_liters_mean", "stress_mean", "healthy_pct_mean"]].mean()

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for _, r in agg.iterrows():
        color = "#3b82f6" if "Oracle" in r["agent"] else ("#2b9348" if r["fault_aware"] else "#dc2626")
        ax.scatter(r["water_liters_mean"], r["stress_mean"], s=140, color=color, alpha=0.9, edgecolors="white", linewidth=1.2)
        ax.annotate(r["agent"], (r["water_liters_mean"], r["stress_mean"]), xytext=(6, 5), textcoords="offset points", fontsize=8.5)

    ax.set_title(f"Water Consumption vs. Crop Stress Across All Fault Scenarios ({crop.title()})")
    ax.set_xlabel("Avg Total Water Consumption (L / cycle) — Left is Better")
    ax.set_ylabel("Avg Crop Stress Index (0–1) — Down is Better")
    out_path = os.path.join(out_dir, f"pareto_water_vs_stress_{crop}.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_episode_trace(crop: str = DEFAULT_CROP, results_dir: str = RESULTS_DIR, out_dir: str = PLOTS_DIR) -> str | None:
    trace_path = os.path.join(results_dir, f"sample_episode_{crop}.csv")
    if not os.path.exists(trace_path):
        return None
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(trace_path)
    agent_label = df["agent"].iloc[0] if "agent" in df.columns else "Agent"

    fig, axes = plt.subplots(3, 1, figsize=(12, 8.2), sharex=True)
    t = df["step"]

    # Panel 1: Moisture trajectories
    m_min, m_max = df["moisture_min"].iloc[0], df["moisture_max"].iloc[0]
    axes[0].axhspan(m_min, m_max, color="#86efac", alpha=0.25, label="Healthy Band")
    axes[0].plot(t, df["observed_moisture"], color="#ef4444", alpha=0.55, linestyle="--", label="Raw Sensor (Faulty)")
    axes[0].plot(t, df["fused_moisture"], color="#2563eb", linewidth=2.0, label="Fused Belief Estimate")
    axes[0].plot(t, df["true_moisture"], color="#16a34a", linewidth=2.0, label="True Soil Moisture")
    axes[0].set_ylabel("Soil Moisture (%)")
    axes[0].set_title(f"Episode Trace: {agent_label} Under Mixed Sensor Faults ({crop.title()})")
    axes[0].legend(loc="upper right", ncol=4, fontsize=8.5)

    # Panel 2: Sensor Reliability + Fault ground truth markers
    axes[1].plot(t, df["sensor_reliability"], color="#7c3aed", linewidth=2.0, label="Estimated Reliability")
    axes[1].axhline(0.55, color="#6b7280", linestyle=":", label="Fault Threshold (0.55)")
    fault_pts = df[df["actual_fault"] == True]  # noqa: E712
    if not fault_pts.empty:
        axes[1].scatter(fault_pts["step"], fault_pts["sensor_reliability"], color="#dc2626", s=22, zorder=5, label="Actual Fault Step")
    axes[1].set_ylabel("Reliability (0–1)")
    axes[1].set_ylim(-0.05, 1.08)
    axes[1].legend(loc="lower left", ncol=3, fontsize=8.5)

    # Panel 3: Irrigation actions & rainfall
    axes[2].bar(t, df["water_liters"], color="#0ea5e9", alpha=0.85, label="Irrigation Water (L)")
    ax2 = axes[2].twinx()
    ax2.bar(t + 0.3, df["rainfall_mm"], color="#1d4ed8", alpha=0.35, width=0.5, label="Rainfall (mm)")
    ax2.set_ylabel("Rainfall (mm)")
    axes[2].set_ylabel("Water Applied (L)")
    axes[2].set_xlabel("Simulation Step (6-hour intervals)")
    axes[2].legend(loc="upper left", fontsize=8.5)
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    out_path = os.path.join(out_dir, f"episode_trace_{crop}.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_plots(crop: str = DEFAULT_CROP, results_dir: str = RESULTS_DIR, out_dir: str = PLOTS_DIR) -> list[str]:
    created = []
    for fn in (plot_learning_curves, plot_fault_comparison, plot_water_vs_stress_pareto, plot_episode_trace):
        p = fn(crop=crop, results_dir=results_dir, out_dir=out_dir)
        if p:
            created.append(p)
            print(f"Generated plot: {p}")
    return created


def main():
    parser = argparse.ArgumentParser(description="Generate evaluation charts.")
    parser.add_argument("--crop", default=DEFAULT_CROP, choices=["tomato", "wheat", "rice"])
    args = parser.parse_args()
    generate_all_plots(crop=args.crop)


if __name__ == "__main__":
    main()

