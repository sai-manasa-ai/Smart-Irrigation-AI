"""Unified benchmarking engine across baselines, Q-Learning, DQN, and PPO.

Produces:
- outputs/results/benchmark_summary_<crop>.csv   (per agent x fault scenario metrics)
- outputs/results/fault_detection_<crop>.csv     (precision, recall, F1 of reliability estimator)
- outputs/results/sample_episode_<crop>.csv      (step-by-step trace for dashboard & plots)
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from agents.baselines import (
    FaultAwareHeuristicPolicy,
    FixedSchedulePolicy,
    NaiveThresholdPolicy,
    OraclePolicy,
)
from agents.q_learning import QLearningAgent
from config import DEFAULT_CROP, DEFAULT_SEED, FAULT_SCENARIOS, MODELS_DIR, RESULTS_DIR
from env.sensor_faults import compute_fault_detection_metrics
from env.smart_irrigation_env import SmartIrrigationEnv


def rollout_episode(
    policy: Any,
    crop: str = DEFAULT_CROP,
    fault_scenario: str = "mixed",
    season: str = "mixed",
    fault_aware: bool = True,
    seed: int = 1000,
    is_sb3: bool = False,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Run a single evaluation episode and return summary stats + step-by-step DataFrame."""
    env = SmartIrrigationEnv(
        crop=crop,
        fault_scenario=fault_scenario,
        season=season,
        fault_aware=fault_aware,
        seed=seed,
    )
    obs, info = env.reset(seed=seed)

    rows: List[dict] = []
    total_reward = 0.0
    total_water = 0.0
    healthy_steps = 0
    unnecessary_steps = 0
    stress_values: List[float] = []
    true_faults: List[bool] = []
    pred_faults: List[bool] = []
    false_alarm_water = 0.0

    done = False
    while not done:
        if is_sb3:
            action_arr, _ = policy.predict(obs, deterministic=True)
            action = int(action_arr)
        else:
            action, _ = policy.predict(obs, info=info, deterministic=True)
            action = int(action)

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        total_reward += reward
        total_water += info["water_liters"]
        healthy_steps += int(info["healthy"])
        unnecessary_steps += int(info["unnecessary_irrigation"])
        if info["unnecessary_irrigation"]:
            false_alarm_water += info["water_liters"]
        stress_values.append(info["crop_stress"])
        true_faults.append(info["actual_fault"])
        pred_faults.append(info["suspected_fault"])

        row = dict(info)
        row["reward"] = round(reward, 4)
        rows.append(row)
        obs = next_obs

    steps = max(1, len(rows))
    fd = compute_fault_detection_metrics(true_faults, pred_faults)
    summary = {
        "total_reward": round(total_reward, 2),
        "water_liters": round(total_water, 2),
        "false_alarm_water_l": round(false_alarm_water, 2),
        "healthy_pct": round(100.0 * healthy_steps / steps, 2),
        "avg_crop_stress": round(float(np.mean(stress_values)), 4),
        "unnecessary_pct": round(100.0 * unnecessary_steps / steps, 2),
        "fault_precision": fd["precision"],
        "fault_recall": fd["recall"],
        "fault_f1": fd["f1"],
        "fault_accuracy": fd["accuracy"],
    }
    return summary, pd.DataFrame(rows)


def _load_sb3_if_exists(algo: str, path: str):
    if not os.path.exists(path):
        return None
    try:
        if algo == "dqn":
            from stable_baselines3 import DQN
            return DQN.load(path)
        if algo == "ppo":
            from stable_baselines3 import PPO
            return PPO.load(path)
    except ImportError:
        return None
    return None


def discover_agents(crop: str = DEFAULT_CROP) -> List[Tuple[str, Any, bool, bool]]:
    """Return list of (display_name, policy, fault_aware, is_sb3)."""
    agents: List[Tuple[str, Any, bool, bool]] = [
        ("Fixed Schedule", FixedSchedulePolicy(), False, False),
        ("Naive Threshold", NaiveThresholdPolicy(crop=crop), False, False),
        ("Fault-Aware Rule", FaultAwareHeuristicPolicy(crop=crop), True, False),
    ]

    # Q-Learning models
    ql_naive_path = os.path.join(MODELS_DIR, f"qlearning_naive_{crop}.pkl")
    if os.path.exists(ql_naive_path):
        agents.append(("Q-Learning (Naive)", QLearningAgent.load(ql_naive_path), False, False))
    ql_fa_path = os.path.join(MODELS_DIR, f"qlearning_fault_aware_{crop}.pkl")
    if os.path.exists(ql_fa_path):
        agents.append(("Q-Learning (Fault-Aware)", QLearningAgent.load(ql_fa_path), True, False))

    # Optional SB3 DQN models
    for tag, fa, label in [
        ("naive", False, "DQN (Naive)"),
        ("fault_aware", True, "DQN (Fault-Aware)"),
    ]:
        p = os.path.join(MODELS_DIR, f"dqn_{tag}_{crop}.zip")
        model = _load_sb3_if_exists("dqn", p)
        if model is not None:
            agents.append((label, model, fa, True))

    # Optional SB3 PPO models
    for tag, fa, label in [
        ("naive", False, "PPO (Naive)"),
        ("fault_aware", True, "PPO (Fault-Aware)"),
    ]:
        p = os.path.join(MODELS_DIR, f"ppo_{tag}_{crop}.zip")
        model = _load_sb3_if_exists("ppo", p)
        if model is not None:
            agents.append((label, model, fa, True))

    agents.append(("Oracle (Upper Bound)", OraclePolicy(crop=crop), True, False))
    return agents


def evaluate_all(
    crop: str = DEFAULT_CROP,
    episodes_per_scenario: int = 15,
    scenarios: Tuple[str, ...] = FAULT_SCENARIOS,
    seed: int = DEFAULT_SEED + 5000,
    save_dir: str = RESULTS_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all available agents across every fault scenario."""
    os.makedirs(save_dir, exist_ok=True)
    agents = discover_agents(crop=crop)
    summary_rows: List[dict] = []
    sample_trace: pd.DataFrame | None = None

    for agent_name, policy, fault_aware, is_sb3 in agents:
        for scenario in scenarios:
            ep_metrics: List[dict] = []
            for ep_i in range(episodes_per_scenario):
                ep_seed = seed + ep_i * 17
                metrics, trace_df = rollout_episode(
                    policy=policy,
                    crop=crop,
                    fault_scenario=scenario,
                    season="mixed",
                    fault_aware=fault_aware,
                    seed=ep_seed,
                    is_sb3=is_sb3,
                )
                ep_metrics.append(metrics)
                if scenario == "mixed" and ep_i == 0 and (
                    "Fault-Aware" in agent_name or sample_trace is None
                ):
                    trace_df = trace_df.copy()
                    trace_df["agent"] = agent_name
                    sample_trace = trace_df

            df_ep = pd.DataFrame(ep_metrics)
            row = {
                "agent": agent_name,
                "crop": crop,
                "fault_scenario": scenario,
                "fault_aware": fault_aware,
                "reward_mean": round(df_ep["total_reward"].mean(), 2),
                "reward_std": round(df_ep["total_reward"].std(ddof=0), 2),
                "water_liters_mean": round(df_ep["water_liters"].mean(), 2),
                "false_alarm_water_mean": round(df_ep["false_alarm_water_l"].mean(), 2),
                "healthy_pct_mean": round(df_ep["healthy_pct"].mean(), 2),
                "stress_mean": round(df_ep["avg_crop_stress"].mean(), 4),
                "unnecessary_pct_mean": round(df_ep["unnecessary_pct"].mean(), 2),
                "fault_precision": round(df_ep["fault_precision"].mean(), 4),
                "fault_recall": round(df_ep["fault_recall"].mean(), 4),
                "fault_f1": round(df_ep["fault_f1"].mean(), 4),
                "fault_accuracy": round(df_ep["fault_accuracy"].mean(), 4),
            }
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(save_dir, f"benchmark_summary_{crop}.csv")
    summary_df.to_csv(summary_path, index=False)

    # Extract fault detector performance table (from Fault-Aware Rule to avoid duplication)
    fd_df = summary_df[summary_df["agent"] == "Fault-Aware Rule"][
        ["fault_scenario", "fault_precision", "fault_recall", "fault_f1", "fault_accuracy"]
    ].reset_index(drop=True)
    fd_path = os.path.join(save_dir, f"fault_detection_{crop}.csv")
    fd_df.to_csv(fd_path, index=False)

    if sample_trace is not None:
        sample_path = os.path.join(save_dir, f"sample_episode_{crop}.csv")
        sample_trace.to_csv(sample_path, index=False)

    print(f"Saved benchmark results to {summary_path}")
    print(f"Saved fault detection metrics to {fd_path}")
    return summary_df, fd_df


def main():
    parser = argparse.ArgumentParser(description="Evaluate all irrigation controllers across fault scenarios.")
    parser.add_argument("--crop", default=DEFAULT_CROP, choices=["tomato", "wheat", "rice"])
    parser.add_argument("--episodes", type=int, default=15)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED + 5000)
    args = parser.parse_args()

    summary_df, fd_df = evaluate_all(crop=args.crop, episodes_per_scenario=args.episodes, seed=args.seed)
    print("\n=== Mixed-Fault Scenario Summary ===")
    mixed = summary_df[summary_df["fault_scenario"] == "mixed"][
        ["agent", "reward_mean", "water_liters_mean", "healthy_pct_mean", "stress_mean", "unnecessary_pct_mean"]
    ]
    print(mixed.to_string(index=False))
    print("\n=== Fault Detector Performance (Physics Consistency Estimator) ===")
    print(fd_df.to_string(index=False))


if __name__ == "__main__":
    main()

