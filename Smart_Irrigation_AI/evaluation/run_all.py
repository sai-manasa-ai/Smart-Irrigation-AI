"""One-command pipeline to train Q-Learning (+ optional DQN/PPO), evaluate all agents, and plot results.

Usage:
    python -m evaluation.run_all --crop tomato --episodes 800
    python -m evaluation.run_all --crop tomato --episodes 800 --with-deep-rl
"""

from __future__ import annotations

import argparse
import os

from agents.q_learning import train_q_learning
from config import DEFAULT_CROP, DEFAULT_SEED, MODELS_DIR, Q_LEARNING_CONFIG, RESULTS_DIR
from evaluation.evaluate import evaluate_all
from evaluation.plots import generate_all_plots


def main():
    parser = argparse.ArgumentParser(description="Run full Smart Irrigation RL pipeline.")
    parser.add_argument("--crop", default=DEFAULT_CROP, choices=["tomato", "wheat", "rice"])
    parser.add_argument("--episodes", type=int, default=Q_LEARNING_CONFIG["episodes"])
    parser.add_argument("--eval-episodes", type=int, default=15)
    parser.add_argument("--with-deep-rl", action="store_true", help="Also train SB3 DQN and PPO (requires torch & stable-baselines3)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    print(f"[1/4] Training Q-Learning (Naive vs Fault-Aware) for {args.crop}...")
    train_q_learning(
        crop=args.crop,
        episodes=args.episodes,
        fault_aware=False,
        seed=args.seed,
        save_path=os.path.join(MODELS_DIR, f"qlearning_naive_{args.crop}.pkl"),
        log_csv=os.path.join(RESULTS_DIR, f"train_qlearning_naive_{args.crop}.csv"),
    )
    train_q_learning(
        crop=args.crop,
        episodes=args.episodes,
        fault_aware=True,
        seed=args.seed,
        save_path=os.path.join(MODELS_DIR, f"qlearning_fault_aware_{args.crop}.pkl"),
        log_csv=os.path.join(RESULTS_DIR, f"train_qlearning_fault_aware_{args.crop}.csv"),
    )

    if args.with_deep_rl:
        print("[2/4] Training DQN & PPO (Stable-Baselines3)...")
        from agents.train_dqn import train_dqn
        from agents.train_ppo import train_ppo

        train_dqn(crop=args.crop, fault_aware=False, seed=args.seed)
        train_dqn(crop=args.crop, fault_aware=True, seed=args.seed)
        train_ppo(crop=args.crop, fault_aware=False, seed=args.seed)
        train_ppo(crop=args.crop, fault_aware=True, seed=args.seed)
    else:
        print("[2/4] Skipping DQN/PPO (pass --with-deep-rl after installing stable-baselines3 & torch).")

    print("[3/4] Evaluating all agents across 8 fault scenarios...")
    summary_df, fd_df = evaluate_all(crop=args.crop, episodes_per_scenario=args.eval_episodes, seed=args.seed + 5000)

    print("[4/4] Generating report charts...")
    generate_all_plots(crop=args.crop)

    print("\n=== DONE! Mixed-Fault Benchmark ===")
    mixed = summary_df[summary_df["fault_scenario"] == "mixed"][
        ["agent", "reward_mean", "water_liters_mean", "healthy_pct_mean", "stress_mean", "unnecessary_pct_mean"]
    ]
    print(mixed.to_string(index=False))
    print("\n=== Fault Detector Accuracy (Mixed) ===")
    print(fd_df[fd_df["fault_scenario"] == "mixed"].to_string(index=False))


if __name__ == "__main__":
    main()

