"""Train a Deep Q-Network (DQN) agent using Stable-Baselines3.

Usage:
    python -m agents.train_dqn --crop tomato --timesteps 100000
    python -m agents.train_dqn --crop tomato --timesteps 100000 --naive
"""

from __future__ import annotations

import argparse
import os
import sys

from config import DEFAULT_CROP, DEFAULT_SEED, DQN_CONFIG, MODELS_DIR, RESULTS_DIR
from env.smart_irrigation_env import SmartIrrigationEnv


def train_dqn(
    crop: str = DEFAULT_CROP,
    total_timesteps: int = DQN_CONFIG["total_timesteps"],
    fault_aware: bool = True,
    fault_scenario: str = "mixed",
    seed: int = DEFAULT_SEED,
):
    try:
        from stable_baselines3 import DQN
        from stable_baselines3.common.callbacks import EvalCallback
        from stable_baselines3.common.env_checker import check_env
        from stable_baselines3.common.monitor import Monitor
    except ImportError as exc:
        print(
            "ERROR: stable-baselines3 and torch are required to train DQN.\n"
            "Install dependencies with: pip install -r requirements.txt",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    tag = "fault_aware" if fault_aware else "naive"
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_env = Monitor(
        SmartIrrigationEnv(crop=crop, fault_scenario=fault_scenario, season="mixed", fault_aware=fault_aware, seed=seed),
        filename=os.path.join(RESULTS_DIR, f"monitor_dqn_{tag}_{crop}"),
    )
    eval_env = Monitor(
        SmartIrrigationEnv(crop=crop, fault_scenario=fault_scenario, season="mixed", fault_aware=fault_aware, seed=seed + 1000),
    )

    # Sanity-check Gymnasium compliance once
    check_env(SmartIrrigationEnv(crop=crop, fault_scenario=fault_scenario, fault_aware=fault_aware), warn=True)

    best_dir = os.path.join(MODELS_DIR, f"dqn_{tag}_{crop}_best")
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=best_dir,
        log_path=os.path.join(RESULTS_DIR, f"eval_dqn_{tag}_{crop}"),
        eval_freq=5_000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    model = DQN(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=DQN_CONFIG["learning_rate"],
        buffer_size=DQN_CONFIG["buffer_size"],
        learning_starts=DQN_CONFIG["learning_starts"],
        batch_size=DQN_CONFIG["batch_size"],
        gamma=DQN_CONFIG["gamma"],
        target_update_interval=DQN_CONFIG["target_update_interval"],
        exploration_fraction=DQN_CONFIG["exploration_fraction"],
        exploration_final_eps=DQN_CONFIG["exploration_final_eps"],
        policy_kwargs={"net_arch": [128, 128]},
        seed=seed,
        verbose=1,
    )

    model.learn(total_timesteps=total_timesteps, callback=eval_cb, progress_bar=False)
    save_path = os.path.join(MODELS_DIR, f"dqn_{tag}_{crop}.zip")
    model.save(save_path)
    print(f"Saved DQN ({tag}) model to {save_path}")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train SB3 DQN for Smart Irrigation.")
    parser.add_argument("--crop", default=DEFAULT_CROP, choices=["tomato", "wheat", "rice"])
    parser.add_argument("--timesteps", type=int, default=DQN_CONFIG["total_timesteps"])
    parser.add_argument("--naive", action="store_true", help="Train naive (non-fault-aware) DQN")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    train_dqn(
        crop=args.crop,
        total_timesteps=args.timesteps,
        fault_aware=not args.naive,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

