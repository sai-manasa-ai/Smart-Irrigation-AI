"""Train a Proximal Policy Optimization (PPO) agent using Stable-Baselines3.

Usage:
    python -m agents.train_ppo --crop tomato --timesteps 120000
    python -m agents.train_ppo --crop tomato --timesteps 120000 --naive
"""

from __future__ import annotations

import argparse
import os
import sys

from config import DEFAULT_CROP, DEFAULT_SEED, MODELS_DIR, PPO_CONFIG, RESULTS_DIR
from env.smart_irrigation_env import SmartIrrigationEnv


def train_ppo(
    crop: str = DEFAULT_CROP,
    total_timesteps: int = PPO_CONFIG["total_timesteps"],
    fault_aware: bool = True,
    fault_scenario: str = "mixed",
    seed: int = DEFAULT_SEED,
):
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import EvalCallback
        from stable_baselines3.common.monitor import Monitor
    except ImportError as exc:
        print(
            "ERROR: stable-baselines3 and torch are required to train PPO.\n"
            "Install dependencies with: pip install -r requirements.txt",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    tag = "fault_aware" if fault_aware else "naive"
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_env = Monitor(
        SmartIrrigationEnv(crop=crop, fault_scenario=fault_scenario, season="mixed", fault_aware=fault_aware, seed=seed),
        filename=os.path.join(RESULTS_DIR, f"monitor_ppo_{tag}_{crop}"),
    )
    eval_env = Monitor(
        SmartIrrigationEnv(crop=crop, fault_scenario=fault_scenario, season="mixed", fault_aware=fault_aware, seed=seed + 2000),
    )

    best_dir = os.path.join(MODELS_DIR, f"ppo_{tag}_{crop}_best")
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=best_dir,
        log_path=os.path.join(RESULTS_DIR, f"eval_ppo_{tag}_{crop}"),
        eval_freq=6_000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=PPO_CONFIG["learning_rate"],
        n_steps=PPO_CONFIG["n_steps"],
        batch_size=PPO_CONFIG["batch_size"],
        n_epochs=PPO_CONFIG["n_epochs"],
        gamma=PPO_CONFIG["gamma"],
        gae_lambda=PPO_CONFIG["gae_lambda"],
        clip_range=PPO_CONFIG["clip_range"],
        ent_coef=PPO_CONFIG["ent_coef"],
        policy_kwargs={"net_arch": [128, 128]},
        seed=seed,
        verbose=1,
    )

    model.learn(total_timesteps=total_timesteps, callback=eval_cb, progress_bar=False)
    save_path = os.path.join(MODELS_DIR, f"ppo_{tag}_{crop}.zip")
    model.save(save_path)
    print(f"Saved PPO ({tag}) model to {save_path}")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train SB3 PPO for Smart Irrigation.")
    parser.add_argument("--crop", default=DEFAULT_CROP, choices=["tomato", "wheat", "rice"])
    parser.add_argument("--timesteps", type=int, default=PPO_CONFIG["total_timesteps"])
    parser.add_argument("--naive", action="store_true", help="Train naive (non-fault-aware) PPO")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    train_ppo(
        crop=args.crop,
        total_timesteps=args.timesteps,
        fault_aware=not args.naive,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

