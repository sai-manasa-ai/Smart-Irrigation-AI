"""Tabular Q-Learning agent with adaptive discretization for smart irrigation.

Works with pure NumPy (no PyTorch required), making it fast to train, easy to
explain in your final report, and ideal for comparing Naive vs Fault-Aware Q-Learning.
"""

from __future__ import annotations

import argparse
import os
import pickle
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import DEFAULT_CROP, DEFAULT_SEED, MODELS_DIR, Q_LEARNING_CONFIG, RESULTS_DIR
from env.smart_irrigation_env import SmartIrrigationEnv


class QLearningAgent:
    """Tabular Q-Learning over discretized soil-weather-reliability state."""

    def __init__(
        self,
        n_actions: int = 4,
        alpha: float = 0.12,
        gamma: float = 0.96,
        epsilon: float = 1.0,
        epsilon_end: float = 0.04,
        epsilon_decay: float = 0.994,
        seed: int = DEFAULT_SEED,
        name: str = "Q-Learning (Fault-Aware)",
    ):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.name = name

        # State bins: (fused_moisture, reliability, rainfall, temp, raw_vs_pred_flag)
        # 10 * 3 * 3 * 3 * 3 = 810 compact states -> fast convergence!
        self.moisture_bins = np.linspace(0.20, 0.85, 9)  # 10 bins
        self.q_table: Dict[Tuple[int, ...], np.ndarray] = {}

    def discretize(self, obs: np.ndarray) -> Tuple[int, ...]:
        raw_m = float(obs[0])
        pred_m = float(obs[1])
        temp_n = float(obs[2])
        rain_n = float(obs[4])
        rel = float(obs[5])
        fused_m = float(obs[8])

        m_bin = int(np.digitize(fused_m, self.moisture_bins))
        rel_bin = 0 if rel < 0.4 else (1 if rel < 0.75 else 2)
        rain_bin = 0 if rain_n < 0.05 else (1 if rain_n < 0.25 else 2)
        temp_bin = 0 if temp_n < 0.35 else (1 if temp_n < 0.65 else 2)
        diff = raw_m - pred_m
        diff_bin = 0 if diff < -0.10 else (2 if diff > 0.10 else 1)
        return (m_bin, rel_bin, rain_bin, temp_bin, diff_bin)

    def _get_q(self, state: Tuple[int, ...]) -> np.ndarray:
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.n_actions, dtype=np.float64)
        return self.q_table[state]

    def select_action(self, obs: np.ndarray, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        state = self.discretize(obs)
        q_vals = self._get_q(state)
        max_q = np.max(q_vals)
        best_actions = np.flatnonzero(np.isclose(q_vals, max_q))
        return int(self.rng.choice(best_actions))

    def predict(self, obs: np.ndarray, info=None, deterministic: bool = True):
        return self.select_action(obs, explore=not deterministic), None

    def update(self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool) -> None:
        s = self.discretize(obs)
        s_next = self.discretize(next_obs)
        q_s = self._get_q(s)
        target = reward if done else reward + self.gamma * float(np.max(self._get_q(s_next)))
        q_s[action] += self.alpha * (target - q_s[action])

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "q_table": self.q_table,
                    "n_actions": self.n_actions,
                    "name": self.name,
                    "moisture_bins": self.moisture_bins,
                },
                f,
            )

    @classmethod
    def load(cls, path: str) -> "QLearningAgent":
        with open(path, "rb") as f:
            data = pickle.load(f)
        agent = cls(n_actions=data["n_actions"], epsilon=0.0, name=data.get("name", "Q-Learning"))
        agent.q_table = data["q_table"]
        agent.moisture_bins = data["moisture_bins"]
        return agent


def train_q_learning(
    crop: str = DEFAULT_CROP,
    episodes: int = Q_LEARNING_CONFIG["episodes"],
    fault_aware: bool = True,
    fault_scenario: str = "mixed",
    seed: int = DEFAULT_SEED,
    save_path: str | None = None,
    log_csv: str | None = None,
) -> Tuple[QLearningAgent, pd.DataFrame]:
    """Train tabular Q-Learning and return the agent + training history DataFrame."""
    env = SmartIrrigationEnv(
        crop=crop,
        fault_scenario=fault_scenario,
        season="mixed",
        fault_aware=fault_aware,
        seed=seed,
    )
    label = "Q-Learning (Fault-Aware)" if fault_aware else "Q-Learning (Naive)"
    agent = QLearningAgent(
        n_actions=env.action_space.n,
        alpha=Q_LEARNING_CONFIG["alpha"],
        gamma=Q_LEARNING_CONFIG["gamma"],
        epsilon=Q_LEARNING_CONFIG["epsilon_start"],
        epsilon_end=Q_LEARNING_CONFIG["epsilon_end"],
        epsilon_decay=Q_LEARNING_CONFIG["epsilon_decay"],
        seed=seed,
        name=label,
    )

    records: List[dict] = []
    for ep in range(1, episodes + 1):
        obs, info = env.reset(seed=seed + ep)
        total_reward = 0.0
        total_water = 0.0
        stress_sum = 0.0
        healthy_steps = 0
        steps = 0

        done = False
        while not done:
            action = agent.select_action(obs, explore=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.update(obs, action, reward, next_obs, done)
            obs = next_obs

            total_reward += reward
            total_water += info["water_liters"]
            stress_sum += info["crop_stress"]
            healthy_steps += int(info["healthy"])
            steps += 1

        agent.decay_epsilon()
        records.append(
            {
                "episode": ep,
                "reward": round(total_reward, 3),
                "water_liters": round(total_water, 2),
                "avg_stress": round(stress_sum / max(1, steps), 4),
                "healthy_pct": round(100.0 * healthy_steps / max(1, steps), 2),
                "epsilon": round(agent.epsilon, 4),
                "states_visited": len(agent.q_table),
            }
        )

    history = pd.DataFrame(records)
    if save_path:
        agent.save(save_path)
    if log_csv:
        os.makedirs(os.path.dirname(log_csv), exist_ok=True)
        history.to_csv(log_csv, index=False)
    return agent, history


def main():
    parser = argparse.ArgumentParser(description="Train Tabular Q-Learning for Smart Irrigation.")
    parser.add_argument("--crop", default=DEFAULT_CROP, choices=["tomato", "wheat", "rice"])
    parser.add_argument("--episodes", type=int, default=Q_LEARNING_CONFIG["episodes"])
    parser.add_argument("--naive", action="store_true", help="Train naive (non-fault-aware) Q-Learning")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    tag = "naive" if args.naive else "fault_aware"
    model_path = os.path.join(MODELS_DIR, f"qlearning_{tag}_{args.crop}.pkl")
    log_path = os.path.join(RESULTS_DIR, f"train_qlearning_{tag}_{args.crop}.csv")

    agent, history = train_q_learning(
        crop=args.crop,
        episodes=args.episodes,
        fault_aware=not args.naive,
        seed=args.seed,
        save_path=model_path,
        log_csv=log_path,
    )
    tail = history.tail(50)
    print(
        f"Saved {agent.name} to {model_path} | States={len(agent.q_table)} | "
        f"Last-50 Reward={tail['reward'].mean():.2f} | "
        f"Healthy={tail['healthy_pct'].mean():.1f}% | Water={tail['water_liters'].mean():.1f}L"
    )


if __name__ == "__main__":
    main()

