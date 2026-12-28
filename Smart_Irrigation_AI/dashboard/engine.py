"""Small adapter around the original project. No modification of the RL logic."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from agents.baselines import FixedSchedulePolicy, NaiveThresholdPolicy, FaultAwareHeuristicPolicy, OraclePolicy
from agents.q_learning import QLearningAgent
from evaluation.evaluate import rollout_episode

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "outputs" / "models"
RESULTS = ROOT / "outputs" / "results"
BASELINES = {
    "Fault-Aware Rule": (FaultAwareHeuristicPolicy, True),
    "Naive Threshold": (NaiveThresholdPolicy, False),
    "Fixed Schedule": (FixedSchedulePolicy, False),
    "Oracle (Upper Bound)": (OraclePolicy, True),
}
LEARNED = {
    f"{label} ({mode})": (algo, tag, aware, suffix)
    for label, algo, suffix in (("Q-Learning", "qlearning", "pkl"), ("DQN", "dqn", "zip"), ("PPO", "ppo", "zip"))
    for mode, tag, aware in (("Fault-Aware", "fault_aware", True), ("Naive", "naive", False))
}


def weight_path(crop, name):
    algo, tag, _, suffix = LEARNED[name]
    return MODELS / f"{algo}_{tag}_{crop}.{suffix}"


def deep_supported():
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "gymnasium", "stable_baselines3"))


def available_policies(crop):
    choices = [name for name in LEARNED if weight_path(crop, name).is_file()
               and (LEARNED[name][0] == "qlearning" or deep_supported())]
    return choices + list(BASELINES)


def policy_status(crop):
    result = []
    for name, (algo, _, _, _) in LEARNED.items():
        present = weight_path(crop, name).is_file()
        ready = present and (algo == "qlearning" or deep_supported())
        result.append({"Controller": name, "Status": "Ready" if ready else "Install deep RL dependencies" if present else "Weights not present"})
    return result


def load_policy(crop, name):
    if name in BASELINES:
        factory, aware = BASELINES[name]
        return (factory() if name == "Fixed Schedule" else factory(crop=crop)), aware, False
    if name not in available_policies(crop):
        raise ValueError("Controller is unavailable for the selected crop.")
    algo, _, aware, _ = LEARNED[name]
    path = weight_path(crop, name)
    if algo == "qlearning":
        return QLearningAgent.load(str(path)), aware, False
    from stable_baselines3 import DQN, PPO
    return (DQN if algo == "dqn" else PPO).load(str(path), device="cpu"), aware, True


def simulate(crop, scenario, season, name, seed):
    policy, aware, sb3 = load_policy(crop, name)
    return rollout_episode(policy, crop=crop, fault_scenario=scenario, season=season,
                           fault_aware=aware, seed=int(seed), is_sb3=sb3)
