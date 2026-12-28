"""Baseline irrigation controllers for benchmarking against RL agents.

Includes:
1. FixedSchedulePolicy       - Traditional timer-based schedule (ignores weather & sensors)
2. NaiveThresholdPolicy      - Standard smart irrigation that blindly trusts raw sensor readings
3. FaultAwareHeuristicPolicy - Rule-based controller using our fused belief & weather forecast
4. OraclePolicy              - Upper-bound benchmark that sees TRUE soil moisture (unrealistic in field)
"""

from __future__ import annotations

from typing import Any, Dict
import numpy as np

from config import CROP_PROFILES, DEFAULT_CROP


class FixedSchedulePolicy:
    """Waters every `interval_steps` regardless of soil moisture or rain."""

    name = "Fixed Schedule"

    def __init__(self, interval_steps: int = 8, action: int = 2):
        self.interval_steps = interval_steps
        self.action = action

    def predict(self, obs: np.ndarray, info: Dict[str, Any] | None = None, deterministic: bool = True):
        step = info["step"] if info is not None else 0
        act = self.action if (step % self.interval_steps == 0) else 0
        return act, None


class NaiveThresholdPolicy:
    """Irrigates strictly from raw observed sensor moisture (no fault awareness)."""

    name = "Naive Threshold"

    def __init__(self, crop: str = DEFAULT_CROP):
        self.crop = CROP_PROFILES[crop]

    def predict(self, obs: np.ndarray, info: Dict[str, Any] | None = None, deterministic: bool = True):
        raw_moisture = float(obs[0]) * 100.0
        rain_mm = float(obs[4]) * 30.0
        if rain_mm >= 6.0:
            return 0, None
        if raw_moisture < self.crop.wilting_point + 5.0:
            return 3, None
        if raw_moisture < self.crop.moisture_min - 4.0:
            return 2, None
        if raw_moisture < self.crop.moisture_min + 2.0:
            return 1, None
        return 0, None


class FaultAwareHeuristicPolicy:
    """Uses physics-fused soil moisture belief, reliability score, and rainfall."""

    name = "Fault-Aware Rule"

    def __init__(self, crop: str = DEFAULT_CROP):
        self.crop = CROP_PROFILES[crop]

    def predict(self, obs: np.ndarray, info: Dict[str, Any] | None = None, deterministic: bool = True):
        raw_moisture = float(obs[0]) * 100.0
        pred_moisture = float(obs[1]) * 100.0
        temp_c = float(obs[2]) * 35.0 + 10.0
        rain_mm = float(obs[4]) * 30.0
        reliability = float(obs[5])
        fused_moisture = float(obs[8]) * 100.0

        # If reliability is low, lean heavily on the physics prediction rather than raw reading
        est_moisture = fused_moisture if reliability >= 0.35 else (0.1 * raw_moisture + 0.9 * pred_moisture)

        if rain_mm >= 5.0:
            return 0, None

        deficit = self.crop.moisture_min + 4.0 - est_moisture
        if temp_c >= 33.0:
            deficit += 1.5

        if deficit >= 14.0:
            return 3, None
        if deficit >= 7.0:
            return 2, None
        if deficit >= 1.5:
            return 1, None
        return 0, None


class OraclePolicy:
    """Upper-bound reference policy with access to hidden TRUE soil moisture."""

    name = "Oracle (Upper Bound)"

    def __init__(self, crop: str = DEFAULT_CROP):
        self.crop = CROP_PROFILES[crop]

    def predict(self, obs: np.ndarray, info: Dict[str, Any] | None = None, deterministic: bool = True):
        if info is None:
            return 0, None
        true_m = float(info["true_moisture"])
        rain_mm = float(info["rainfall_mm"])
        target = self.crop.moisture_min + 0.38 * (self.crop.moisture_max - self.crop.moisture_min)
        gap = target - (true_m + 0.9 * rain_mm)
        if gap >= 12.0:
            return 3, None
        if gap >= 6.5:
            return 2, None
        if gap >= 2.5:
            return 1, None
        return 0, None

