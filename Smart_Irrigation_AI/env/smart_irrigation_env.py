"""Gymnasium-compatible Smart Irrigation Environment with Sensor Faults.

Observation vector (9 float32 values):
  0: raw_sensor_moisture / 100.0         (Observed soil moisture, potentially faulty)
  1: predicted_moisture / 100.0          (Physics-based predicted moisture; equals raw if fault_aware=False)
  2: (temperature_c - 10.0) / 35.0       (Normalized temperature)
  3: humidity_pct / 100.0                (Normalized relative humidity)
  4: min(rainfall_mm, 30.0) / 30.0       (Normalized rainfall)
  5: sensor_reliability                  (Estimated trust in [0, 1]; fixed at 1.0 if fault_aware=False)
  6: clip(residual / 30.0, -1, 1)        (Signed innovation residual; 0.0 if fault_aware=False)
  7: prev_irrigation_delta / 15.0        (Previous irrigation action strength)
  8: fused_moisture / 100.0              (Adaptive belief; equals raw if fault_aware=False)

Actions (Discrete(4)):
  0 -> No Irrigation (0 L)
  1 -> Low           (12 L)
  2 -> Medium        (24 L)
  3 -> High          (40 L)
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from config import (
    ACTION_LITERS,
    ACTION_MOISTURE_DELTA,
    CROP_PROFILES,
    DEFAULT_CROP,
    DEFAULT_SEED,
    EPISODE_STEPS,
    HOURS_PER_STEP,
    REWARD_CONFIG,
    SOIL_CONFIG,
)
from env.sensor_faults import ReliabilityEstimate, SensorFaultInjector, SensorHealthEstimator
from env.weather_generator import WeatherGenerator, WeatherStep, compute_evapotranspiration

# Support standard Gymnasium when installed, with a minimal fallback for lightweight
# NumPy-only environments (e.g. running tabular Q-Learning & baselines before installing SB3).
try:
    import gymnasium as gym
    from gymnasium import spaces

    GYMNASIUM_AVAILABLE = True
except ImportError:  # pragma: no cover
    GYMNASIUM_AVAILABLE = False

    class _FallbackEnv:
        metadata: Dict[str, Any] = {}

        def reset(self, *, seed: int | None = None, options: dict | None = None):
            pass

    class _FallbackDiscrete:
        def __init__(self, n: int):
            self.n = int(n)

        def sample(self) -> int:
            return int(np.random.randint(self.n))

    class _FallbackBox:
        def __init__(self, low: np.ndarray, high: np.ndarray, dtype=np.float32):
            self.low = np.asarray(low, dtype=dtype)
            self.high = np.asarray(high, dtype=dtype)
            self.shape = self.low.shape
            self.dtype = dtype

        def sample(self) -> np.ndarray:
            return np.random.uniform(self.low, self.high).astype(self.dtype)

    class _FallbackGym:
        Env = _FallbackEnv

    class _FallbackSpaces:
        Discrete = _FallbackDiscrete
        Box = _FallbackBox

    gym = _FallbackGym()
    spaces = _FallbackSpaces()


class SmartIrrigationEnv(gym.Env):
    """Sensor-Fault-Aware Smart Irrigation RL Environment."""

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        crop: str = DEFAULT_CROP,
        fault_scenario: str = "mixed",
        season: str = "mixed",
        fault_aware: bool = True,
        episode_steps: int = EPISODE_STEPS,
        seed: int = DEFAULT_SEED,
        render_mode: str | None = None,
    ):
        super().__init__()
        if crop not in CROP_PROFILES:
            raise ValueError(f"Unknown crop '{crop}'. Choose from {list(CROP_PROFILES.keys())}.")

        self.crop_name = crop
        self.crop = CROP_PROFILES[crop]
        self.fault_scenario = fault_scenario
        self.season = season
        self.fault_aware = fault_aware
        self.episode_steps = episode_steps
        self.render_mode = render_mode

        self._rng = np.random.default_rng(seed)
        self.weather_gen = WeatherGenerator(hours_per_step=HOURS_PER_STEP, season=season, seed=seed)
        self.fault_injector = SensorFaultInjector(scenario=fault_scenario, seed=seed)
        self.health_estimator = SensorHealthEstimator(
            et_multiplier=self.crop.et_multiplier,
            saturation_point=self.crop.saturation_point,
        )

        self.action_space = spaces.Discrete(len(ACTION_MOISTURE_DELTA))
        low = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0], dtype=np.float32)
        high = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Dynamic state
        self.step_idx: int = 0
        self.true_moisture: float = 55.0
        self.prev_action: int = 0
        self.prev_irrigation_delta: float = 0.0
        self.current_weather: WeatherStep | None = None
        self.last_obs_moisture: float = 55.0
        self.last_est: ReliabilityEstimate | None = None
        self.last_fault_type: str = "none"
        self.last_is_faulty: bool = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        opts = options or {}
        scenario = opts.get("fault_scenario", self.fault_scenario)
        season = opts.get("season", self.season)

        self.step_idx = 0
        self.prev_action = 0
        self.prev_irrigation_delta = 0.0

        lo, hi = SOIL_CONFIG["init_moisture_range"]
        # Shift initial moisture around the selected crop's optimal range
        crop_mid = 0.5 * (self.crop.moisture_min + self.crop.moisture_max)
        self.true_moisture = float(np.clip(self._rng.uniform(crop_mid - 10.0, crop_mid + 10.0), lo - 15.0, hi + 15.0))

        self.weather_gen.reset(rng=self._rng, season=season)
        self.fault_injector.reset(rng=self._rng, scenario=scenario)

        self.current_weather = self.weather_gen.sample(self.step_idx)
        reading = self.fault_injector.read(self.true_moisture, self.step_idx)
        self.last_obs_moisture = reading.raw_value
        self.last_fault_type = reading.fault_type
        self.last_is_faulty = reading.is_faulty
        self.last_est = self.health_estimator.reset(reading.raw_value)

        obs = self._build_observation(self.last_obs_moisture, self.current_weather, self.last_est)
        info = self._build_info(
            action=0,
            water_liters=0.0,
            stress=self._compute_crop_stress(self.true_moisture),
            unnecessary=False,
        )
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action = int(np.clip(action, 0, self.action_space.n - 1))
        irrig_delta = float(ACTION_MOISTURE_DELTA[action])
        water_liters = float(ACTION_LITERS[action])
        assert self.current_weather is not None

        # 1. Check if watering was unnecessary (true moisture already comfortably moist)
        unnecessary_irrigation = (
            action > 0
            and self.true_moisture >= (self.crop.moisture_min + 0.55 * (self.crop.moisture_max - self.crop.moisture_min))
        )

        # 2. Advance true soil moisture physics using the weather of the current step
        et_loss = compute_evapotranspiration(
            temperature_c=self.current_weather.temperature_c,
            humidity_pct=self.current_weather.humidity_pct,
            soil_moisture_pct=self.true_moisture,
            base_et_rate=SOIL_CONFIG["base_et_rate"],
            et_multiplier=self.crop.et_multiplier,
        )
        rain_gain = self.current_weather.rainfall_mm * SOIL_CONFIG["rain_absorption"]
        process_noise = float(self._rng.normal(0.0, SOIL_CONFIG["process_noise_std"]))

        next_moisture = self.true_moisture + irrig_delta + rain_gain - et_loss + process_noise
        if next_moisture > self.crop.saturation_point:
            next_moisture -= (next_moisture - self.crop.saturation_point) * SOIL_CONFIG["drainage_rate"]
        self.true_moisture = float(np.clip(next_moisture, 0.0, 100.0))

        # 3. Compute reward & crop stress on TRUE soil state
        stress = self._compute_crop_stress(self.true_moisture)
        reward = self._compute_reward(
            true_moisture=self.true_moisture,
            action=action,
            water_liters=water_liters,
            stress=stress,
            unnecessary=unnecessary_irrigation,
        )

        # 4. Advance clock, sample next weather, sensor reading, and reliability estimate
        self.step_idx += 1
        self.prev_action = action
        self.prev_irrigation_delta = irrig_delta
        self.current_weather = self.weather_gen.sample(self.step_idx)

        reading = self.fault_injector.read(self.true_moisture, self.step_idx)
        self.last_obs_moisture = reading.raw_value
        self.last_fault_type = reading.fault_type
        self.last_is_faulty = reading.is_faulty
        self.last_est = self.health_estimator.update(
            raw_reading=reading.raw_value,
            prev_irrigation_delta=irrig_delta,
            rainfall_mm=self.current_weather.rainfall_mm,
            temperature_c=self.current_weather.temperature_c,
            humidity_pct=self.current_weather.humidity_pct,
            is_dropout=reading.is_dropout,
        )

        terminated = False
        truncated = self.step_idx >= self.episode_steps

        obs = self._build_observation(self.last_obs_moisture, self.current_weather, self.last_est)
        info = self._build_info(
            action=action,
            water_liters=water_liters,
            stress=stress,
            unnecessary=unnecessary_irrigation,
        )
        return obs, float(reward), terminated, truncated, info

    def _compute_crop_stress(self, true_moisture: float) -> float:
        """Continuous crop stress indicator in [0, 1] (0 = optimal, 1 = severe stress)."""
        if self.crop.moisture_min <= true_moisture <= self.crop.moisture_max:
            return 0.0
        if true_moisture < self.crop.moisture_min:
            span = max(1.0, self.crop.moisture_min - self.crop.wilting_point)
            return float(np.clip((self.crop.moisture_min - true_moisture) / span, 0.0, 1.0))
        span = max(1.0, self.crop.saturation_point - self.crop.moisture_max)
        return float(np.clip((true_moisture - self.crop.moisture_max) / span, 0.0, 1.0))

    def _compute_reward(
        self,
        true_moisture: float,
        action: int,
        water_liters: float,
        stress: float,
        unnecessary: bool,
    ) -> float:
        rc = REWARD_CONFIG
        reward = 0.0

        # Healthy moisture band bonus
        if self.crop.moisture_min <= true_moisture <= self.crop.moisture_max:
            center = 0.5 * (self.crop.moisture_min + self.crop.moisture_max)
            half_band = 0.5 * (self.crop.moisture_max - self.crop.moisture_min)
            closeness = 1.0 - 0.35 * abs(true_moisture - center) / max(1.0, half_band)
            reward += rc["healthy_bonus"] * closeness
        elif true_moisture < self.crop.moisture_min:
            deficit = self.crop.moisture_min - true_moisture
            reward -= rc["drought_penalty_coef"] * self.crop.stress_weight * (deficit + 0.06 * deficit ** 2)
            if true_moisture <= self.crop.wilting_point:
                reward -= rc["severe_wilting_penalty"]
        else:
            excess = true_moisture - self.crop.moisture_max
            reward -= rc["overwater_penalty_coef"] * (excess + 0.04 * excess ** 2)

        # Water conservation cost
        reward -= rc["water_cost_per_liter"] * water_liters

        # Penalize false-alarm watering when soil is already adequately wet
        if unnecessary:
            reward -= rc["unnecessary_irrigation_penalty"] * (0.5 + 0.5 * action)

        # Small smoothness penalty for abrupt pump toggling
        if action != self.prev_action and action > 0:
            reward -= rc["pump_switch_penalty"]

        return float(reward)

    def _build_observation(
        self,
        raw_moisture: float,
        weather: WeatherStep,
        est: ReliabilityEstimate,
    ) -> np.ndarray:
        raw_norm = float(np.clip(raw_moisture / 100.0, 0.0, 1.0))
        temp_norm = float(np.clip((weather.temperature_c - 10.0) / 35.0, 0.0, 1.0))
        hum_norm = float(np.clip(weather.humidity_pct / 100.0, 0.0, 1.0))
        rain_norm = float(np.clip(weather.rainfall_mm / 30.0, 0.0, 1.0))
        prev_irrig_norm = float(np.clip(self.prev_irrigation_delta / max(ACTION_MOISTURE_DELTA), 0.0, 1.0))

        if self.fault_aware:
            pred_norm = float(np.clip(est.predicted_moisture / 100.0, 0.0, 1.0))
            rel = float(np.clip(est.reliability, 0.0, 1.0))
            res_norm = float(np.clip(est.residual / 30.0, -1.0, 1.0))
            fused_norm = float(np.clip(est.fused_moisture / 100.0, 0.0, 1.0))
        else:
            # Naive ablation mode: agent trusts the raw sensor completely
            pred_norm = raw_norm
            rel = 1.0
            res_norm = 0.0
            fused_norm = raw_norm

        return np.array(
            [raw_norm, pred_norm, temp_norm, hum_norm, rain_norm, rel, res_norm, prev_irrig_norm, fused_norm],
            dtype=np.float32,
        )

    def _build_info(
        self,
        action: int,
        water_liters: float,
        stress: float,
        unnecessary: bool,
    ) -> Dict[str, Any]:
        assert self.current_weather is not None and self.last_est is not None
        return {
            "step": self.step_idx,
            "crop": self.crop_name,
            "true_moisture": round(self.true_moisture, 3),
            "observed_moisture": round(self.last_obs_moisture, 3),
            "predicted_moisture": round(self.last_est.predicted_moisture, 3),
            "fused_moisture": round(self.last_est.fused_moisture, 3),
            "residual": round(self.last_est.residual, 3),
            "sensor_reliability": round(self.last_est.reliability, 4),
            "suspected_fault": bool(self.last_est.suspected_fault),
            "actual_fault": bool(self.last_is_faulty),
            "fault_type": self.last_fault_type,
            "temperature_c": round(self.current_weather.temperature_c, 2),
            "humidity_pct": round(self.current_weather.humidity_pct, 2),
            "rainfall_mm": round(self.current_weather.rainfall_mm, 2),
            "action": action,
            "water_liters": water_liters,
            "crop_stress": round(stress, 4),
            "healthy": bool(self.crop.moisture_min <= self.true_moisture <= self.crop.moisture_max),
            "unnecessary_irrigation": bool(unnecessary),
            "moisture_min": self.crop.moisture_min,
            "moisture_max": self.crop.moisture_max,
        }

    def render(self) -> str | None:
        if self.current_weather is None or self.last_est is None:
            return None
        line = (
            f"Step {self.step_idx:03d} | True={self.true_moisture:5.1f}% | "
            f"Raw={self.last_obs_moisture:5.1f}% ({self.last_fault_type:<10}) | "
            f"Fused={self.last_est.fused_moisture:5.1f}% | Rel={self.last_est.reliability:.2f} | "
            f"Rain={self.current_weather.rainfall_mm:4.1f}mm | T={self.current_weather.temperature_c:4.1f}C"
        )
        if self.render_mode == "ansi":
            return line
        return None

