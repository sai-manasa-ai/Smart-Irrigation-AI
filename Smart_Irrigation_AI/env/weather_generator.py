"""Realistic weather generator for smart irrigation simulation.

Produces correlated temperature, relative humidity, rainfall, and simplified
evapotranspiration (ET) over 6-hour simulation steps.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class WeatherStep:
    temperature_c: float   # Ambient air temperature (°C)
    humidity_pct: float    # Relative humidity (%)
    rainfall_mm: float     # Rainfall during the step (mm)
    step_idx: int          # Simulation step index


class WeatherGenerator:
    """Generates seasonal + diurnal weather sequences with stochastic rainfall."""

    def __init__(self, hours_per_step: float = 6.0, season: str = "mixed", seed: int = 42):
        self.hours_per_step = hours_per_step
        self.season = season
        self.rng = np.random.default_rng(seed)
        self._season_base_temp = 27.0
        self._season_base_hum = 58.0
        self._rain_prob = 0.14
        self._phase_offset = 0.0

    def reset(self, rng: np.random.Generator | None = None, season: str | None = None) -> None:
        if rng is not None:
            self.rng = rng
        active_season = season or self.season
        if active_season == "mixed":
            active_season = str(self.rng.choice(["dry_hot", "temperate", "monsoon"]))

        if active_season == "dry_hot":
            self._season_base_temp = float(self.rng.uniform(31.0, 36.0))
            self._season_base_hum = float(self.rng.uniform(32.0, 48.0))
            self._rain_prob = 0.07
        elif active_season == "monsoon":
            self._season_base_temp = float(self.rng.uniform(23.0, 28.0))
            self._season_base_hum = float(self.rng.uniform(70.0, 88.0))
            self._rain_prob = 0.28
        else:  # temperate
            self._season_base_temp = float(self.rng.uniform(22.0, 28.0))
            self._season_base_hum = float(self.rng.uniform(48.0, 68.0))
            self._rain_prob = 0.15

        self._phase_offset = float(self.rng.uniform(0.0, 2.0 * np.pi))

    def sample(self, step_idx: int) -> WeatherStep:
        # Diurnal cycle (4 steps/day for 6-hour intervals)
        steps_per_day = max(1.0, 24.0 / self.hours_per_step)
        diurnal = np.sin(2.0 * np.pi * (step_idx / steps_per_day) - 0.5)

        # Slow weather front wave (multi-day trend)
        front = 3.0 * np.sin(2.0 * np.pi * step_idx / (steps_per_day * 9.0) + self._phase_offset)

        # Rainfall event (clustered lightly via front phase)
        rain_chance = self._rain_prob * (1.25 if front < 0 else 0.75)
        if self.rng.random() < rain_chance:
            rainfall_mm = float(np.clip(self.rng.gamma(shape=1.8, scale=4.2), 0.5, 28.0))
        else:
            rainfall_mm = 0.0

        # Rain cools air and raises humidity
        rain_temp_drop = 3.5 if rainfall_mm > 2.0 else 0.0
        temp = self._season_base_temp + 4.5 * diurnal + front - rain_temp_drop + self.rng.normal(0.0, 1.1)
        temp = float(np.clip(temp, 10.0, 45.0))

        rain_hum_boost = 18.0 if rainfall_mm > 2.0 else 0.0
        hum = self._season_base_hum - 11.0 * diurnal - 2.0 * front + rain_hum_boost + self.rng.normal(0.0, 4.0)
        hum = float(np.clip(hum, 15.0, 99.0))

        return WeatherStep(
            temperature_c=temp,
            humidity_pct=hum,
            rainfall_mm=rainfall_mm,
            step_idx=step_idx,
        )


def compute_evapotranspiration(
    temperature_c: float,
    humidity_pct: float,
    soil_moisture_pct: float,
    base_et_rate: float = 1.35,
    et_multiplier: float = 1.0,
) -> float:
    """Simplified weather-driven evapotranspiration loss (% soil moisture/step)."""
    # Higher temp & lower humidity increase vapor pressure deficit (VPD)
    temp_factor = max(0.25, (temperature_c - 6.0) / 22.0)
    dryness_factor = 0.55 + 0.90 * (1.0 - humidity_pct / 100.0)
    # Dry soil loses water slower than wet soil
    availability_factor = float(np.clip(soil_moisture_pct / 55.0, 0.25, 1.25))
    return float(base_et_rate * et_multiplier * temp_factor * dryness_factor * availability_factor)

