"""Sensor fault injector and physics-consistency reliability estimator.

Fault modes supported:
- none:       Only small healthy sensor Gaussian noise
- noise:      Severe intermittent/continuous measurement noise
- spike_low:  Sudden false-dryness drops (classic trigger for unnecessary watering)
- spike_high: Sudden false-wetness spikes (risks under-watering/drought stress)
- stuck:      Sensor freezes at an old reading while real moisture evolves
- drift:      Progressive positive or negative calibration drift
- dropout:    Missing/NaN or out-of-range readings (simulated as 0/100 or NaN)
- mixed:      Random episodes/windows combining multiple realistic faults
"""

from collections import deque
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from config import RELIABILITY_CONFIG, SOIL_CONFIG
from env.weather_generator import compute_evapotranspiration


@dataclass
class SensorReading:
    raw_value: float         # Raw reading after fault injection (clipped to [0, 100] for obs)
    is_faulty: bool          # Ground-truth fault indicator (ONLY for evaluation/metrics, never fed to agent)
    fault_type: str          # Active fault type label (for logging & dashboard)
    is_dropout: bool         # True if reading was NaN/out-of-range


class SensorFaultInjector:
    """Injects realistic agricultural soil-moisture sensor faults."""

    def __init__(self, scenario: str = "mixed", seed: int = 42):
        self.scenario = scenario
        self.rng = np.random.default_rng(seed)
        self._stuck_value: float | None = None
        self._stuck_remaining: int = 0
        self._drift_rate: float = 0.0
        self._drift_accum: float = 0.0
        self._drift_active: bool = False
        self._active_mode: str = scenario

    def reset(self, rng: np.random.Generator | None = None, scenario: str | None = None) -> None:
        if rng is not None:
            self.rng = rng
        if scenario is not None:
            self.scenario = scenario
        self._stuck_value = None
        self._stuck_remaining = 0
        self._drift_accum = 0.0
        self._drift_rate = 0.0
        self._drift_active = False
        self._active_mode = self.scenario

        if self.scenario == "drift":
            direction = -1.0 if self.rng.random() < 0.6 else 1.0  # Bias slightly toward false-dry drift
            self._drift_rate = direction * float(self.rng.uniform(0.30, 0.75))
            self._drift_active = True
        elif self.scenario == "mixed":
            direction = -1.0 if self.rng.random() < 0.55 else 1.0
            self._drift_rate = direction * float(self.rng.uniform(0.18, 0.45))
            self._drift_active = self.rng.random() < 0.5

    def read(self, true_moisture: float, step_idx: int) -> SensorReading:
        clean_std = SOIL_CONFIG["sensor_clean_noise_std"]
        value = true_moisture + float(self.rng.normal(0.0, clean_std))
        is_faulty = False
        fault_type = "none"
        is_dropout = False

        mode = self.scenario

        # Handle active stuck window
        if self._stuck_remaining > 0 and self._stuck_value is not None:
            value = self._stuck_value
            self._stuck_remaining -= 1
            return SensorReading(
                raw_value=float(np.clip(value, 0.0, 100.0)),
                is_faulty=True,
                fault_type="stuck",
                is_dropout=False,
            )

        if mode == "none":
            pass
        elif mode == "noise":
            value = true_moisture + float(self.rng.normal(0.0, 12.0))
            if abs(value - true_moisture) > 5.0:
                is_faulty = True
                fault_type = "noise"
        elif mode == "spike_low":
            if self.rng.random() < 0.22:
                value = true_moisture - float(self.rng.uniform(22.0, 45.0))
                is_faulty = True
                fault_type = "spike_low"
        elif mode == "spike_high":
            if self.rng.random() < 0.22:
                value = true_moisture + float(self.rng.uniform(22.0, 42.0))
                is_faulty = True
                fault_type = "spike_high"
        elif mode == "stuck":
            if step_idx >= 5 and self.rng.random() < 0.14:
                self._stuck_value = float(np.clip(value, 0.0, 100.0))
                self._stuck_remaining = int(self.rng.integers(5, 16))
                value = self._stuck_value
                is_faulty = True
                fault_type = "stuck"
        elif mode == "drift":
            if self._drift_active and step_idx >= 4:
                self._drift_accum += self._drift_rate
                value += self._drift_accum
                if abs(self._drift_accum) > 4.0:
                    is_faulty = True
                    fault_type = "drift"
        elif mode == "dropout":
            if self.rng.random() < 0.18:
                # Simulate sensor disconnect / short circuit
                value = 0.0 if self.rng.random() < 0.7 else 100.0
                is_faulty = True
                is_dropout = True
                fault_type = "dropout"
        elif mode == "mixed":
            # Drift component
            if self._drift_active and step_idx >= 8:
                self._drift_accum += self._drift_rate
                value += self._drift_accum
                if abs(self._drift_accum) > 4.5:
                    is_faulty = True
                    fault_type = "drift"

            roll = self.rng.random()
            if roll < 0.11:
                value = true_moisture - float(self.rng.uniform(20.0, 42.0))
                is_faulty, fault_type = True, "spike_low"
            elif roll < 0.18:
                value = true_moisture + float(self.rng.uniform(20.0, 38.0))
                is_faulty, fault_type = True, "spike_high"
            elif roll < 0.23 and step_idx >= 5:
                self._stuck_value = float(np.clip(value, 0.0, 100.0))
                self._stuck_remaining = int(self.rng.integers(5, 13))
                value = self._stuck_value
                is_faulty, fault_type = True, "stuck"
            elif roll < 0.28:
                value = 0.0 if self.rng.random() < 0.7 else 100.0
                is_faulty, is_dropout, fault_type = True, True, "dropout"
            elif roll < 0.38:
                value += float(self.rng.normal(0.0, 9.0))
                if abs(value - true_moisture) > 5.0:
                    is_faulty, fault_type = True, "noise"

        return SensorReading(
            raw_value=float(np.clip(value, 0.0, 100.0)),
            is_faulty=is_faulty,
            fault_type=fault_type,
            is_dropout=is_dropout,
        )


@dataclass
class ReliabilityEstimate:
    reliability: float        # Estimated sensor trust score in [0, 1]
    predicted_moisture: float # Physics model prediction before reading fusion
    fused_moisture: float     # Adaptive Kalman-like fused soil moisture estimate
    residual: float           # Signed residual (raw_reading - predicted_moisture)
    suspected_fault: bool     # Binary flag raised when reliability < 0.55


class SensorHealthEstimator:
    """Estimates soil-sensor reliability without seeing ground-truth moisture.

    Combines four physics-based consistency checks:
    1. Innovation residual vs. soil water-balance prediction
    2. Out-of-range / disconnect / extreme rail saturation (0% or 100%)
    3. Stuck-at detection (near-zero variation over rolling window)
    4. Cross-signal check against rainfall and irrigation (e.g., flat/dropping after heavy rain)
    """

    def __init__(self, et_multiplier: float = 1.0, saturation_point: float = 82.0):
        self.et_multiplier = et_multiplier
        self.saturation_point = saturation_point
        self.belief: float = 55.0
        self.reliability: float = 1.0
        self._recent_readings: deque[float] = deque(maxlen=RELIABILITY_CONFIG["stuck_window"])

    def reset(self, initial_reading: float) -> ReliabilityEstimate:
        self.belief = float(np.clip(initial_reading, 5.0, 95.0))
        self.reliability = 0.95
        self._recent_readings.clear()
        self._recent_readings.append(initial_reading)
        return ReliabilityEstimate(
            reliability=self.reliability,
            predicted_moisture=self.belief,
            fused_moisture=self.belief,
            residual=0.0,
            suspected_fault=False,
        )

    def predict_next(
        self,
        prev_irrigation_delta: float,
        rainfall_mm: float,
        temperature_c: float,
        humidity_pct: float,
    ) -> float:
        et = compute_evapotranspiration(
            temperature_c=temperature_c,
            humidity_pct=humidity_pct,
            soil_moisture_pct=self.belief,
            base_et_rate=SOIL_CONFIG["base_et_rate"],
            et_multiplier=self.et_multiplier,
        )
        rain_gain = rainfall_mm * SOIL_CONFIG["rain_absorption"]
        pred = self.belief + prev_irrigation_delta + rain_gain - et
        if pred > self.saturation_point:
            pred -= (pred - self.saturation_point) * SOIL_CONFIG["drainage_rate"]
        return float(np.clip(pred, 0.0, 100.0))

    def update(
        self,
        raw_reading: float,
        prev_irrigation_delta: float,
        rainfall_mm: float,
        temperature_c: float,
        humidity_pct: float,
        is_dropout: bool = False,
    ) -> ReliabilityEstimate:
        predicted = self.predict_next(
            prev_irrigation_delta=prev_irrigation_delta,
            rainfall_mm=rainfall_mm,
            temperature_c=temperature_c,
            humidity_pct=humidity_pct,
        )
        residual = raw_reading - predicted
        abs_res = abs(residual)

        # 1. Innovation residual penalty (exponential decay with mismatch)
        res_scale = RELIABILITY_CONFIG["residual_scale"]
        inst_reliability = float(np.exp(-((abs_res / res_scale) ** 2)))

        # 2. Extreme rail / dropout check
        if is_dropout or raw_reading <= 1.0 or raw_reading >= 99.0:
            inst_reliability = min(inst_reliability, 0.05)

        # 3. Stuck-sensor detection
        self._recent_readings.append(raw_reading)
        if len(self._recent_readings) == self._recent_readings.maxlen:
            spread = max(self._recent_readings) - min(self._recent_readings)
            expected_change = abs(prev_irrigation_delta + rainfall_mm * SOIL_CONFIG["rain_absorption"])
            if spread < RELIABILITY_CONFIG["stuck_epsilon"] and (expected_change > 1.0 or abs_res > 2.5):
                inst_reliability = min(inst_reliability, 0.15)
            elif spread < RELIABILITY_CONFIG["stuck_epsilon"]:
                inst_reliability = min(inst_reliability, 0.45)

        # 4. Rainfall / irrigation cross-check
        rain_thresh = RELIABILITY_CONFIG["rain_mismatch_mm"]
        if (rainfall_mm >= rain_thresh or prev_irrigation_delta >= 9.0) and residual < -5.0:
            inst_reliability = min(inst_reliability, 0.12)

        # Smooth reliability slightly while reacting fast to sharp faults
        alpha = RELIABILITY_CONFIG["ema_alpha"]
        if inst_reliability < self.reliability:
            # Drop rapidly on sudden anomalies
            self.reliability = 0.70 * inst_reliability + 0.30 * self.reliability
        else:
            # Recover cautiously once sensor proves consistent again
            self.reliability = alpha * inst_reliability + (1.0 - alpha) * self.reliability
        self.reliability = float(np.clip(self.reliability, 0.0, 1.0))

        # Adaptive Kalman-like fusion: trust physics model when reliability is low
        # Small floor (0.04) allows slow re-anchoring if true soil drifts unexpectedly
        gain = float(np.clip(self.reliability * 0.80, 0.04, 0.82))
        if is_dropout or abs_res > 18.0:
            gain = 0.02
        fused = gain * raw_reading + (1.0 - gain) * predicted
        self.belief = float(np.clip(fused, 0.0, 100.0))

        return ReliabilityEstimate(
            reliability=self.reliability,
            predicted_moisture=predicted,
            fused_moisture=self.belief,
            residual=float(residual),
            suspected_fault=self.reliability < 0.55,
        )


def compute_fault_detection_metrics(y_true_fault: Tuple[bool, ...] | list, y_pred_fault: Tuple[bool, ...] | list) -> dict:
    """Compute precision, recall, F1, and accuracy for fault detection."""
    yt = np.asarray(y_true_fault, dtype=bool)
    yp = np.asarray(y_pred_fault, dtype=bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum(~yt & yp))
    fn = int(np.sum(yt & ~yp))
    tn = int(np.sum(~yt & ~yp))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / max(1, len(yt))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
    }

