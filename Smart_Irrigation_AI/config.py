"""Central configuration for Sensor-Fault-Aware Smart Irrigation RL project."""

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class CropProfile:
    name: str
    moisture_min: float       # Lower healthy threshold (%)
    moisture_max: float       # Upper healthy threshold (%)
    wilting_point: float      # Severe drought stress (%)
    saturation_point: float   # Waterlogging / drainage onset (%)
    et_multiplier: float      # Crop coefficient (Kc)
    stress_weight: float      # Relative penalty for drought stress


CROP_PROFILES: Dict[str, CropProfile] = {
    "tomato": CropProfile(
        name="Tomato",
        moisture_min=45.0,
        moisture_max=68.0,
        wilting_point=25.0,
        saturation_point=82.0,
        et_multiplier=1.05,
        stress_weight=1.2,
    ),
    "wheat": CropProfile(
        name="Wheat",
        moisture_min=38.0,
        moisture_max=60.0,
        wilting_point=20.0,
        saturation_point=78.0,
        et_multiplier=0.85,
        stress_weight=1.0,
    ),
    "rice": CropProfile(
        name="Rice",
        moisture_min=58.0,
        moisture_max=82.0,
        wilting_point=35.0,
        saturation_point=94.0,
        et_multiplier=1.20,
        stress_weight=1.35,
    ),
}

# Discrete irrigation action levels (percentage points added to soil moisture per step)
# and corresponding water volume in liters per plot (for dashboard & reporting).
ACTION_LABELS: Dict[int, str] = {
    0: "No Irrigation",
    1: "Low",
    2: "Medium",
    3: "High",
}
ACTION_MOISTURE_DELTA: Tuple[float, ...] = (0.0, 4.5, 9.0, 15.0)
ACTION_LITERS: Tuple[float, ...] = (0.0, 12.0, 24.0, 40.0)

# Simulation settings
EPISODE_STEPS: int = 120          # e.g., 120 six-hour intervals = 30-day crop cycle
HOURS_PER_STEP: float = 6.0
DEFAULT_CROP: str = "tomato"
DEFAULT_SEED: int = 42

# Fault scenarios evaluated across the benchmark
FAULT_SCENARIOS: Tuple[str, ...] = (
    "none",
    "noise",
    "spike_low",
    "spike_high",
    "stuck",
    "drift",
    "dropout",
    "mixed",
)

# Soil physics parameters (moisture % per 6-hour step)
SOIL_CONFIG = {
    "base_et_rate": 1.35,           # Base evapotranspiration rate
    "rain_absorption": 0.90,        # Fraction of rain converted to soil moisture (%)
    "drainage_rate": 0.22,          # Fraction above saturation drained per step
    "process_noise_std": 0.35,      # Natural soil variability
    "init_moisture_range": (48.0, 66.0),
    "sensor_clean_noise_std": 1.0,  # Typical healthy capacitive sensor noise (%)
}

# Reward weights (tuned for balanced moisture health, water saving, and fault rejection)
REWARD_CONFIG = {
    "healthy_bonus": 2.0,
    "water_cost_per_liter": 0.045,
    "drought_penalty_coef": 0.14,
    "severe_wilting_penalty": 4.0,
    "overwater_penalty_coef": 0.08,
    "unnecessary_irrigation_penalty": 0.8,
    "pump_switch_penalty": 0.05,
}

# Sensor reliability estimator settings
RELIABILITY_CONFIG = {
    "residual_scale": 8.0,          # Residual (%) where reliability drops steeply
    "stuck_epsilon": 0.20,          # Reading delta below this counts as unchanged
    "stuck_window": 4,              # Steps of unchanged readings to flag stuck sensor
    "rain_mismatch_mm": 6.0,        # Significant rain threshold for cross-check
    "ema_alpha": 0.35,              # Smoothing factor for reliability score
}

# Default RL training hyperparameters
Q_LEARNING_CONFIG = {
    "episodes": 800,
    "alpha": 0.12,
    "gamma": 0.96,
    "epsilon_start": 1.0,
    "epsilon_end": 0.04,
    "epsilon_decay": 0.994,
}

DQN_CONFIG = {
    "total_timesteps": 100_000,
    "learning_rate": 3e-4,
    "buffer_size": 50_000,
    "learning_starts": 2_000,
    "batch_size": 64,
    "gamma": 0.97,
    "target_update_interval": 1_000,
    "exploration_fraction": 0.25,
    "exploration_final_eps": 0.05,
}

PPO_CONFIG = {
    "total_timesteps": 120_000,
    "learning_rate": 3e-4,
    "n_steps": 1_024,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.97,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
}

# Output directories
MODELS_DIR = "outputs/models"
RESULTS_DIR = "outputs/results"
PLOTS_DIR = "outputs/plots"

