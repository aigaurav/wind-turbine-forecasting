"""Feature engineering: 15 temporal + rolling-window features, all known at the forecast origin t.

The target is power at t + h (h steps of 10 minutes). Every feature uses only readings
at or before t, so the same function serves training and live inference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Order matters: models are trained on this exact column order.
FEATURES: list[str] = [
    # wind (the physical driver)
    "wind_speed",               # u(t)
    "wind_speed_diff_1",        # u(t) - u(t-1): is the wind ramping?
    "wind_speed_roll_mean_6",   # 1-hour mean wind speed
    "wind_dir_sin",             # direction encoded on the unit circle so 359° ≈ 1°
    "wind_dir_cos",
    "theoretical_power",        # manufacturer curve evaluated at u(t)
    # power autocorrelation
    "power",                    # P(t): persistence signal
    "power_lag_1",              # P(t-10 min)
    "power_lag_2",              # P(t-20 min)
    "power_lag_5",              # P(t-50 min)
    "power_roll_mean_6",        # 1-hour mean power
    "power_roll_std_6",         # 1-hour volatility
    "power_roll_mean_36",       # 6-hour mean power (regime level)
    # calendar (diurnal cycle of atmospheric stability)
    "hour_sin",
    "hour_cos",
]

FEATURE_GROUPS = {
    "wind_speed": "Wind", "wind_speed_diff_1": "Wind", "wind_speed_roll_mean_6": "Wind",
    "wind_dir_sin": "Wind", "wind_dir_cos": "Wind", "theoretical_power": "Wind",
    "power": "Power history", "power_lag_1": "Power history", "power_lag_2": "Power history",
    "power_lag_5": "Power history", "power_roll_mean_6": "Rolling window",
    "power_roll_std_6": "Rolling window", "power_roll_mean_36": "Rolling window",
    "hour_sin": "Calendar", "hour_cos": "Calendar",
}

FEATURE_LABELS = {
    "wind_speed": "Wind speed now", "wind_speed_diff_1": "Wind speed change (10 min)",
    "wind_speed_roll_mean_6": "Wind speed, 1 h mean", "wind_dir_sin": "Wind direction (sin)",
    "wind_dir_cos": "Wind direction (cos)", "theoretical_power": "Theoretical power",
    "power": "Power now", "power_lag_1": "Power 10 min ago", "power_lag_2": "Power 20 min ago",
    "power_lag_5": "Power 50 min ago", "power_roll_mean_6": "Power, 1 h mean",
    "power_roll_std_6": "Power, 1 h volatility", "power_roll_mean_36": "Power, 6 h mean",
    "hour_sin": "Hour of day (sin)", "hour_cos": "Hour of day (cos)",
}

# Readings needed before the origin to compute every feature (longest window = 36).
HISTORY_STEPS = 36


def build_features(grid: pd.DataFrame) -> pd.DataFrame:
    """Compute FEATURES for every row of a regular 10-minute grid (gaps as NaN rows)."""
    p, u = grid["power"], grid["wind_speed"]
    rad = np.deg2rad(grid["wind_direction"])
    hour = grid.index.hour + grid.index.minute / 60.0
    f = pd.DataFrame(index=grid.index)
    f["wind_speed"] = u
    f["wind_speed_diff_1"] = u.diff(1)
    f["wind_speed_roll_mean_6"] = u.rolling(6, min_periods=4).mean()
    f["wind_dir_sin"] = np.sin(rad)
    f["wind_dir_cos"] = np.cos(rad)
    f["theoretical_power"] = grid["theoretical_power"]
    f["power"] = p
    f["power_lag_1"] = p.shift(1)
    f["power_lag_2"] = p.shift(2)
    f["power_lag_5"] = p.shift(5)
    f["power_roll_mean_6"] = p.rolling(6, min_periods=4).mean()
    f["power_roll_std_6"] = p.rolling(6, min_periods=4).std()
    f["power_roll_mean_36"] = p.rolling(36, min_periods=24).mean()
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return f[FEATURES]


def make_supervised(grid: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, pd.Series]:
    """Features at origin t and target P(t + horizon); rows with any gap are dropped."""
    X = build_features(grid)
    y = grid["power"].shift(-horizon).rename(f"power_t+{horizon}")
    mask = X.notna().all(axis=1) & y.notna()
    return X[mask], y[mask]
