"""Shared helpers for locally-adaptive conformal intervals (used by calibration and the API)."""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVEL_EDGES = [0, 250, 1000, 2000, 3000]  # lower edges of predicted-output bins, kW
SIGMA_FLOOR = 40.0                         # kW; keeps bands non-zero when output has been flat


def level_bin(pred) -> np.ndarray:
    p = np.asarray(pred, dtype=float)
    return np.clip(np.searchsorted(LEVEL_EDGES, p, side="right") - 1, 0, len(LEVEL_EDGES) - 1)


def scale(X: pd.DataFrame | pd.Series) -> np.ndarray:
    """Local volatility used to normalise residuals: floor + 1-hour std of power."""
    return SIGMA_FLOOR + np.asarray(X["power_roll_std_6"], dtype=float)


def interval(pred: float, roll_std: float, cal: dict, rated: float) -> dict | None:
    if not cal or "q" not in cal:
        return None
    w = cal["q"][int(level_bin(pred))] * (SIGMA_FLOOR + roll_std)
    # Upper cap matches the model's clip: this turbine logs up to ~3,618 kW at "3,600 kW" rated.
    return {"lo": float(max(0.0, pred - w)), "hi": float(min(1.01 * rated, pred + w)), "coverage": 0.9}
