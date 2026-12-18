"""Metrics and leakage-free time-series cross-validation."""
from __future__ import annotations

import time

import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit


def metrics(y_true, y_pred, y_persist=None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    out = {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "nrmse_pct": float(100 * rmse / 3600.0),  # normalised by rated capacity (industry convention)
    }
    if y_persist is not None:
        rmse_p = float(np.sqrt(mean_squared_error(y_true, y_persist)))
        out["skill_vs_persistence_pct"] = float(100 * (1 - rmse / rmse_p))
    return out


def time_series_cv(n_splits: int, gap: int) -> TimeSeriesSplit:
    """Expanding-window splits; validation always lies strictly after training, with a gap."""
    return TimeSeriesSplit(n_splits=n_splits, gap=gap)


def cross_validate(model, X, y, cv: TimeSeriesSplit) -> dict:
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    folds = []
    t0 = time.perf_counter()
    for k, (tr, va) in enumerate(cv.split(X)):
        m = clone(model).fit(X[tr], y[tr])
        pred = m.predict(X[va])
        persist = X[va][:, _power_idx()]
        folds.append({"fold": k + 1, "n_train": len(tr), "n_val": len(va),
                      **metrics(y[va], pred, persist)})
    keys = ["r2", "rmse", "mae", "nrmse_pct", "skill_vs_persistence_pct"]
    summary = {f"{k}_mean": float(np.mean([f[k] for f in folds])) for k in keys}
    summary.update({f"{k}_std": float(np.std([f[k] for f in folds])) for k in keys})
    summary["fit_seconds"] = round(time.perf_counter() - t0, 1)
    return {"folds": folds, **summary}


def _power_idx() -> int:
    from .features import FEATURES
    return FEATURES.index("power")
