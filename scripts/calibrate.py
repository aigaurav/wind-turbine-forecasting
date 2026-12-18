"""Locally-adaptive split-conformal prediction intervals for every horizon.

Calibration residuals are the out-of-fold errors from all TimeSeriesSplit validation blocks in the
training period (Jan–Sep), so they cover several seasons rather than one window. Each residual is
normalised by the turbine's recent volatility,

    score = |y - ŷ| / (SIGMA_FLOOR + power_roll_std_6),

and the 90% conformal quantile of the score is taken per output-level bin (errors are tiny near 0 kW
and near rated power). At inference the half-width is ``q * (SIGMA_FLOOR + power_roll_std_6)``, so
bands widen automatically when output is jumping around. Coverage is then measured once on the
untouched Oct–Dec hold-out with the production models.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wind_forecast.config import load_config, path
from wind_forecast.data import load_clean
from wind_forecast.evaluation import time_series_cv
from wind_forecast.features import make_supervised
from wind_forecast.intervals import LEVEL_EDGES, SIGMA_FLOOR, level_bin, scale
from wind_forecast.models import random_forest

ALPHA = 0.10


def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    n = len(scores)
    return float(np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))


def main():
    cfg = load_config()
    art = path(cfg["paths"]["artifacts_dir"])
    best = json.loads((art / "summary.json").read_text())["tuning"]["best_params"]
    grid = load_clean()
    test_start = pd.Timestamp(cfg["split"]["test_start"])
    cv = time_series_cv(cfg["cv"]["n_splits"], cfg["cv"]["gap"])
    out = {"method": "locally-adaptive split conformal (out-of-fold TimeSeriesSplit residuals)",
           "alpha": ALPHA, "sigma_floor": SIGMA_FLOOR}
    for h in cfg["horizon"]["all"]:
        X, y = make_supervised(grid, h)
        tr, te = X.index < test_start, X.index >= test_start
        Xtr, ytr = X[tr].values, y[tr].values
        scores, preds = [], []
        for a, b in cv.split(Xtr):
            m = random_forest(42, **{**best, "n_estimators": 120}).fit(Xtr[a], ytr[a])
            p = m.predict(Xtr[b])
            scores.append(np.abs(ytr[b] - p) / scale(X[tr].iloc[b]))
            preds.append(p)
        s, p = np.concatenate(scores), np.concatenate(preds)
        bins = level_bin(p)
        q = [conformal_quantile(s[bins == k]) if (bins == k).sum() > 50 else conformal_quantile(s)
             for k in range(len(LEVEL_EDGES))]

        prod = joblib.load(path(cfg["paths"]["models_dir"]) / f"rf_h{h}.joblib")
        pt = prod.predict(X[te].values)
        w = np.asarray(q)[level_bin(pt)] * scale(X[te])
        lo, hi = np.maximum(pt - w, 0), np.minimum(pt + w, 1.01 * cfg["data"]["rated_power_kw"])
        yt = y[te].values
        cov = float(np.mean((yt >= lo) & (yt <= hi)))
        out[str(h)] = {"level_edges": LEVEL_EDGES, "q": [round(v, 4) for v in q], "n_calibration": len(s),
                       "test_coverage": round(cov, 4), "mean_width": round(float(np.mean(hi - lo)), 1),
                       "median_width": round(float(np.median(hi - lo)), 1)}
        print(f"h={h:>2}: n_cal {len(s):,} | q per level {[round(v, 2) for v in q]} | "
              f"hold-out coverage {cov:.1%} | median width {np.median(hi - lo):.0f} kW", flush=True)
    (art / "intervals.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
