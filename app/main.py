"""FastAPI service: forecasting API + the project website.

    uvicorn app.main:app --port 8030
"""
from __future__ import annotations

import json
from datetime import datetime
from functools import cache, lru_cache
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from wind_forecast import __version__
from wind_forecast.config import load_config, path
from wind_forecast.data import clean, theoretical_power
from wind_forecast.features import FEATURES, HISTORY_STEPS, build_features
from wind_forecast.intervals import interval

STATIC = Path(__file__).parent / "static"
CFG = load_config()
ART = path(CFG["paths"]["artifacts_dir"])
MODELS = path(CFG["paths"]["models_dir"])
HORIZONS: list[int] = CFG["horizon"]["all"]
RATED = float(CFG["data"]["rated_power_kw"])

app = FastAPI(
    title="Wind Turbine Power Forecasting API",
    version=__version__,
    description="Short-term (10 min – 6 h) power forecasts for a 3.6 MW wind turbine from SCADA history.",
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


# --------------------------------------------------------------------------- state
@lru_cache(maxsize=1)
def summary() -> dict:
    return json.loads((ART / "summary.json").read_text())


@lru_cache(maxsize=1)
def intervals() -> dict:
    p = ART / "intervals.json"
    return json.loads(p.read_text()) if p.exists() else {}


@lru_cache(maxsize=1)
def test_predictions() -> pd.DataFrame:
    return pd.read_csv(ART / "test_predictions.csv", parse_dates=["timestamp", "target_time"])


@lru_cache(maxsize=1)
def grid() -> pd.DataFrame:
    return pd.read_csv(path(CFG["data"]["processed_path"]), parse_dates=["timestamp"], index_col="timestamp")


@lru_cache(maxsize=1)
def grid_features() -> pd.DataFrame:
    return build_features(grid())


@lru_cache(maxsize=1)
def curve_table() -> pd.DataFrame:
    return pd.read_csv(ART / "power_curve_table.csv")


@cache
def model(h: int):
    p = MODELS / f"rf_h{h}.joblib"
    if not p.exists():
        raise HTTPException(503, f"model for horizon {h} not trained; run `make train`")
    return joblib.load(p)


def _forecast_row(x: np.ndarray) -> list[dict]:
    """Point forecast + calibrated 90% interval for every horizon from one feature vector."""
    roll_std = float(x[FEATURES.index("power_roll_std_6")])
    out = []
    for h in HORIZONS:
        p = float(model(h).predict(x.reshape(1, -1))[0])
        out.append({"steps": h, "minutes": 10 * h, "power": round(p, 1),
                    "interval": interval(p, roll_std, intervals().get(str(h)), RATED)})
    return out


# --------------------------------------------------------------------------- schemas
class Reading(BaseModel):
    timestamp: datetime
    power: float = Field(..., ge=-100, le=5000, description="Active power, kW")
    wind_speed: float = Field(..., ge=0, le=60, description="Hub-height wind speed, m/s")
    wind_direction: float = Field(..., ge=0, le=360, description="Degrees")


class PredictRequest(BaseModel):
    history: list[Reading] = Field(..., description=f"Consecutive 10-minute readings, oldest first, "
                                                    f"at least {HISTORY_STEPS} (6 hours).")

    @field_validator("history")
    @classmethod
    def _enough(cls, v):
        if len(v) < HISTORY_STEPS:
            raise ValueError(f"need at least {HISTORY_STEPS} readings (6 h of 10-minute data), got {len(v)}")
        return v


class Forecast(BaseModel):
    steps: int
    minutes: int
    power: float
    interval: dict | None


class PredictResponse(BaseModel):
    origin: datetime
    forecasts: list[Forecast]
    features: dict[str, float]


# --------------------------------------------------------------------------- API
@app.get("/api/health")
def health():
    return {"status": "ok", "version": __version__, "horizons_min": [10 * h for h in HORIZONS],
            "models_loaded": [h for h in HORIZONS if (MODELS / f"rf_h{h}.joblib").exists()]}


@app.get("/api/summary")
def get_summary():
    s = dict(summary())
    s["intervals"] = intervals()
    return s


@app.get("/api/timeseries")
def timeseries(
    start: Annotated[str | None, Query(description="ISO start of target time")] = None,
    end: Annotated[str | None, Query(description="ISO end of target time")] = None,
):
    """10-minute-ahead hold-out forecasts (never seen in training) for a time window."""
    df = test_predictions()
    if start:
        df = df[df["target_time"] >= pd.Timestamp(start)]
    if end:
        df = df[df["target_time"] < pd.Timestamp(end)]
    if len(df) > 20000:  # the whole Oct–Dec hold-out is ~12k rows
        raise HTTPException(400, "window too large")
    return {
        "t": df["target_time"].dt.strftime("%Y-%m-%dT%H:%M").tolist(),
        "actual": df["actual"].tolist(), "rf": df["rf"].tolist(), "persistence": df["persistence"].tolist(),
        "wind_speed": df["wind_speed"].tolist(),
    }


@app.get("/api/timeseries/range")
def timeseries_range():
    df = test_predictions()
    return {"start": df["target_time"].min().isoformat(), "end": df["target_time"].max().isoformat(), "n": len(df)}


@app.get("/api/forecast")
def forecast_at(origin: Annotated[str, Query(description="Forecast origin, ISO timestamp on the 10-min grid")]):
    """Multi-horizon forecast issued at a historical moment, with what actually happened."""
    t = pd.Timestamp(origin).floor("10min")
    feats = grid_features()
    if t not in feats.index:
        raise HTTPException(404, "origin outside the data range")
    x = feats.loc[t]
    if x.isna().any():
        raise HTTPException(422, "not enough clean history before this origin (data gap)")
    g = grid()
    hist = g.loc[t - pd.Timedelta(hours=6): t]
    fut = g.loc[t: t + pd.Timedelta(minutes=10 * max(HORIZONS))]
    in_test = t >= pd.Timestamp(CFG["split"]["test_start"])
    fc = _forecast_row(x.values.astype(float))
    for f in fc:
        tt = t + pd.Timedelta(minutes=f["minutes"])
        a = g["power"].get(tt, np.nan)
        f["target_time"] = tt.strftime("%Y-%m-%dT%H:%M")
        f["actual"] = None if pd.isna(a) else round(float(a), 1)
        f["persistence"] = round(float(x["power"]), 1)
    ser = lambda d: [None if pd.isna(v) else round(float(v), 1) for v in d]
    return {
        "origin": t.strftime("%Y-%m-%dT%H:%M"), "out_of_sample": bool(in_test),
        "history": {"t": hist.index.strftime("%Y-%m-%dT%H:%M").tolist(), "power": ser(hist["power"]),
                    "wind_speed": ser(hist["wind_speed"])},
        "future": {"t": fut.index.strftime("%Y-%m-%dT%H:%M").tolist(), "power": ser(fut["power"])},
        "forecasts": fc,
        "now": {"power": round(float(x["power"]), 1), "wind_speed": round(float(x["wind_speed"]), 2)},
    }


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Forecast from raw SCADA history — the production interface."""
    df = pd.DataFrame([r.model_dump() for r in req.history])
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None).dt.floor("10min")
    df["theoretical_power"] = theoretical_power(df["wind_speed"], curve_table())
    g = clean(df, CFG["data"]["freq"], RATED)
    x = build_features(g).iloc[-1]
    if x.isna().any():
        missing = x[x.isna()].index.tolist()
        raise HTTPException(422, f"history has gaps; cannot compute {missing}")
    return {"origin": g.index[-1].to_pydatetime(), "forecasts": _forecast_row(x.values.astype(float)),
            "features": {k: round(float(v), 4) for k, v in x.items()}}


@app.get("/api/power-curve")
def power_curve(n: int = 3500):
    g = grid()
    obs = g[g["power"].notna()]
    s = obs.sample(min(n, len(obs)), random_state=7)
    ct = curve_table()
    bins = np.arange(0, 26, 0.5)
    emp = obs.groupby(pd.cut(obs["wind_speed"], bins), observed=True)["power"].median()
    return {
        "points": {"wind_speed": s["wind_speed"].round(2).tolist(), "power": s["power"].round(1).tolist(),
                   "downtime": s["downtime"].astype(bool).tolist()},
        "theoretical": {"wind_speed": ct["wind_speed"].round(3).tolist(),
                        "power": ct["theoretical_power"].round(1).tolist()},
        "empirical": {"wind_speed": [iv.mid for iv in emp.index], "power": emp.round(1).tolist()},
    }


@app.get("/api/feature-names")
def feature_names():
    return {"features": FEATURES, "history_steps": HISTORY_STEPS}


# --------------------------------------------------------------------------- website
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
