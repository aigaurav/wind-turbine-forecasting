"""API tests against the trained artifacts (skipped if `make train` has not been run)."""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "rf_h1.joblib").exists(), reason="models not trained")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from app.main import app
    return TestClient(app)


def _history(n=37, ws=9.0):
    ts = pd.date_range("2018-12-01 08:00", periods=n, freq="10min")
    return [{"timestamp": t.isoformat(), "power": 1500.0, "wind_speed": ws, "wind_direction": 200} for t in ts]


def test_health(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and r["models_loaded"]


def test_predict(client):
    r = client.post("/api/predict", json={"history": _history()})
    assert r.status_code == 200
    body = r.json()
    assert [f["minutes"] for f in body["forecasts"]] == [10, 30, 60, 120, 360]
    assert all(0 <= f["power"] <= 3700 for f in body["forecasts"])


def test_predict_rejects_short_history(client):
    assert client.post("/api/predict", json={"history": _history(10)}).status_code == 422


def test_predict_rejects_gappy_history(client):
    h = _history(45)
    del h[-3:-1]  # the two readings right before the origin are missing -> lags undefined
    assert client.post("/api/predict", json={"history": h}).status_code == 422


def test_forecast_at_origin(client):
    r = client.get("/api/forecast", params={"origin": "2018-11-15T12:00"}).json()
    assert r["out_of_sample"] is True and len(r["forecasts"]) == 5


def test_timeseries_and_site(client):
    ts = client.get("/api/timeseries", params={"start": "2018-11-01", "end": "2018-11-02"}).json()
    assert len(ts["t"]) == len(ts["actual"]) > 100
    assert "Windcast" in client.get("/").text
