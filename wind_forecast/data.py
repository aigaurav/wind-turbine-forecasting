"""Download, load and clean the SCADA data onto a regular 10-minute grid."""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config, path

RAW_COLUMNS = {
    "Date/Time": "timestamp",
    "LV ActivePower (kW)": "power",
    "Wind Speed (m/s)": "wind_speed",
    "Theoretical_Power_Curve (KWh)": "theoretical_power",
    "Wind Direction (°)": "wind_direction",
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force: bool = False) -> Path:
    cfg = load_config()["data"]
    dest = path(cfg["raw_path"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"[data] {dest} already present")
    else:
        print(f"[data] downloading {cfg['url']}")
        urllib.request.urlretrieve(cfg["url"], dest)
    digest = _sha256(dest)
    if cfg.get("sha256") and digest != cfg["sha256"]:
        raise ValueError(f"checksum mismatch for {dest}: {digest}")
    print(f"[data] ok ({dest.stat().st_size / 1e6:.1f} MB, sha256 verified)")
    return dest


def load_raw(p: str | Path | None = None) -> pd.DataFrame:
    p = Path(p) if p else path(load_config()["data"]["raw_path"])
    df = pd.read_csv(p, encoding="utf-8-sig")
    df = df.rename(columns=RAW_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%d %m %Y %H:%M")
    return df


def clean(df: pd.DataFrame, freq: str = "10min", rated_kw: float = 3600.0) -> pd.DataFrame:
    """Sort, de-duplicate, clip sensor noise and reindex onto a complete time grid.

    Missing intervals stay as NaN rows so that lag/rolling features never silently
    bridge a gap (a shift of 1 always means exactly 10 minutes earlier).
    Adds ``is_observed`` and ``downtime`` flags.
    """
    df = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    df["power"] = df["power"].clip(lower=0.0)  # small negative readings = auxiliary consumption
    grid = pd.date_range(df.index.min(), df.index.max(), freq=freq, name="timestamp")
    df = df.reindex(grid)
    df["is_observed"] = df["power"].notna()
    # Turbine producing (almost) nothing while the curve says it should be: stop, curtailment or fault.
    df["downtime"] = (df["power"] < 0.01 * rated_kw) & (df["theoretical_power"] > 0.1 * rated_kw)
    return df


def load_clean() -> pd.DataFrame:
    cfg = load_config()["data"]
    return clean(load_raw(), cfg["freq"], cfg["rated_power_kw"])


def power_curve_table(df: pd.DataFrame, step: float = 0.25) -> pd.DataFrame:
    """Manufacturer curve as a lookup table (wind speed -> theoretical kW), from the dataset itself."""
    d = df.dropna(subset=["wind_speed", "theoretical_power"])
    bins = np.arange(0, d["wind_speed"].max() + step, step)
    g = d.groupby(pd.cut(d["wind_speed"], bins), observed=True)["theoretical_power"].median()
    table = pd.DataFrame({"wind_speed": [iv.mid for iv in g.index], "theoretical_power": g.values})
    return table.dropna().reset_index(drop=True)


def theoretical_power(wind_speed, table: pd.DataFrame) -> np.ndarray:
    ws = np.asarray(wind_speed, dtype=float)
    out = np.interp(ws, table["wind_speed"], table["theoretical_power"], left=0.0)
    cut_out = 25.0
    return np.where(ws >= cut_out, 0.0, out)
