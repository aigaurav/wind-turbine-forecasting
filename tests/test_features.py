import numpy as np
import pandas as pd

from wind_forecast.data import clean
from wind_forecast.features import FEATURES, HISTORY_STEPS, build_features, make_supervised


def test_fifteen_features():
    assert len(FEATURES) == 15 and len(set(FEATURES)) == 15


def test_clean_regular_grid_and_clip(raw_scada):
    g = clean(raw_scada)
    assert len(g) == 432  # gap re-inserted as NaN rows
    assert g["power"].isna().sum() == 5
    assert (g["power"].dropna() >= 0).all()
    assert set(np.diff(g.index.values)) == {np.timedelta64(10, "m")}


def test_features_use_only_the_past(raw_scada):
    """Changing anything after t must not change the features at t (no look-ahead leakage)."""
    g = clean(raw_scada)
    t = g.index[300]
    f1 = build_features(g).loc[t]
    g2 = g.copy()
    g2.loc[g2.index > t, ["power", "wind_speed", "wind_direction", "theoretical_power"]] = 0.0
    f2 = build_features(g2).loc[t]
    pd.testing.assert_series_equal(f1, f2)


def test_lags_never_bridge_gaps(raw_scada):
    g = clean(raw_scada)
    X, y = make_supervised(g, horizon=1)
    gap = g.index[(g.index >= "2018-03-02 09:20") & (g.index <= "2018-03-02 10:00")]
    # target rows inside / right after the gap must be gone
    assert not X.index.isin(gap).any()
    assert not X.isna().any().any() and not y.isna().any()


def test_target_alignment(raw_scada):
    g = clean(raw_scada)
    X, y = make_supervised(g, horizon=6)
    t = X.index[50]
    assert np.isclose(y.loc[t], g["power"].loc[t + pd.Timedelta(minutes=60)])
    assert np.isclose(X.loc[t, "power_lag_1"], g["power"].loc[t - pd.Timedelta(minutes=10)])


def test_history_steps_is_enough(raw_scada):
    g = clean(raw_scada).iloc[: HISTORY_STEPS + 1]
    assert build_features(g).iloc[-1].notna().all()
