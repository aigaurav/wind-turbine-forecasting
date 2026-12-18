import numpy as np
from sklearn.linear_model import LinearRegression

from wind_forecast.data import clean
from wind_forecast.evaluation import metrics, time_series_cv
from wind_forecast.features import FEATURES, make_supervised
from wind_forecast.models import Persistence, PersistenceResidual, candidate_models


def test_five_candidate_models():
    assert len(candidate_models()) == 5


def test_persistence_residual_adds_back_base(raw_scada):
    X, y = make_supervised(clean(raw_scada), 1)
    m = PersistenceResidual(LinearRegression()).fit(X.values, y.values)
    p = m.predict(X.values)
    assert p.min() >= 0 and p.max() <= 3600 * 1.01
    # a residual model can only improve on (or match) persistence in-sample
    assert metrics(y, p)["rmse"] <= metrics(y, Persistence().predict(X.values))["rmse"] + 1e-6


def test_time_series_cv_is_leakage_free():
    cv = time_series_cv(5, gap=6)
    for tr, va in cv.split(np.zeros((1000, len(FEATURES)))):
        assert tr.max() + 6 < va.min()  # validation strictly after training, with a gap


def test_metrics_skill():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    m = metrics(y, y, y_persist=y + 1)
    assert m["r2"] == 1.0 and m["rmse"] == 0.0 and m["skill_vs_persistence_pct"] == 100.0
