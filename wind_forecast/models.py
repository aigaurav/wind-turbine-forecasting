"""Model zoo. Every model learns the *change* in power over the horizon (residual on persistence),
which lets tree ensembles focus on ramps instead of re-learning the current level.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES

POWER_IDX = FEATURES.index("power")
RATED_KW = 3600.0


class PersistenceResidual(BaseEstimator, RegressorMixin):
    """Fit ``estimator`` on y - P(t); predict P(t) + estimator(X), clipped to the physical range."""

    def __init__(self, estimator=None, clip_max: float = RATED_KW * 1.01):
        self.estimator = estimator
        self.clip_max = clip_max

    def _base(self, X):
        X = np.asarray(X, dtype=float)
        return X, X[:, POWER_IDX]

    def fit(self, X, y):
        X, base = self._base(X)
        self.estimator_ = clone(self.estimator).fit(X, np.asarray(y, dtype=float) - base)
        return self

    def predict(self, X):
        X, base = self._base(X)
        return np.clip(base + self.estimator_.predict(X), 0.0, self.clip_max)

    @property
    def feature_importances_(self):
        return getattr(self.estimator_, "feature_importances_", None)


class Persistence(BaseEstimator, RegressorMixin):
    """Naive baseline: the power in h steps equals the power now."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float)[:, POWER_IDX]


class TheoreticalCurve(BaseEstimator, RegressorMixin):
    """Physics baseline: manufacturer power curve at the current wind speed."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float)[:, FEATURES.index("theoretical_power")]


def baselines() -> dict:
    return {"Persistence": Persistence(), "Theoretical power curve": TheoreticalCurve()}


def candidate_models(random_state: int = 42) -> dict:
    """The five benchmarked learners (linear, instance-based, neural, boosting, bagging)."""
    wrap = PersistenceResidual
    return {
        "Ridge Regression": wrap(make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        "K-Nearest Neighbours": wrap(make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=25, weights="distance"))),
        "MLP Neural Network": wrap(make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3,
                         max_iter=200, early_stopping=True, random_state=random_state),
        )),
        "Gradient Boosting": wrap(HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, random_state=random_state)),
        "Random Forest": wrap(RandomForestRegressor(
            n_estimators=200, min_samples_leaf=8, max_features=0.5, n_jobs=-1, random_state=random_state)),
    }


def random_forest(random_state: int = 42, **params) -> PersistenceResidual:
    params = {k: v for k, v in params.items()}
    return PersistenceResidual(RandomForestRegressor(n_jobs=-1, random_state=random_state, **params))
