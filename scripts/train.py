"""End-to-end training: benchmark -> tune -> hold-out evaluation -> multi-horizon -> export artifacts.

Run:  python scripts/train.py            (~20 min on an M2)
      python scripts/train.py --fast     (smaller search, for smoke tests)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wind_forecast import __version__
from wind_forecast.config import load_config, path
from wind_forecast.data import load_clean, power_curve_table
from wind_forecast.evaluation import cross_validate, metrics, time_series_cv
from wind_forecast.features import FEATURE_GROUPS, FEATURE_LABELS, FEATURES, make_supervised
from wind_forecast.models import baselines, candidate_models, random_forest

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def split(X, y, test_start):
    tr = X.index < pd.Timestamp(test_start)
    return X[tr], y[tr], X[~tr], y[~tr]


def main(fast: bool = False) -> None:
    cfg = load_config()
    models_dir, art_dir = path(cfg["paths"]["models_dir"]), path(cfg["paths"]["artifacts_dir"])
    models_dir.mkdir(exist_ok=True), art_dir.mkdir(exist_ok=True)
    rs = cfg["tuning"]["random_state"]
    cv = time_series_cv(cfg["cv"]["n_splits"], cfg["cv"]["gap"])
    test_start = cfg["split"]["test_start"]
    h0 = cfg["horizon"]["primary"]

    # ---------------------------------------------------------------- data
    grid = load_clean()
    proc = path(cfg["data"]["processed_path"])
    proc.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(proc, index_label="timestamp")
    curve = power_curve_table(grid)
    curve.to_csv(art_dir / "power_curve_table.csv", index=False)
    X, y = make_supervised(grid, h0)
    Xtr, ytr, Xte, yte = split(X, y, test_start)
    log(f"grid {len(grid):,} slots, {int(grid.is_observed.sum()):,} observed; "
        f"supervised rows {len(X):,} (train {len(Xtr):,} / test {len(Xte):,})")

    # ----------------------------------------------------- 1. benchmark (CV)
    benchmark = {}
    for name, model in {**baselines(), **candidate_models(rs)}.items():
        res = cross_validate(model, Xtr, ytr, cv)
        res["kind"] = "baseline" if name in baselines() else "model"
        benchmark[name] = res
        log(f"CV {name:26s} R2 {res['r2_mean']:.4f} ± {res['r2_std']:.4f}  RMSE {res['rmse_mean']:.1f} kW")

    # ------------------------------------------------ 2. tune random forest
    space = {f"estimator__{k}": v for k, v in cfg["tuning"]["param_distributions"].items()}
    search = RandomizedSearchCV(
        random_forest(rs), space, n_iter=4 if fast else cfg["tuning"]["n_iter"], cv=cv,
        scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"}, refit="rmse",
        random_state=rs, n_jobs=1, verbose=0, return_train_score=False,
    )
    t0 = time.perf_counter()
    search.fit(Xtr.values, ytr.values)
    best = {k.replace("estimator__", ""): v for k, v in search.best_params_.items()}
    log(f"tuned RF in {time.perf_counter() - t0:.0f}s -> {best}")
    cvr = pd.DataFrame(search.cv_results_)
    tuning_trials = [
        {"params": {k.replace("estimator__", ""): v for k, v in p.items()},
         "r2": float(r2), "rmse": float(-rm)}
        for p, r2, rm in zip(cvr["params"], cvr["mean_test_r2"], cvr["mean_test_rmse"])
    ]
    tuned_cv = cross_validate(random_forest(rs, **best), Xtr, ytr, cv)
    tuned_cv["kind"] = "tuned"
    benchmark["Random Forest (tuned)"] = tuned_cv
    log(f"CV Random Forest (tuned)     R2 {tuned_cv['r2_mean']:.4f} ± {tuned_cv['r2_std']:.4f}")

    # ------------------------------------------- 3. hold-out test evaluation
    persist_te = Xte["power"].values
    holdout, test_preds = {}, {}
    for name, model in {**baselines(), **candidate_models(rs), "Random Forest (tuned)": random_forest(rs, **best)}.items():
        m = model.fit(Xtr.values, ytr.values)
        p = m.predict(Xte.values)
        holdout[name] = metrics(yte, p, persist_te)
        test_preds[name] = p
        if name == "Random Forest (tuned)":
            final = m
        log(f"TEST {name:26s} R2 {holdout[name]['r2']:.4f}  RMSE {holdout[name]['rmse']:.1f}  "
            f"skill {holdout[name]['skill_vs_persistence_pct']:+.1f}%")
    joblib.dump(final, models_dir / f"rf_h{h0}.joblib", compress=3)

    # ---------------------------------------------------- 4. explainability
    # Importance is measured on what the forest actually learns: the change in power over the
    # horizon (ΔP). Permuting the final wrapper would also scramble the persistence base it adds
    # back, which makes "power now" look like the only feature that matters.
    imp_impurity = final.feature_importances_
    sub = Xte.sample(min(6000, len(Xte)), random_state=rs)
    delta = yte.loc[sub.index].values - sub["power"].values
    perm = permutation_importance(final.estimator_, sub.values, delta, n_repeats=5,
                                  random_state=rs, scoring="neg_root_mean_squared_error", n_jobs=1)
    importance = sorted([
        {"feature": f, "label": FEATURE_LABELS[f], "group": FEATURE_GROUPS[f],
         "impurity": float(imp_impurity[i]), "permutation_rmse_increase": float(perm.importances_mean[i]),
         "permutation_std": float(perm.importances_std[i])}
        for i, f in enumerate(FEATURES)
    ], key=lambda d: -d["permutation_rmse_increase"])
    log("importance: " + ", ".join(f"{d['feature']}={d['permutation_rmse_increase']:.0f}" for d in importance[:5]))

    # error by wind-speed regime (where on the power curve do we miss?)
    rf_pred = test_preds["Random Forest (tuned)"]
    err = pd.DataFrame({"ws": Xte["wind_speed"].values, "y": yte.values, "rf": rf_pred, "pers": persist_te})
    bins = [0, 3, 5, 7, 9, 11, 13, 15, 30]
    err["bin"] = pd.cut(err["ws"], bins, right=False)
    by_ws = []
    for b, g in err.groupby("bin", observed=True):
        by_ws.append({"bin": f"{int(b.left)}–{int(b.right) if b.right < 30 else '+'}", "n": len(g),
                      "rmse_rf": float(np.sqrt(np.mean((g.y - g.rf) ** 2))),
                      "rmse_persistence": float(np.sqrt(np.mean((g.y - g.pers) ** 2)))})

    # ---------------------------------------------------- 5. multi-horizon
    horizons = []
    for h in cfg["horizon"]["all"]:
        Xh, yh = make_supervised(grid, h)
        a, b, c, d = split(Xh, yh, test_start)
        if h == h0:
            m = final
        else:
            m = random_forest(rs, **best).fit(a.values, b.values)
            joblib.dump(m, models_dir / f"rf_h{h}.joblib", compress=3)
        res = metrics(d, m.predict(c.values), c["power"].values)
        pres = metrics(d, c["power"].values)
        # Upper bound: a perfect weather forecast of wind speed at t+h is available (NWP-assisted).
        fut = grid["wind_speed"].shift(-h).reindex(Xh.index)
        futp = grid["theoretical_power"].shift(-h).reindex(Xh.index)
        Xo = Xh.assign(wind_speed_target=fut, theoretical_power_target=futp).dropna()
        yo = yh.loc[Xo.index]
        ao, bo, co, do = split(Xo, yo, test_start)
        mo = random_forest(rs, **{**best, "n_estimators": 150}).fit(ao.values, bo.values)
        ores = metrics(do, mo.predict(co.values), co["power"].values)
        horizons.append({"steps": h, "minutes": 10 * h, "rf": res, "persistence": pres, "with_wind_forecast": ores})
        log(f"h={h:>2} ({10*h:>3} min) RF R2 {res['r2']:.4f} | persistence {pres['r2']:.4f} | "
            f"+wind forecast {ores['r2']:.4f}")

    # ---------------------------------------------------- 6. export artifacts
    out = pd.DataFrame({
        "timestamp": Xte.index.strftime("%Y-%m-%dT%H:%M"),
        "target_time": (Xte.index + pd.Timedelta(minutes=10 * h0)).strftime("%Y-%m-%dT%H:%M"),
        "actual": yte.values.round(1),
        "rf": rf_pred.round(1),
        "persistence": persist_te.round(1),
        "gradient_boosting": test_preds["Gradient Boosting"].round(1),
        "ridge": test_preds["Ridge Regression"].round(1),
        "wind_speed": Xte["wind_speed"].values.round(2),
    })
    out.to_csv(art_dir / "test_predictions.csv", index=False)

    obs = grid[grid.is_observed]
    monthly = obs.groupby(obs.index.to_period("M")).agg(
        mean_power=("power", "mean"), mean_wind=("wind_speed", "mean"),
        theoretical=("theoretical_power", "mean"), downtime=("downtime", "mean"))
    monthly["capacity_factor"] = monthly["mean_power"] / cfg["data"]["rated_power_kw"]
    monthly["energy_mwh"] = obs.groupby(obs.index.to_period("M"))["power"].sum() / 6 / 1000

    summary = {
        "version": __version__,
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "dataset": {
            "name": "Wind Turbine SCADA dataset (Turkey, 2018)",
            "records": int(grid.is_observed.sum()), "grid_slots": len(grid),
            "missing_slots": int((~grid.is_observed).sum()),
            "start": str(grid.index.min()), "end": str(grid.index.max()),
            "rated_power_kw": cfg["data"]["rated_power_kw"],
            "mean_wind_speed": float(obs["wind_speed"].mean()),
            "capacity_factor": float(obs["power"].mean() / cfg["data"]["rated_power_kw"]),
            "downtime_pct": float(100 * obs["downtime"].mean()),
            "energy_mwh": float(obs["power"].sum() / 6 / 1000),
            "train_rows": len(Xtr), "test_rows": len(Xte), "test_start": test_start,
        },
        "features": [{"name": f, "label": FEATURE_LABELS[f], "group": FEATURE_GROUPS[f]} for f in FEATURES],
        "cv": {"n_splits": cfg["cv"]["n_splits"], "gap": cfg["cv"]["gap"], "horizon_steps": h0,
               "benchmark": benchmark},
        "tuning": {"best_params": best, "n_iter": len(tuning_trials), "trials": tuning_trials},
        "holdout": holdout,
        "importance": importance,
        "error_by_wind_speed": by_ws,
        "horizons": horizons,
        "monthly": [{"month": str(k), **{c: float(v) for c, v in r.items()}} for k, r in monthly.iterrows()],
    }
    (art_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log(f"artifacts written to {art_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)
