# Wind Turbine Power Forecasting

How far ahead can operating data predict the output of a 3.6 MW turbine? Using 50,530 SCADA records from Turkey, this project benchmarks forecasts from 10 minutes to six hours ahead and serves calibrated prediction intervals through a web app and API.

[Quick start](#quick-start) · [Results](#results) · [The website](#the-website)

*Machine Learning project · Gaurav Waghmare (IIT Delhi) · guided by Prof. Arpit Agrawal · April 2026*

## Results

**Headline (10-minute horizon):** the tuned Random Forest scores **R² = 0.962 in 5-fold TimeSeriesSplit CV** and **R² = 0.969 on a 3-month hold-out** (Oct–Dec 2018). No part of the hold-out was used for training, tuning or model selection.

| Hold-out, 10 min ahead | R² | RMSE (kW) | MAE (kW) | nRMSE | RMSE vs persistence |
|---|---|---|---|---|---|
| Persistence (“next = now”) | 0.9677 | 235.9 | 135.4 | 6.55% | — |
| Theoretical power curve | 0.8604 | 490.4 | 264.0 | 13.62% | −107.8% |
| Ridge Regression | 0.9681 | 234.2 | 141.6 | 6.51% | +0.7% |
| K-Nearest Neighbours | 0.9680 | 234.7 | 140.3 | 6.52% | +0.5% |
| MLP Neural Network | 0.9687 | 232.2 | 140.1 | 6.45% | +1.6% |
| Gradient Boosting | 0.9685 | 232.9 | 139.4 | 6.47% | +1.3% |
| **Random Forest (tuned)** | **0.9688** | **231.6** | 138.7 | **6.43%** | **+1.8%** |

**By horizon (hold-out), with 90% interval coverage:**

| Horizon | Random Forest R² | Persistence R² | RMSE reduction | With perfect wind forecast (upper bound) | 90% interval coverage |
|---|---|---|---|---|---|
| 10 min | 0.969 | 0.968 | +1.8% | 0.996 | 90.5% |
| 30 min | 0.919 | 0.914 | +2.7% | 0.990 | 90.5% |
| 1 h | 0.863 | 0.855 | +2.8% | 0.984 | 90.4% |
| 2 h | 0.770 | 0.752 | +3.7% | 0.975 | 90.2% |
| 6 h | 0.464 | 0.369 | +7.8% | 0.947 | 89.5% |

Full CV tables (mean ± sd per model) are in [reports/RESULTS.md](reports/RESULTS.md).

![Forecast vs actual](reports/figures/forecast_vs_actual.png)

| | |
|---|---|
| ![CV benchmark](reports/figures/cv_benchmark.png) | ![Horizon](reports/figures/horizon_r2.png) |
| ![Power curve](reports/figures/power_curve.png) | ![Importance](reports/figures/feature_importance.png) |

### What the numbers mean

- **Persistence is the real bar, not R².** Wind power is strongly autocorrelated, so simply repeating the current value already gives R² = 0.968 ten minutes ahead. Every model is reported as skill relative to persistence. The tuned forest beats it at every horizon, and its lead grows with distance: 1.8% lower RMSE at 10 minutes, 7.8% at 6 hours.
- **RMSE improves but MAE does not.** At 10 minutes, persistence has a slightly lower MAE (135 kW vs 139 kW). The models trade many tiny errors for fewer large misses on ramps, which is what RMSE rewards and what grid operators care about most.
- **Errors live on the steep part of the power curve.** RMSE peaks at 9–11 m/s (about 330 kW), where a small wind change moves output a lot. Above rated speed, output is flat and easy to predict except for sudden shutdowns.
- **The upper bound shows where accuracy would come from next.** Given the wind speed at the target time (as a numerical weather forecast would provide), 6-hour R² jumps from 0.46 to 0.95. SCADA history alone cannot see weather changes coming. The natural next step is to add NWP forecasts.
- **The manufacturer curve is a poor forecaster** (R² 0.86). About 2.9% of readings are downtime or curtailment: zero output despite good wind.

## Method

**Data.** The [Wind Turbine SCADA dataset](https://www.kaggle.com/datasets/berkerisen/wind-turbine-scada-dataset) has 10-minute readings of active power, wind speed, wind direction and the theoretical power curve, from 1 Jan to 31 Dec 2018. Of the 52,560 expected slots, 2,030 are missing.

**Cleaning.** Data is reindexed onto a complete 10-minute grid so a gap stays a gap: a lag of one step always means exactly 10 minutes earlier, and rows whose features would bridge a gap are dropped. Small negative power readings (auxiliary consumption) are clipped to 0. Downtime is flagged where output is below 1% of rated power while the curve says above 10%.

**15 features**, all known at the forecast origin *t* ([wind_forecast/features.py](wind_forecast/features.py)):

| Group | Features |
|---|---|
| Power history | `power` (now), `power_lag_1`, `power_lag_2`, `power_lag_5` |
| Rolling window | `power_roll_mean_6` (1 h), `power_roll_std_6` (1 h volatility), `power_roll_mean_36` (6 h) |
| Wind | `wind_speed`, `wind_speed_diff_1` (ramp), `wind_speed_roll_mean_6`, `wind_dir_sin`, `wind_dir_cos`, `theoretical_power` |
| Calendar | `hour_sin`, `hour_cos` |

**Target.** Power at *t + h*. Every model learns the change in power over the horizon, `P(t+h) − P(t)`, and adds it back to the current output. This lets the trees focus on ramps instead of re-learning the level. Predictions are clipped to the physical range.

**Validation.**
- **Split:** chronological. Jan–Sep is for training and CV; Oct–Dec is held out and evaluated once.
- **CV:** `TimeSeriesSplit(n_splits=5, gap=6)`, an expanding window that always trains on the past. A 1-hour gap between train and validation stops rolling features from leaking across the boundary.
- **Leakage test:** a unit test changes every value after *t* and asserts that the features at *t* stay identical.

**Models.** Ridge, k-NN, MLP, HistGradientBoosting and Random Forest are compared against two naive baselines: persistence and the theoretical curve. The Random Forest is tuned with `RandomizedSearchCV` (14 configurations × 5 folds, RMSE). Best settings: 250 trees, `max_depth=24`, `min_samples_leaf=16`, `max_features=0.7`, `max_samples=0.7`. One model is trained per horizon (10, 30, 60, 120 and 360 min).

**Prediction intervals** ([scripts/calibrate.py](scripts/calibrate.py)) use locally-adaptive split-conformal calibration:
- **Calibration data:** out-of-fold residuals from all CV validation blocks.
- **Scaling:** each residual is divided by recent volatility (`40 kW + power_roll_std_6`) and binned by output level.
- **Interval:** the conformal 90% quantile times the current volatility gives the half-width, so bands widen when output is erratic.
- **Result:** hold-out coverage is 89.5–90.5% at every horizon.

**Explainability.** Permutation importance is computed on the hold-out set against the ΔP target. Permuting the full model instead would also scramble the persistence base it adds back, which makes "power now" look like the only feature that matters. The top drivers are power 10 minutes ago, the 6-hour mean, current power, then wind and the theoretical curve.

## The website

`make serve` → **http://localhost:8030**. It is a single Apple-style page built with plain HTML/CSS/JS and hand-made SVG charts:

- **Hold-out replay:** 1-day, 3-day or 1-week windows of forecast vs actual across Oct–Dec, with play/scrub and live window RMSE and R².
- **Forecast from any moment:** pick any hold-out timestamp to see the 10 min to 6 h forecasts with 90% bands, overlaid on what actually happened.
- **Benchmark:** CV results by RMSE, R² or skill (hover a bar for each fold), a TimeSeriesSplit diagram, the tuned parameters and the hold-out table.
- **Insights:** permutation importance, error by wind-speed band, and the 15 features grouped.
- **Horizon analysis:** R² vs horizon for persistence, the model and the wind-forecast upper bound.
- **Power curve:** a SCADA scatter with downtime flagged, the manufacturer vs observed median curve, and monthly capacity factor.
- **Simulator:** set wind speed, ramp, direction, hour and turbine availability. It builds a 37-reading SCADA history and calls the live `/api/predict`.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/predict` | Forecast all horizons from raw history (≥ 37 consecutive 10-min readings: `timestamp`, `power`, `wind_speed`, `wind_direction`). Returns point forecasts, 90% intervals and the computed features. |
| `GET /api/forecast?origin=2018-11-15T12:00` | Multi-horizon forecast issued at a historical moment, with actuals |
| `GET /api/timeseries?start=&end=` | Hold-out 10-minute-ahead predictions |
| `GET /api/summary` | All metrics (CV, hold-out, horizons, importance, intervals) |
| `GET /api/power-curve` | Scatter sample and curves |
| `GET /api/health` | Status and loaded models |
| `GET /docs` | Interactive OpenAPI docs |

## Quick start

```bash
make setup       # Python 3.11 venv + dependencies
make data        # download T1.csv (4 MB, sha256-verified)
make train       # benchmark, tuning, 5 horizon models (~7 min on an M2)
make calibrate   # conformal intervals (~1 min)
make figures     # README figures + reports/RESULTS.md
make serve       # http://localhost:8030
make test        # 16 tests: leakage, gaps, alignment, CV, API
```

Or with Docker (`make docker-build && make docker-run`); the image trains on build if no models are present.

## Project layout

```
wind_forecast/     data.py (download, clean, 10-min grid) · features.py (15 features) · models.py (zoo + ΔP wrapper)
                   evaluation.py (metrics, TimeSeriesSplit CV) · intervals.py (conformal bands)
scripts/           download_data.py · train.py · calibrate.py · make_figures.py
app/               main.py (FastAPI) · static/ (index.html, css, js/charts.js, js/app.js)
configs/           config.yaml (split date, CV, horizons, search space)
artifacts/         summary.json · test_predictions.csv · intervals.json · power_curve_table.csv
models/            rf_h{1,3,6,12,36}.joblib (gitignored, ~55 MB)
reports/           RESULTS.md · figures/ · train/calibration logs
tests/             pytest suite (synthetic fixtures + API tests)
```

## Limitations and next steps

- One turbine, one year: the seasonal hold-out (Oct–Dec) is a single test of generalisation.
- SCADA-only inputs cannot anticipate weather changes. Adding NWP wind forecasts is the largest available gain (see the upper bound).
- Unplanned stops are unpredictable from these signals. A separate downtime classifier, or maintenance logs, would help.
- The ten-minute horizon is persistence-dominated. For operational value, the 1–6 h models matter most.
