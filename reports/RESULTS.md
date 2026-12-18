# Results

Generated 2026-11-21 18:32 by `scripts/train.py` + `scripts/calibrate.py`.

Data: 50,530 SCADA records, 2018-01-01 → 2018-12-31; train 37,931 rows (Jan–Sep), hold-out 12,229 rows (Oct–Dec).

## TimeSeriesSplit CV (5 folds, 1-hour gap, 10-minute horizon)

| Model | R² (mean ± sd) | RMSE kW | MAE kW | Skill vs persistence |
|---|---|---|---|---|
| Random Forest (tuned) | 0.9619 ± 0.0088 | 234.4 | 127.9 | +1.92% |
| Random Forest | 0.9616 ± 0.0089 | 235.2 | 128.9 | +1.57% |
| MLP Neural Network | 0.9617 ± 0.0084 | 235.3 | 128.0 | +1.59% |
| Ridge Regression | 0.9614 ± 0.0084 | 236.0 | 129.2 | +1.17% |
| Gradient Boosting | 0.9611 ± 0.0093 | 237.3 | 131.4 | +0.98% |
| K-Nearest Neighbours | 0.9609 ± 0.0087 | 237.6 | 128.7 | +0.54% |
| Persistence | 0.9604 ± 0.0088 | 239.0 | 124.4 | +0.00% |
| Theoretical power curve | 0.8940 ± 0.0428 | 393.6 | 216.1 | -61.70% |

## Hold-out test (Oct 1 – Dec 31 2018)

| Model | R² | RMSE kW | MAE kW | nRMSE | Skill |
|---|---|---|---|---|---|
| Persistence | 0.9677 | 235.9 | 135.4 | 6.55% | +0.00% |
| Theoretical power curve | 0.8604 | 490.4 | 264.0 | 13.62% | -107.83% |
| Ridge Regression | 0.9681 | 234.2 | 141.6 | 6.51% | +0.73% |
| K-Nearest Neighbours | 0.9680 | 234.7 | 140.3 | 6.52% | +0.54% |
| MLP Neural Network | 0.9687 | 232.2 | 140.1 | 6.45% | +1.59% |
| Gradient Boosting | 0.9685 | 232.9 | 139.4 | 6.47% | +1.30% |
| Random Forest | 0.9688 | 231.8 | 139.7 | 6.44% | +1.76% |
| Random Forest (tuned) | 0.9688 | 231.6 | 138.7 | 6.43% | +1.82% |

## By horizon (hold-out)

| Horizon | RF R² | Persistence R² | RF skill | +wind forecast R² (upper bound) | 90% interval coverage |
|---|---|---|---|---|---|
| 10 min | 0.9688 | 0.9677 | +1.8% | 0.9955 | 90.5% |
| 30 min | 0.9187 | 0.9140 | +2.7% | 0.9901 | 90.5% |
| 60 min | 0.8630 | 0.8550 | +2.8% | 0.9841 | 90.4% |
| 120 min | 0.7702 | 0.7519 | +3.7% | 0.9752 | 90.2% |
| 360 min | 0.4642 | 0.3694 | +7.8% | 0.9465 | 89.5% |

## Tuned Random Forest

```
{
  "n_estimators": 250,
  "min_samples_leaf": 16,
  "max_samples": 0.7,
  "max_features": 0.7,
  "max_depth": 24
}
```
