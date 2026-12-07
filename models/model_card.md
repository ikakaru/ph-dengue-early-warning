# Model card — Philippine dengue early warning (1-week-ahead)

## Task and data

Predict weekly dengue cases one week after a forecast origin for the 17
Philippine administrative regions. Input: `data/processed/features.csv`
(6,664 rows, 2016-03-21 → 2025-12-15, 60 features: case lags/rolling stats,
lagged rainfall, temperature and humidity, ISO-week harmonics, region one-hot).
Target: `target_cases_next_week` (cases at origin + 1 week). The 2020–2021
surveillance hiatus is excluded by the publisher; lags are segment-aware.

## Split and selection protocol

| | Window | Rows |
|---|---|---|
| Validation (selection) | 2023-01-02 → 2023-12-25, fit before 2023-01-01 | 884 |
| Test (reported once) | 2024-01-01 → 2025-12-15, fit before 2024-01-01 | 1,751 |

Per algorithm, the candidate with the lowest 2023 validation RMSE was kept;
`best_model` is the algorithm with the lowest 2023 validation RMSE. Robustness
was checked by refitting each selected configuration on data before 2019 and
2022 and scoring those years (mean fold RMSE: linear 75.95, RF 180.06, GB
174.88). The test set was not used for any choice.

## Algorithms and target transform

* **Linear Regression** — `StandardScaler` + OLS, raw counts.
* **Random Forest** — 400 trees, `min_samples_leaf=4`, `max_features=0.4`.
* **Gradient Boosting** — 400 trees, `learning_rate=0.03`, `max_depth=4`,
  `subsample=0.9`.
* **Naive (last observed week)** — persistence reference (cases at origin
  `t`), not a candidate for best model.

All three learners keep raw case counts as the target. Alternatives tried on
the validation window: `log1p` (LR 109.6, RF 53.1, GB 56.4 RMSE) and
region-relative scaling by each region's mean training count (LR 108.2,
RF 138.4, GB 88.7). Both degraded every algorithm relative to raw counts
(LR 44.3, RF 51.9, GB 55.7), so raw counts were selected. Predictions are
clipped at zero before scoring; all artifacts predict in original case units.

## Results

Validation (2023, 884 rows):

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 32.05 | **44.26** | 0.9365 |
| Random Forest | 35.27 | 51.89 | 0.9127 |
| Gradient Boosting | 37.39 | 55.74 | 0.8993 |

Test (2024–2025, 1,751 rows):

| Model | MAE | RMSE | R² | MAPE | sMAPE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 48.59 | **89.78** | 0.9607 | 24.78 | 19.15 |
| Random Forest | 62.57 | 124.10 | 0.9249 | 45.55 | 19.02 |
| Gradient Boosting | 66.47 | 135.04 | 0.9111 | 47.56 | 20.41 |
| Naive (last observed week) | 53.75 | 98.52 | 0.9527 | 19.35 | 16.56 |

Linear Regression wins on absolute error: **8.87%** lower test RMSE than
persistence (89.78 vs 98.52) and 9.6% lower MAE, winning 13 of 17 regions.
It does **not** win on relative error — persistence has the better sMAPE
(16.56 vs 19.15) and MAPE (19.35 vs 24.78). The 2024–25 period contains case
levels well above the validation year, and squared-error trees cannot
extrapolate beyond their training range; their validation gains did not
transfer to test. This is reported, not hidden.

## Top 10 features (permutation importance, validation window)

Linear Regression: `humidity_roll4` 0.277, `temperature_roll4` 0.147,
`humidity_lag2` 0.074, `humidity_lag3` 0.074, `humidity_lag1` 0.073,
`humidity_lag0` 0.072, `temperature_lag2` 0.039, `temperature_lag3` 0.039,
`temperature_lag0` 0.038, `temperature_lag1` 0.037.

Both tree models rank `cases_max4` (0.40 RF / 0.51 GB), `cases_lag1`
(0.33 / 0.31) and `cases_roll4` (0.24 / 0.13) first. Importance is the
validation RMSE increase when a column is shuffled (5 repeats), clipped at
zero and normalized to sum to 1 per model.

## Limitations

* **Collinearity.** `cases_roll4` is the exact mean of `cases_lag1..4`, so the
  linear design matrix is rank-deficient and OLS coefficients are numerically
  unstable (they cancel). Predictions were checked against a manual matrix
  product and on the last origin of every region; they are sane. Importance
  therefore uses permutation, which splits credit across correlated features.
* **Single validation year.** 2023 is comparatively quiet. The 2019 and 2022
  folds expose weak regime-shift performance (RMSE 120 for LR, 371–391 for
  trees on 2019), so aggregate metrics should not be read as guaranteed
  accuracy during an outbreak of a new magnitude.
* **No future weather.** `src/forecast.py` holds meteorology at its last
  observed value for all horizons; multi-week uncertainty is larger than the
  one-week metrics suggest.
* **Global residual bands.** Forecast intervals use empirical residual
  quantiles pooled across regions and estimated per horizon from a
  rolling-origin backtest (fallback: week-1 quantiles scaled by `sqrt(h)`).
  Small regions have much larger relative errors (per-region MAPE in
  `metrics.json`), and low forecasts clamp the lower bound at zero.
* **Clipping.** Negative predictions are clipped to 0, which slightly favours
  models that overshoot low-count regions.

Artifacts: `models/{linear_regression,random_forest,gradient_boosting}.joblib`,
`best_model.joblib` (= Linear Regression), `metrics.json`,
`test_predictions.csv`, `feature_importance.csv`.
