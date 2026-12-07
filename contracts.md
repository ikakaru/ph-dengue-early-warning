# Build contract — Dengue EWS (Philippines)

Single source of truth for module boundaries and artifact schemas. **Do not
change a schema without updating this file and every consumer.**

## Product

Machine-learning early-warning system for weekly dengue cases across the 17
Philippine administrative regions. Data: DOH surveillance (`DC_DOH`) joined to
rainfall (`RF_HDX`), ERA5-Land temperature and specific humidity.

- Source: Zenodo `10.5281/zenodo.21978184`, sheet **Regional Data**
- 7,072 rows = 17 regions x 416 ISO weeks
- Years 2016–2019 and 2022–2025 (2020–2021 excluded by the data publisher)
- Last observation: **2025-W52** (2025-12-22)

## Pipeline

```
data/raw/*.xlsx
  └─ src/prepare.py  -> data/processed/regional_weekly.csv
                       data/processed/features.csv
                       models/feature_columns.json
  └─ src/train.py    -> models/{model}.joblib, best_model.joblib,
                       metrics.json, test_predictions.csv, feature_importance.csv
  └─ src/forecast.py -> models/forecasts.csv, models/interval_quantiles.json
  └─ src/evaluate.py -> reports/*
  └─ app.py          -> Streamlit dashboard (reads the artifacts above)
```

## File ownership (parallel build)

| Owner | Files |
|---|---|
| Modeling agent | `src/train.py`, `models/*.joblib`, `models/metrics.json`, `models/test_predictions.csv`, `models/feature_importance.csv` |
| Forecast agent | `src/forecast.py`, `models/forecasts.csv` |
| App agent | `app.py`, `.streamlit/config.toml` |
| Evaluation agent | `src/evaluate.py`, `reports/**` |
| QA agent | `README.md`, `tests/**`, `Makefile`, `scripts/**` |

`src/config.py`, `src/data.py`, `src/features.py`, `src/prepare.py`,
`contracts.md` are shared foundations: read them, do not rewrite them. If a
change is genuinely required, report it instead of editing.

## Schemas

### `data/processed/regional_weekly.csv`
`region,year,week,date,cases,rainfall,temperature,humidity,flag_dekadal_approx,flag_plausibility`
— 7,072 rows, no nulls, `date` = ISO week Monday.

### `data/processed/features.csv`
Keys `region,year,week,date,segment`, engineered features, target
`target_cases_next_week` (cases at origin + 1 week). 6,664 rows, no NaN.

### `models/metrics.json` (required keys)
```json
{
  "generated_at": "ISO-8601",
  "target": "string",
  "dataset": {"rows": int, "regions": int, "start": "YYYY-MM-DD", "end": "YYYY-MM-DD"},
  "split": {"train_end": "...", "test_start": "...", "test_end": "...",
            "train_rows": int, "test_rows": int},
  "feature_count": int,
  "best_model": "linear_regression | random_forest | gradient_boosting",
  "models": {
    "<name>": {"mae": float, "rmse": float, "r2": float, "mape": float,
                "smape": float, "n_test": int, "train_seconds": float}
  },
  "per_region": {"<model>": {"<REGION>": {"mae": float, "rmse": float, "r2": float, ...}}},
  "residual_quantiles": {"q10": float, "q90": float, "model": "<name>"},
  "naive_rmse_reduction_pct": float
}
```
`models` must always contain `linear_regression`, `random_forest`,
`gradient_boosting` and `naive_last_week`.

### `models/test_predictions.csv`
`region,year,week,date,y_true,y_pred_linear_regression,y_pred_random_forest,y_pred_gradient_boosting,y_pred_naive_last_week`
— one row per test observation, 2024-01-01 onward, ~1,751 rows.

### `models/forecasts.csv`
One row per region x horizon (68 rows).
```
region, region_name, horizon, forecast_date, iso_year, iso_week,
forecast_cases, lower, upper, trailing_avg4, pct_change,
level_ratio, risk_score, risk_level
```
Additive diagnostic columns: `seasonal_baseline`, `baseline_years`,
`baseline_method`, `growth_points`, `level_points`, `interval_method`.
- `horizon` in 1..4; `forecast_date` ISO date of the Monday of the target week
- `risk_level` in `Low | Moderate | High | Very High`
- invariants: `lower <= forecast_cases <= upper`, all non-negative, no NaN

### `models/feature_columns.json`
Ordered list of feature names the saved models expect.

### `models/feature_importance.csv`
`model,feature,importance` (importance normalized to sum 1 per model).

## Modelling protocol

- **Strictly temporal split.** Fit before 2024-01-01, test from 2024-01-01.
- Tune/select on a validation window inside training (e.g. 2023); the 2024–2025
  test set is reported once, not used for selection.
- Always report the persistence baseline (`naive_last_week`).
- Same 60-feature matrix for every model (region one-hot included).

## Risk tiers

`risk_score` 0–4, computed for each horizon from that horizon's forecast:

- growth vs trailing 4-week average: `>=50%` +2, `>=20%` +1
- level vs **seasonal baseline** (median cases for the target ISO week across
  prior seasons in that region; falls back to the region's all-history median
  when fewer than 3 prior seasons exist): `>=1.5x` +2, `>=1.0x` +1

| score | tier |
|---|---|
| 0 | Low |
| 1 | Moderate |
| 2–3 | High |
| 4 | Very High |

Thresholds live in `src/config.py` (`GROWTH_*`, `LEVEL_*`, `RISK_TIERS`).
`forecasts.csv` also carries the diagnostic columns `seasonal_baseline`,
`baseline_years`, `baseline_method`, `growth_points`, `level_points`,
`interval_method` (additive; consumers must not depend on their absence).
Per-horizon prediction intervals use empirical residual quantiles from a
rolling-origin backtest, persisted in `models/interval_quantiles.json`.

## Commands

```bash
python3 -m src.prepare
python3 -m src.train
python3 -m src.forecast
python3 -m src.evaluate      # evaluation agent provides
streamlit run app.py
pytest -q                    # QA agent provides
```
