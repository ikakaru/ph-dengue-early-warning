# Dengue Early-Warning System — Philippines

A reproducible machine-learning pipeline for weekly dengue forecasting across
the 17 Philippine administrative regions. It predicts cases one to four weeks
ahead and turns the near-term forecast into Low / Moderate / High / Very High
risk tiers for planning by LGUs, community health groups, and researchers.

This is a planning and surveillance aid, **not medical advice** and not a
substitute for DOH epidemiology or clinical judgement.

## Submission artifacts

| Artifact | What it contains |
|---|---|
| [`docs/project-proposal.pdf`](docs/project-proposal.pdf) | The original concept proposal (problem, objectives, dataset, ML approach, prototype). Confirm this is the instructor-approved version. |
| [`docs/dataset.md`](docs/dataset.md) | Dataset source, **7,072** original records, target, 60 features and why each family exists, preparation and row accounting, quality flags, licence conflict and ethics, and a copy-paste verification script. |
| [`docs/rubric-checklist.md`](docs/rubric-checklist.md) | Every rubric line mapped to a file and a demo step, plus the five challenge requirements and six final deliverables. Anything not yet done is marked pending. |
| [`docs/ai-tools.md`](docs/ai-tools.md) | Honest disclosure of the AI coding assistant and independent agents, which files they touched, and what the student must be able to explain. |
| [`models/model_card.md`](models/model_card.md) | Model protocol, validation and test results, feature importance, and limitations. |
| [`reports/evaluation.md`](reports/evaluation.md) | Full retrospective evaluation: per-region error, residuals, calibration, alert backtest, weather associations, seasonality and next steps. |
| [`presentation/final-deck.pptx`](presentation/final-deck.pptx) | Final 12-slide deck (PowerPoint). A PDF copy is at [`presentation/final-deck.pdf`](presentation/final-deck.pdf); rendered slide previews are under `presentation/render/`. |

Dashboard captures: [`docs/app-overview.png`](docs/app-overview.png),
[`docs/app-national.png`](docs/app-national.png), and
[`docs/app-run-model.png`](docs/app-run-model.png).

The full presentation folder is [`presentation/`](presentation/): the deck,
a PDF copy, rendered slide previews, the build script, and image assets.

## Why this exists

Dengue is endemic in the Philippines and its incidence is strongly seasonal and
weather-sensitive. Region-level forecasts give local teams lead time to
schedule vector-control activities, prepare clinic and laboratory capacity,
and plan community information campaigns. The system is deliberately simple
and fully rebuildable: every number in this README comes from a checked-in
configuration or a generated artifact, not from a hand-edited table.

## Data

**Source:** [Zenodo record 10.5281/zenodo.21978184](https://doi.org/10.5281/zenodo.21978184),
sheet **Regional Data**, from:

> Matavia, T. O., Pelitro, K. J., Soriano, K., et al. (2026).
> *Weekly Dengue Incidence Linked to Meteorological Variables at City,
> Regional, and Multi-Setting Scales.* Zenodo.
>
> Author order and the full ten-author list are reproduced in
> [`docs/dataset.md`](docs/dataset.md) §1 from the dataset's bundled citation;
> the Zenodo record page is authoritative for the final metadata.

The regional sheet contains **7,072 weekly observations**: 17 administrative
regions x 416 ISO weeks. The publisher covers 2016–2019 and 2022–2025;
**2020–2021 are excluded** because of the COVID-19 surveillance disruption. The
last observation is **2025-W52 (2025-12-22)**.

**Full dataset documentation:** [`docs/dataset.md`](docs/dataset.md) records the
source DOI, authors, target, feature families, preparation steps, row
accounting, quality flags, licence and ethics, and a script that re-checks every
headline count. It is the reference for the instructor; this section is the
short version.

| Column | Meaning |
|---|---|
| `region` | Philippine administrative region code (NCR, CAR, REGION I–XIII, MIMAROPA, BARMM) |
| `year`, `week` | ISO year and ISO week number |
| `date` | Monday starting the ISO week |
| `cases` | Weekly dengue cases reported through DOH surveillance (`DC_DOH`) |
| `rainfall` | Rainfall from CHIRPS/HDX (`RF_HDX`) |
| `temperature` | ERA5-Land temperature |
| `humidity` | ERA5-Land specific humidity |
| `flag_dekadal_approx`, `flag_plausibility` | Publisher quality flags |

**License and attribution.** The Zenodo record declares **CC BY 4.0**, while
the archive's own `LICENSE` file contains the **Project NOAH Open Data License
(ODC-ODbL)**. The two are not identical: ODbL adds a share-alike condition. For
any redistribution, follow the more restrictive bundled licence (attribution to
Project NOAH and its contributors, derivative databases under ODbL) and confirm
with the dataset authors if the discrepancy matters for your use. The
repository's own code does not declare a license yet; add one before
redistributing the code. The 36 MiB raw archive and the extracted workbook are
excluded from version control (`.gitignore`); `scripts/fetch_data.py` rebuilds
them. The small processed CSVs are committed so the instructor can verify counts
without the download, and they remain subject to the data licence above.

## Pipeline

```text
Zenodo 10.5281/zenodo.21978184  (Regional Data sheet)
              |
              |  scripts/fetch_data.py  (idempotent; --force to re-download)
              v
      data/raw/.../Dengue_Environmental Vars_Dataset.xlsx
              |
              |  src/prepare.py  [src/data.py + src/features.py]
              +--> data/processed/regional_weekly.csv   7,072 rows
              +--> data/processed/features.csv          6,664 rows, 60 features
              +--> models/feature_columns.json
              |
              |  src/train.py  (strictly temporal split)
              +--> models/{linear_regression,random_forest,gradient_boosting}.joblib
              +--> models/best_model.joblib
              +--> models/metrics.json
              +--> models/test_predictions.csv
              +--> models/feature_importance.csv
              |
              |  src/forecast.py  (recursive 1-4 week forecast)
              +--> models/forecasts.csv   68 rows = 17 regions x 4 horizons
              |
              +--> src/evaluate.py  -->  reports/   (tables and figures)
              |
              +--> app.py  -->  Streamlit dashboard (batch artifacts)
                             + src/inference.py (live "Run model" tab)
```

`contracts.md` is the single source of truth for module boundaries and artifact
schemas. Change the schema there first, then update every consumer.

## Methodology

### Preparation and segmentation

`src/data.py` renames the publisher columns, maps ISO year/week to the Monday
date, clips negative case counts to zero, sorts by region and date, and
validates duplicates, unknown regions, missing cases, and negative cases.

`src/features.py` splits each region into continuous segments: a gap of more
than **14 days** between consecutive observations starts a new segment. This
keeps every lag and rolling window inside one surveillance period, so no
feature reaches across the 2020–2021 hiatus. Each region has two segments
(2016–2019 and 2022–2025).

### Target and features

The target is **weekly cases one week after the forecast origin**
(`target_cases_next_week`, i.e. `cases[t+1]` in the same region and segment).
The 60-feature matrix is identical for every model:

- Case lags: 1, 2, 3, 4, 5, 6, and 8 weeks.
- Case rolling means over 4, 8, and 12 weeks; 4-week standard deviation and
  4-week maximum.
- Rainfall, temperature, and specific-humidity lags: 0, 1, 2, 3, 4, 6, and
  8 weeks.
- Rainfall, temperature, and humidity rolling means over 4 and 12 weeks.
- Seasonal terms: sine/cosine of the ISO week (first and second harmonics).
- 17 region one-hot indicators, so one pooled model serves all regions.

Rows without a complete 12-week history or a next-week target are dropped,
leaving **6,664 modelling rows**. No feature value in `features.csv` is NaN.

### Temporal split

The split is strictly by date, never random:

| Split | Period | Rows |
|---|---|---:|
| Train | before 2025-01-01 (2016-03-21 to 2024-12-30) | 5,814 |
| Test | 2025-01-06 to 2025-12-15 | 850 |

Selection uses a validation window inside the training period (2023-01-02 to
2023-12-25, 884 rows): per algorithm the lowest-validation-RMSE configuration is
kept, and the algorithm with the lowest validation RMSE becomes `best_model`
(Linear Regression, 78.82). The 2025 test window is reported exactly once
and is not used for fitting or selection. The 2019 and 2022 folds are scored as
a robustness check only.

### Models

| Model | Implementation | Role |
|---|---|---|
| `linear_regression` | StandardScaler + LinearRegression | Interpretable baseline |
| `random_forest` | 400 trees, `min_samples_leaf=4`, `max_features=0.4` | Non-linear ensemble |
| `gradient_boosting` | 400 estimators, learning rate 0.03, depth 4 | Boosted trees |
| `naive_last_week` | `y_hat = cases[t]` | Persistence baseline (last observed week), always reported |

The learned models use `random_state=42`. The naive persistence forecast is a
reference only and is never selected as `best_model`.

### Metrics

Metrics are computed on the 1,751 test observations:

- **MAE** — mean absolute error in cases.
- **RMSE** — root mean squared error; validation RMSE drives model selection,
  test RMSE is reported once.
- **R²** — coefficient of determination against the test-set mean.
- **MAPE** — mean absolute percentage error over weeks with `y_true > 0` only.
- **sMAPE** — symmetric MAPE over all test weeks.

MAPE is unstable for regions with weeks near zero cases; sMAPE is more robust
but is still sensitive to small denominators. Per-region MAE, RMSE, R², MAPE,
and sMAPE for all three learned models are in `models/metrics.json`.

### Forecast and risk tiers

For each region, `src/forecast.py` walks forward four weeks recursively: it
builds the feature matrix from observed history plus earlier predictions,
forecasts the next week, appends that prediction, and repeats. Future weather
is unknown, so rainfall, temperature, and humidity are held at their last
observed values. This is a documented persistence assumption, not a weather
forecast.

Prediction intervals are empirical and horizon-specific. A rolling-origin
backtest over 2022–2023 refits the deployed estimator at origins spaced four
weeks apart, runs the same recursive path, and pools residuals by horizon; the
10th and 90th percentiles of those residuals are added to each point forecast
and clipped at zero. If a horizon has too few backtest residuals, the week-1
quantiles are scaled by `sqrt(horizon)` as a fallback. These are empirical
planning ranges, not calibrated probability intervals. The backtest metadata is
written to `models/interval_quantiles.json`.

The risk score adds two signals:

| Signal | +1 | +2 |
|---|---|---|
| Forecast vs. trailing 4-week average | growth ≥ 20% | growth ≥ 50% |
| Forecast vs. regional baseline | level ≥ 1.0x | level ≥ 1.5x |

The baseline is the region's median for the same ISO week in prior seasons;
when fewer than three seasons exist, the region's overall historical median is
used instead. This seasonal baseline is the documented contract in
`contracts.md`.

| Score | Tier |
|---|---|
| 0 | Low |
| 1 | Moderate |
| 2–3 | High |
| 4 | Very High |

Thresholds live in `src/config.py` (`GROWTH_*`, `LEVEL_*`, `RISK_TIERS`). Risk
tiers are emitted for every horizon in `forecasts.csv`; the **horizon-1** row
is the primary one-week operational alert.

## Results

Snapshot from `models/metrics.json`, generated at
**2026-12-01T13:54:05+00:00**. There are 1,751 test observations for every
model. `models/metrics.json` is authoritative; the table below is a convenience
copy produced when this README was written.

| Model | MAE | RMSE | R² | MAPE (%) | sMAPE (%) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | **41.540** | **75.287** | **0.9689** | 31.73 | 20.65 |
| Random Forest | 54.559 | 115.632 | 0.9267 | 74.51 | 21.74 |
| Gradient Boosting | 60.348 | 127.094 | 0.9114 | 73.55 | 24.52 |
| Persistence (last observed week) | 43.574 | 83.883 | 0.9614 | **22.65** | **17.10** |

The selected model is `linear_regression` (validation 2023 RMSE 78.82). On the
unseen 2025 test window its RMSE is **10.2% lower** than the persistence
baseline (75.29 vs 83.88) and its MAE is 4.7% lower, but persistence has the
better sMAPE and MAPE. The honest reading: the model improves absolute
case-count error while the relative-error advantage is not established. This is
retrospective evidence, not prospective proof — see the limitations in
`reports/evaluation.md`.

## How to run

Requirements: Python 3.10+ (built and tested with Python 3.12) and the packages
in `requirements.txt`.

```bash
# 1. Install dependencies
python3 -m pip install -r requirements.txt
# or: make setup

# 2. Download the dataset (idempotent; use --force to re-download)
#    First run needs network; it is a no-op if data/raw already has the workbook.
python3 scripts/fetch_data.py
# or: make data

# 3. Build datasets and train
python3 -m src.prepare
python3 -m src.train

# 4. Forecast and evaluate
python3 -m src.forecast
python3 -m src.evaluate

# 5. Dashboard
python3 -m streamlit run app.py
# or: make app

# 6. Fast contract tests (no training, under a minute)
pytest -q
# or: make test
```

The full rebuild plus tests is:

```bash
make all   # data -> prepare -> train -> forecast -> evaluate -> test
```

`make` targets are `setup`, `data`, `prepare`, `train`, `forecast`, `evaluate`,
`app`, `test`, and `all`. Data fetching and preparation are idempotent;
training and forecasting overwrite their artifacts. The processed CSVs and
model artifacts are committed, so after dependencies are installed the
prepare/train/forecast/evaluate/test steps run without network; only the first
`make data` (or `scripts/fetch_data.py`) needs the Zenodo download.

## Project structure

```text
.
├── app.py                      # Streamlit dashboard
├── contracts.md                # schemas and module boundaries
├── data/
│   ├── raw/                    # downloaded workbook (gitignored)
│   └── processed/              # regional_weekly.csv, features.csv (committed)
├── docs/
│   ├── dataset.md              # dataset, preparation, licence, verification
│   ├── rubric-checklist.md     # rubric evidence map and pending items
│   ├── ai-tools.md             # AI-use disclosure
│   ├── README.md               # dashboard screenshot notes
│   └── app-*.png               # dashboard captures
├── Makefile                    # setup/data/prepare/train/forecast/evaluate/app/test
├── models/                     # joblib models, metrics, forecasts (committed)
├── presentation/               # final slide deck and demo materials
├── reports/                    # evaluation.md, tables/, figures/ (committed)
├── requirements.txt
├── scripts/fetch_data.py       # Zenodo download + verified extraction
├── src/
│   ├── config.py               # paths, regions, split, thresholds
│   ├── data.py                 # workbook loading and validation
│   ├── features.py             # segmentation, lags, rolling features, target
│   ├── prepare.py              # processed CSV + feature_columns.json
│   ├── train.py                # temporal split, models, metrics
│   ├── forecast.py             # recursive forecasts and risk tiers
│   ├── evaluate.py             # reports
│   └── inference.py            # live path for the deployed estimator
└── tests/                      # pytest contract, feature, artifact, risk, inference tests
```

## Dashboard screenshots

The app has five tabs: **Region forecast**, **Run model** (live inference with
what-if inputs), **National overview**, **Model performance**, and **About &
methods**.

![Dashboard — selected region forecast](docs/app-overview.png)

![Dashboard — national risk overview](docs/app-national.png)

![Dashboard — live model run](docs/app-run-model.png)

Captured at 1440 px from the running app; refresh them after major UI changes
(see [`docs/README.md`](docs/README.md)). The dashboard reads
`models/forecasts.csv`, `models/metrics.json`,
`models/test_predictions.csv`, and `data/processed/regional_weekly.csv`; the
"Run model" tab additionally loads `models/best_model.joblib`,
`models/feature_columns.json` and `models/interval_quantiles.json`. Run the
pipeline first so those files exist.

## Limitations

- **2020–2021 gap.** There is no training data for the COVID-19 period. The
  model cannot learn how reporting disruption or altered transmission during
  those years behaved, and it makes no forecasts inside the gap.
- **Weather persistence.** Multi-week forecasts hold rainfall, temperature, and
  humidity at their last observed values. A real weather forecast, or a
  seasonal climate outlook, could change the trajectory substantially. The
  four-week forecast is therefore conditional on "weather stays as it is".
- **Reporting artifacts.** Case counts come from passive surveillance and can be
  revised, delayed, or incomplete. Zero and near-zero weeks make percentage
  errors unstable. Region-level aggregation hides barangay and city
  heterogeneity, and the quality flags are not fully exploited by the model.
- **Compounding horizon error.** Forecasts are recursive; errors at horizon 1
  feed into horizon 2, and so on. Intervals are pooled across regions from a
  2022–2023 backtest, so they can be too narrow for regions or periods unlike
  that window and are not formally calibrated.
- **Contract alignment.** The forecaster emits six additive diagnostic columns
  (`seasonal_baseline`, `baseline_years`, `baseline_method`, `growth_points`,
  `level_points`, `interval_method`) and compares the forecast level with a
  seasonal median. Both are documented in `contracts.md`; the core 14 columns
  are unchanged for consumers.
- **Single validation year.** Model choice is based on 2023 validation RMSE, not
  the test window, but 2023 is one year and hyperparameter selection can still
  overfit it. Treat the test metrics as one draw from a changing epidemic
  process, not an upper bound that will hold in a new season.
- **Single pooled model.** One model with region indicators may underfit
  region-specific dynamics and outbreak regimes. No external validation,
  prospective backtest, or comparison with DOH operational forecasts is
  included.
- **Not medical advice.** Forecasts and risk tiers support planning. They must
  not be used alone for clinical decisions, outbreak declarations, or
  individual patient care. Consult DOH, LGU health officers, and local
  epidemiologists.

## Future work

- Run a prospective pilot with DOH: issue forecasts before outcomes exist,
  pre-register the alert threshold, and score precision, recall, and lead time
  over at least one full dengue season.
- Replace weather persistence with PAGASA forecasts or seasonal climate
  outlooks, and test weather-informed versus weather-persistence variants.
- Add probabilistic calibration (quantile regression, conformal prediction, or
  count models such as Negative Binomial) and proper coverage diagnostics.
- Add spatio-temporal or hierarchical models that share strength across
  regions while allowing region-specific seasonality.
- Incorporate reporting-delay nowcasting and revision-aware targets.
- Prospectively backtest the risk tiers against DOH alerts and evaluate the
  operational cost of false alarms.
- Extend to city/barangay scale where data quality supports it, and publish
  reproducible evaluation reports for each forecast vintage.
- Automate weekly data refresh, artifact versioning, and dashboard deployment.

## Tests

`tests/` contains fast contract tests for the processed datasets, feature
targets and lags (including the 2020–2021 gap), artifact schemas, forecast
invariants, risk-tier boundaries, and the 17-region configuration. It also
covers live inference: the deployed estimator must reproduce the saved batch
outlook and honour the input contract. The suite reads the generated CSV/JSON
artifacts and never downloads the workbook or trains a model. At the time of
writing it collects **88 tests**; run `pytest -q` from the repository root after
the pipeline has produced its artifacts.
