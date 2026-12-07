# Dataset documentation — Philippine dengue early-warning system

This document is the dataset and data-preparation record for the course
submission. Every count below was computed from the files in this repository and
is re-checked by the script in [Verification](#8-verification). The modelling
artifacts are authoritative; this page explains them.

## At a glance

| Item | Value |
|---|---|
| Publisher | Zenodo, record `10.5281/zenodo.21978184` |
| Dataset title | *Weekly Dengue Incidence Linked to Meteorological Variables at City, Regional, and Multi-Setting Scales* |
| Sheet used | **Regional Data** |
| Original records | **7,072** weekly region observations |
| Coverage | **17** Philippine administrative regions × **416** ISO weeks |
| Years | 2016–2019 and 2022–2025; **2020–2021 excluded by the publisher** |
| First / last observation | 2016-W1 (2016-01-04) / 2025-W52 (2025-12-22) |
| Target | `target_cases_next_week` = weekly dengue cases one week after the forecast origin |
| Model features | **60** engineered features (case history, weather, seasonality, region) |
| Modelling rows | **6,664** after warm-up and target trimming |
| Split | **4,913** train / **884** validation (2023) / **1,751** test (2024–2025) |
| Licence | Zenodo metadata says CC BY 4.0; bundled file says Project NOAH ODC-ODbL 1.0 (see §7) |
| Ethics | UP Research Ethics Committee, REC Protocol No. 2024-0004-F-FMDS (3 Oct 2024) |

## 1. Source and citation

**Record:** [https://doi.org/10.5281/zenodo.21978184](https://doi.org/10.5281/zenodo.21978184)

**Title:** *Weekly Dengue Incidence Linked to Meteorological Variables at City,
Regional, and Multi-Setting Scales*

**Authors** (as printed in the dataset's bundled citation block):

> Troy Owen Matavia, Keanu John Pelitro, Kylone Soriano, Gereka Marie Garcia,
> Julia Fye Manzano, Klara Bilbao, Aira Joy Delos Angeles, Rolando Cruz,
> Alfredo Mahar Lagmay, DJ Darwin Bandoy

**Publication:** 2026. This release's archive entries are timestamped
**2026-08-17**, and the workbook's own document properties record a last
modified time of `2026-08-17T08:21:10Z`. The Zenodo landing page is the
authoritative source for the formal publication date and author order.

**File used:** `Dengue_Environmental Vars_Dataset.xlsx`, sheet **Regional Data**.
The workbook also contains `QC Data` (Quezon City) and `Multi-Setting Data`
(8 settings); this project uses only the regional sheet.

**Download path:** `scripts/fetch_data.py` downloads the archive from the
Zenodo REST file endpoint configured in `src/config.py`:

```text
https://zenodo.org/api/records/21978184/files/dengue-environmental-dataset-main.zip/content
```

The archive is 37,293,635 bytes (about 36 MiB); its SHA-256 is
`f9f6f85e2d035f3dd0c3c1fb56ea41fb46f6ce7fe2f1ebb20808d6692a39a412`. The
extracted workbook is 1,028,105 bytes with SHA-256:

```text
94c65ce24e13c132007f67da9b4d10f7023e9429fff79c358b1de938f982dd78
```

**DOI note (publisher inconsistency).** The `README.md` inside the downloaded
archive cites `10.5281/zenodo.19448854` in its BibTeX block, while the record
this repository downloads is `10.5281/zenodo.21978184`. Zenodo version records
can carry different DOIs. This project uses **21978184** for every number in
this repository; the bundled citation points to a different record. The two may
be versions of the same data, but that cannot be confirmed offline. Cite the
version actually used and keep both identifiers if the instructor asks for the
dataset descriptor.

## 2. What the dataset contains

The **Regional Data** sheet has 7,072 data rows and nine columns:

| Publisher column | Renamed to | Type | Unit | Source | Role |
|---|---|---|---|---|---|
| `REGION` | `region` | text | — | DOH administrative classification | 17-region key |
| `YR` | `year` | integer | year | Source time field | ISO year |
| `WN` | `week` | integer | week 1–52 | Source time field | ISO week number |
| `DC_DOH` | `cases` | integer | cases/week | DOH Epidemiology Bureau (FOI 2026-031, released 30 Jan 2026) | **Target basis** |
| `RF_HDX` | `rainfall` | float | mm/week | CHIRPS v2 via HDX, regional area-weighted | Feature |
| `Temp_ERA5-Land` | `temperature` | float | °C | ERA5-Land, regional area-weighted | Feature |
| `SH_ERA5-Land` | `humidity` | float | g/kg | ERA5-Land, regional area-weighted | Feature |
| `FLAG_DEKADAL_APPROX` | `flag_dekadal_approx` | 0/1 | — | Derived by publisher | Quality flag |
| `FLAG_PLAUSIBILITY` | `flag_plausibility` | 0/1 | — | Derived by publisher | Quality flag |

The 17 regions are NCR, CAR, REGION I–XIII, MIMAROPA, and BARMM. Each region
has exactly 416 rows (8 years × 52 weeks), with no duplicate `(region, year,
week)` keys. All eight years have 52 weeks; the workbook has no 53rd-week rows.

**Descriptive statistics (raw 7,072 rows):**

| Statistic | Cases |
|---|---:|
| Total | 2,173,966 |
| Mean per region-week | 307.4 |
| Median | 183 |
| Minimum | 1 |
| Maximum | 4,868 (REGION IV-A, 2019-W35, 2019-08-26) |
| Zero-case weeks | 0 |

**Cases by year:**

| Year | Rows | Cases |
|---|---:|---:|
| 2016 | 884 | 219,772 |
| 2017 | 884 | 143,271 |
| 2018 | 884 | 237,047 |
| 2019 | 884 | 415,845 |
| 2020 | — | excluded by publisher |
| 2021 | — | excluded by publisher |
| 2022 | 884 | 254,979 |
| 2023 | 884 | 210,577 |
| 2024 | 884 | 397,143 |
| 2025 | 884 | 295,332 |
| **Total** | **7,072** | **2,173,966** |

The largest regional totals are REGION III (305,289), REGION IV-A (298,760) and
NCR (251,499); the smallest is REGION V (27,836). The panel is unbalanced in
scale but balanced in time: every region has the same 416 weeks.

There is **no missing data** in the nine regional columns. In particular, all
7,072 rainfall, temperature and specific-humidity values are present, all case
counts are non-negative, and there are no duplicate keys. This is unusually
clean for surveillance data and is a property of the published sheet, not of
imputation in this project.

## 3. Target variable

The target is:

```text
target_cases_next_week = cases at the same region, one ISO week after the forecast origin
```

Formally, for a forecast origin at week `t`:

```text
X_t  = features built from weeks <= t
y_t  = cases[t + 1]
```

The shift is applied **within `(region, segment)`**, so the target never crosses
the 2020–2021 gap and never borrows a count from another region
(`src/features.py`, `build_features`). The last observation of each continuous
segment therefore has no target and is dropped; that is 17 regions × 2 segments
= 34 rows.

**Why one week ahead?** DOH publishes weekly counts, and a one-week-ahead
forecast is the shortest horizon with a complete feature row at the time the
forecast is made. The dashboard extends the same fitted model recursively to
four weeks (`src/forecast.py`); weeks 2–4 are a separate, less certain product.

**Target distribution (6,664 modelling rows):**

| Statistic | Cases |
|---|---:|
| Minimum | 1 |
| P10 | 46 |
| Median | 191 |
| Mean | 317.8 |
| P90 | 719 |
| Maximum | 4,868 |
| Zero values | 0 |

The target is right-skewed, as expected for an epidemic count series. The model
is trained on raw counts with squared error, which is why large-region errors
dominate the pooled RMSE and why the evaluation report also gives per-region and
relative-error views.

## 4. Features and why each family exists

The same **60-feature** matrix is used for every model. The list is frozen in
`models/feature_columns.json` and produced by `src/features.py`.

| Family | Columns | Count | Why it exists |
|---|---|---:|---|
| Case lags | `cases_lag1`, `cases_lag2`, `cases_lag3`, `cases_lag4`, `cases_lag5`, `cases_lag6`, `cases_lag8` | 7 | Dengue counts are strongly autocorrelated; the last few weeks carry the current level, trend and short-term momentum. Lags 1–6 cover the recent trajectory; lag 8 adds a two-month echo. Week 7 is not in the frozen configuration. |
| Case rolling summaries | `cases_roll4`, `cases_roll8`, `cases_roll12`, `cases_std4`, `cases_max4` | 5 | Rolling means smooth reporting noise and represent the monthly/quarterly level. The 4-week standard deviation and maximum capture volatility and the recent peak, which help distinguish a steady rise from a spike. |
| Weather lags | `rainfall_lag0..8`, `temperature_lag0..8`, `humidity_lag0..8` (lags 0, 1, 2, 3, 4, 6, 8) | 21 | Mosquito breeding, survival and virus incubation act with delays of days to weeks. Lags 0–8 cover same-week exposure through a two-month lag; 8 weeks is long enough to include the lagged associations found in the publisher's validation and in `reports/evaluation.md`. |
| Weather rolling means | `rainfall_roll4`, `rainfall_roll12`, `temperature_roll4`, `temperature_roll12`, `humidity_roll4`, `humidity_roll12` | 6 | Weekly weather is noisy; 4- and 12-week means represent the exposure window and reduce week-to-week measurement noise. |
| Seasonality | `week_sin`, `week_cos`, `week_sin2`, `week_cos2` | 4 | Philippine dengue is strongly seasonal. Two harmonics give a smooth annual cycle with a broad peak and a possible secondary shoulder, without 52 dummy variables. |
| Region indicators | `region_BARMM` … `region_REGION XIII` | 17 | One pooled model serves all 17 regions. Region one-hots give each region its own intercept while sharing the slope coefficients, which is more data-efficient than 17 separate models for small regions. |

The first and second ISO-week harmonics use an angle of `2π × week / 52.18`;
the 52.18 denominator avoids a discontinuity at the 52/53-week boundary.

**No future weather is used.** At forecast origins, all weather features are
observed. In the recursive 2–4 week forecast, rainfall, temperature and humidity
are held at their last observed values; this is a documented persistence
assumption, not a weather forecast. See `src/forecast.py` and the limitations in
`reports/evaluation.md`.

**Collinearity is deliberate but documented.** `cases_roll4` is the exact mean
of `cases_lag1..4`, so the linear design matrix is rank-deficient and OLS
coefficients cancel. The pipeline therefore reports **permutation importance**
rather than coefficient magnitudes. Predictions were checked against a manual
matrix product and against the saved forecasts; see `models/model_card.md`.

## 5. Data-preparation process

The pipeline is `scripts/fetch_data.py` → `src/prepare.py` → `src/train.py` →
`src/forecast.py` → `src/evaluate.py`. Preparation is deterministic and
idempotent.

| Step | What happens | Code |
|---|---|---|
| 1. Acquire | Download the Zenodo archive once, verify it is a zip, and extract it with path-traversal checks. If the workbook already exists, the script does nothing. | `scripts/fetch_data.py` |
| 2. Load | Read the `Regional Data` sheet with `pandas.read_excel`. | `src/data.py` |
| 3. Rename | Map the publisher columns to the project names in the table above. | `src/config.py` (`RAW_RENAME`) |
| 4. Date | Build an ISO week string `YYYY-Www-1` from `YR`/`WN` and parse it as the Monday that starts the week (`%G-W%V-%u`). All 7,072 rows parse; every date is a Monday. | `src/data.py` (`iso_week_to_date`) |
| 5. Clean | Coerce cases to float, clip negative counts to zero, coerce the three weather columns to numeric. In this release no case was negative, so clipping changed nothing. | `src/data.py` |
| 6. Validate | Assert no duplicate `(region, date)`, no unknown region, no missing cases, no negative cases; report missing meteorology. All checks pass. | `src/data.py` (`validate`) |
| 7. Segment | Sort by region and date; start a new segment whenever the gap since the previous observation exceeds **14 days**. The 2020–2021 gap creates one break, so each region has exactly two continuous segments. | `src/features.py` (`assign_segments`) |
| 8. Features | Build case lags/rolls, weather lags/rolls, ISO-week harmonics and region one-hots **inside each `(region, segment)` group**. | `src/features.py` (`build_features`) |
| 9. Target | Shift cases by −1 within the same group so `target_cases_next_week = cases[t+1]`. | `src/features.py` |
| 10. Trim | Drop rows with any missing feature or target. The 12-week rolling window needs 12 observations including the origin, so the first 11 rows of each segment are warm-up; the last row of each segment has no next-week target. | `src/features.py` (`modelling_frame`) |
| 11. Write | Write `data/processed/regional_weekly.csv` (7,072 rows), `data/processed/features.csv` (6,664 rows), and `models/feature_columns.json` (60 names). | `src/prepare.py` |

### Row accounting

| Stage | Rows | Explanation |
|---|---:|---|
| Published regional sheet | 7,072 | 17 regions × 416 weeks |
| − warm-up | −374 | 11 rows per segment × 2 segments × 17 regions |
| − segment tail | −34 | 1 row per segment × 2 segments × 17 regions (no `t+1` target) |
| **Modelling frame** | **6,664** | 17 regions × 392 rows (196 per segment) |

The modelling frame runs from **2016-03-21** to **2025-12-15**. The first date
is the 12th observation of the 2016 segment; the last date is the last origin
with an observed 2025-W52 outcome. No feature or target value in the 6,664-row
frame is NaN.

### Temporal split

| Split | Window | Rows | Use |
|---|---|---:|---|
| Train | 2016-03-21 → 2023-12-25 | 4,913 | Fit the final model |
| Validation | 2023-01-02 → 2023-12-25 | 884 | Model/transform/hyperparameter selection only |
| Test | 2024-01-01 → 2025-12-15 | 1,751 | Reported once, never used for selection |

The validation window is a **subset of the training period**; after selection,
the chosen configuration is refitted on all data before 2024-01-01 (4,913 rows).
The test set starts strictly after the last training date. There is no random
shuffle, no k-fold, and no test leakage. The 2019 and 2022 folds in
`models/metrics.json` are robustness checks only.

## 6. Quality flags and known data issues

### All rows are dekadal-approximated rainfall

`FLAG_DEKADAL_APPROX = 1` for **all 7,072 rows**. The publisher derives
`RF_HDX` by proportionally disaggregating 10-day CHIRPS totals to weekly values.
Implications:

- The weekly rainfall series is an **approximation**, not a direct weekly
  measurement. Short, intense storms may be smoothed or shifted by a few days.
- The model uses rainfall lags and 4/12-week means, which are less sensitive to
  day-level timing than a daily analysis would be.
- Do not use this panel to claim a precise rainfall threshold or a same-day
  rainfall effect. The evaluation report treats weather associations as
  ecological, not causal.

### Six plausibility flags

`FLAG_PLAUSIBILITY = 1` flags a week-to-week case change larger than ±500%.
There are six such rows; all are retained in the model.

| Region | ISO week | Date | Previous week | Cases | Change |
|---|---|---|---:|---:|---:|
| BARMM | 2017-W50 | 2017-12-11 | 1 | 7 | +600% |
| REGION I | 2023-W1 | 2023-01-02 | 8 | 56 | +600% |
| REGION II | 2016-W52 | 2016-12-26 | 7 | 67 | +857% |
| REGION VI | 2019-W52 | 2019-12-23 | 2 | 44 | +2,100% |
| REGION VII | 2017-W1 | 2017-01-02 | 16 | 583 | +3,544% |
| REGION X | 2023-W2 | 2023-01-09 | 26 | 291 | +1,019% |

Five of the six fall in the year-end/new-year weeks (W50, W52, W1, W2), which is
consistent with holiday reporting artefacts rather than genuine explosions.
The publisher calls the flag **advisory**, not proof of an error. Dropping these
rows would remove real high-season surges and bias the model, so they are kept.
The flag itself is not used as a model feature; that is a documented limitation.

### The 2020–2021 gap

The publisher excluded 2020 and 2021 entirely: there are no rows to flag,
impute or forecast. The project treats the series as two segments and starts new
lags at 2022-W1. The gap means the model has no information about COVID-era
reporting disruption, altered transmission, or the surveillance system's
recovery. It also means seasonality is estimated from eight years, not ten.

### ISO-week metadata ambiguity

The workbook's `Data Dictionary` defines `WN` as an **ISO epidemiological week
number**, and the project follows that definition. The workbook's `Dataset
Summary` separately describes the environmental series as continuous 7-day
blocks counted from 2010-01-01, with rare 53rd blocks folded into week 52. The
publisher's own README calls this wording "not fully reconciled."

This project uses the ISO interpretation because it matches the Data Dictionary,
the weekly DOH convention, and the observed 52-week years. If the continuous-
block interpretation were correct, the Monday labels could shift by a few days;
the week **ordering**, case counts, lags and split boundaries would be
essentially unchanged, but exact date claims in this repository should be read
as ISO-week labels rather than independently verified reporting dates.

### Other data-quality notes

- No zero-case weeks and no missing weather values in the regional sheet.
- The maximum (4,868 cases, REGION IV-A 2019-W35) is below the ±500% flag
  because the preceding weeks were already high; it is a genuine epidemic peak,
  not a data error.
- Region-level aggregation hides city/barangay heterogeneity; the publisher's
  QC sheet has finer data but is not used here.
- Case counts are unadjusted passive-surveillance counts. Reporting
  completeness, case definitions and revisions can vary by region and week.
- Holiday weeks (especially W51–W52) show reporting dips. The evaluation report
  warns that these can look like epidemiological turning points.

## 7. Licensing, attribution and ethics

### Licence conflict

The two licence statements in the publisher's release are **not identical**:

1. The **Zenodo record metadata** declares **CC BY 4.0** (attribution; allows
   redistribution and adaptation, including proprietary derivatives with
   attribution).
2. The **`LICENSE` file inside the downloaded archive** contains the **Project
   NOAH Open Data License**, which is the **Open Data Commons Open Database
   License (ODC-ODbL) 1.0**. ODbL adds a **share-alike** condition: if you
   publicly use an adapted database, the adapted database must be offered under
   ODbL, with attribution to Project NOAH and its contributors.

**Conservative handling used here:** treat the data as **ODC-ODbL 1.0** for any
redistribution, because ODbL is the more restrictive of the two and it is the
licence bundled with the files. Attribute the dataset authors and Project NOAH;
keep the ODbL notice with any derived database; do not relicense the data as
CC BY-only without confirming with the authors. If you need to rely on CC BY
for a specific reuse, ask the corresponding author (Keanu John Pelitro,
`kapelitro@up.edu.ph`) and record the answer.

The project **code** does not declare a licence yet. Add one before
redistributing the code; the data licence and the code licence are separate.

### What this repository redistributes

- The 36 MiB raw archive and the extracted workbook are **not committed**
  (`.gitignore`); `scripts/fetch_data.py` rebuilds them from Zenodo.
- The small processed CSVs (`data/processed/regional_weekly.csv`,
  `data/processed/features.csv`) **are committed** so the instructor can verify
  counts without downloading the workbook. They are a derivative database of the
  publisher's data and remain subject to the attribution/share-alike terms
  above.
- The trained models, metrics, forecasts and evaluation tables are committed;
  they are outputs of this project's code, not redistributed source data.

### Ethics

The publisher's README states that the study was approved by the **University
of the Philippines Research Ethics Committee**, **REC Protocol No.
2024-0004-F-FMDS**, dated **3 October 2024**. Informed consent was not
applicable because the released dataset contains no personal identifiers.

This project is a **secondary analysis of aggregated, public, region-level
counts**. It collects no new human-subjects data, uses no patient records, and
publishes no individual-level information. The dashboard shows only regional
aggregates. The ethical risks that remain are:

- **Stigma and blame.** A high-risk label describes a place and a week, not the
  people there. Do not use it to stigmatise communities or individuals.
- **False certainty.** Forecasts are uncertain; intervals and limitations must
  travel with the numbers. The app says this explicitly.
- **Operational misuse.** The output is a planning aid, not a diagnosis, a
  travel restriction, or an automatic resource-allocation rule. Confirm signals
  with the regional DOH office and local epidemiology staff.

## 8. Verification

Run from the repository root. The first block is read-only and checks the
published workbook, the processed panels and the model artifacts against the
counts in this document.

```bash
cd /path/to/dengue

python3 - <<'PY'
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(".")
RAW = ROOT / "data/raw/dengue-environmental-dataset-main/Dengue_Environmental Vars_Dataset.xlsx"
EXPECTED_WORKBOOK_SHA256 = "94c65ce24e13c132007f67da9b4d10f7023e9429fff79c358b1de938f982dd78"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


assert RAW.exists(), f"missing workbook: {RAW}"
assert sha256(RAW) == EXPECTED_WORKBOOK_SHA256, "workbook checksum changed"

raw = pd.read_excel(RAW, sheet_name="Regional Data")
assert raw.shape == (7072, 9), raw.shape
assert raw["REGION"].nunique() == 17
assert raw.groupby("REGION").size().eq(416).all()
assert set(raw["YR"]) == {2016, 2017, 2018, 2019, 2022, 2023, 2024, 2025}
assert raw.duplicated(["REGION", "YR", "WN"]).sum() == 0
assert raw["FLAG_DEKADAL_APPROX"].eq(1).all()
assert int(raw["FLAG_PLAUSIBILITY"].sum()) == 6
assert raw[["RF_HDX", "Temp_ERA5-Land", "SH_ERA5-Land"]].notna().all().all()
assert raw["DC_DOH"].min() == 1 and raw["DC_DOH"].max() == 4868
assert int(raw["DC_DOH"].sum()) == 2173966

weekly = pd.read_csv(ROOT / "data/processed/regional_weekly.csv", parse_dates=["date"])
assert len(weekly) == 7072
assert weekly["region"].nunique() == 17
assert str(weekly["date"].min().date()) == "2016-01-04"
assert str(weekly["date"].max().date()) == "2025-12-22"
assert (weekly["date"].dt.dayofweek == 0).all()

features = pd.read_csv(ROOT / "data/processed/features.csv", parse_dates=["date"])
columns = json.loads((ROOT / "models/feature_columns.json").read_text())
assert len(features) == 6664
assert len(columns) == 60
assert features["region"].nunique() == 17
assert (features.groupby("region")["segment"].nunique() == 2).all()
assert str(features["date"].min().date()) == "2016-03-21"
assert str(features["date"].max().date()) == "2025-12-15"
assert features[columns + ["target_cases_next_week"]].notna().all().all()

metrics = json.loads((ROOT / "models/metrics.json").read_text())
assert metrics["dataset"]["rows"] == 6664
assert metrics["feature_count"] == 60
assert metrics["best_model"] == "linear_regression"
assert metrics["split"]["train_rows"] == 4913
assert metrics["split"]["test_rows"] == 1751
assert (features["date"] < "2024-01-01").sum() == 4913
assert (features["date"] >= "2024-01-01").sum() == 1751
assert ((features["date"] >= "2023-01-01") & (features["date"] < "2024-01-01")).sum() == 884

forecasts = pd.read_csv(ROOT / "models/forecasts.csv")
assert len(forecasts) == 68
assert forecasts["region"].nunique() == 17
assert set(forecasts["horizon"]) == {1, 2, 3, 4}
assert (forecasts["lower"] <= forecasts["forecast_cases"]).all()
assert (forecasts["forecast_cases"] <= forecasts["upper"]).all()

print("OK: 7,072 raw rows -> 6,664 modelling rows; 60 features; "
      "4,913 train / 884 validation / 1,751 test; 68 forecast rows.")
PY
```

Expected output:

```text
OK: 7,072 raw rows -> 6,664 modelling rows; 60 features; 4,913 train / 884 validation / 1,751 test; 68 forecast rows.
```

To rebuild from scratch (the first command needs network; it is skipped if the
workbook is already present):

```bash
python3 scripts/fetch_data.py          # download + extract (idempotent)
python3 -m src.prepare                 # regional_weekly.csv, features.csv, feature_columns.json
python3 -m src.train                   # models, metrics.json, test_predictions.csv
python3 -m src.forecast                # forecasts.csv, interval_quantiles.json
python3 -m src.evaluate                # reports/evaluation.md, tables, figures
python3 -m pytest -q                   # contract, feature, artifact, risk and inference tests
```

Or, equivalently:

```bash
make all
```

The test suite is the machine-checkable version of the counts above. At the time
of writing it contains **88 tests**; they read the artifacts and never download
the workbook or retrain a model. The dataset-specific tests are
`tests/test_data.py` and `tests/test_features.py`.

**Why the instructor can verify it:** the source is a public DOI, the workbook
hash is fixed, the raw-to-modelling row accounting is explicit, the split is
strictly temporal, and every reported metric is regenerated by `make all` from
the committed processed CSVs and models. The processed CSVs are small enough to
commit, so verification does not require the 36 MiB download.

## 9. Honest limitations

- **Passive surveillance, not a census.** Case counts are reported through
  DOH's passive system and may be delayed, revised, or incomplete. A week with
  fewer reported cases is not necessarily a week with less transmission.
- **Holiday reporting dips.** Weeks 51–52 and the first weeks of January show
  systematic reporting artefacts. Five of the six plausibility flags sit in
  this window. The model can mistake a reporting dip for a real decline.
- **2020–2021 is missing by construction.** No statement about COVID-era
  transmission, reporting disruption or immunity can be supported by this
  panel.
- **Ecological, not causal, weather associations.** Rainfall, temperature and
  humidity are regional averages and are strongly seasonal and mutually
  correlated. The correlations in `reports/evaluation.md` describe shared
  seasonality; they do not identify a causal effect or a precise exposure
  threshold.
- **Weekly rainfall is approximated.** Every row has
  `FLAG_DEKADAL_APPROX = 1`; the weekly rainfall values come from proportional
  disaggregation of 10-day totals.
- **Region-level only.** The 17-region panel hides province, city and barangay
  heterogeneity. A regional average can mask a local outbreak.
- **One target, one week.** The model predicts next-week cases. The 2–4 week
  dashboard outlook is recursive and accumulates error; it is not validated by
  the one-week test metrics.
- **Weather is persisted in multi-week forecasts.** Weeks 2–4 assume weather
  stays at its last observed value. A real forecast or seasonal outlook could
  change the trajectory substantially.
- **One retrospective test window.** 2024–2025 is a single draw from a changing
  epidemic process. The 2024 season was unusually large; performance may not
  transfer to a different serotype mix, reporting regime or outbreak size.
- **Single pooled model.** Region indicators give region-specific intercepts,
  but slopes are shared. Small regions have weak signal; REGION V and REGION
  VIII are cases where persistence is competitive or better.
- **Flags are not fully exploited.** `flag_dekadal_approx` and
  `flag_plausibility` are documented but not used as model features; the model
  sees the same feature matrix for every row.
- **No prospective validation.** Every number is retrospective. A prospective
  DOH pilot with pre-registered alerts is the required next step before
  operational claims.
- **Metadata ambiguity.** The publisher's ISO-week vs continuous-block wording
  is unresolved; this project uses ISO weeks and documents the choice.
- **Not medical advice.** Forecasts and risk tiers are planning aids. They must
  not be used alone for clinical decisions, outbreak declarations, travel
  restrictions, or individual patient care.

## 10. Artifact inventory

| Path | Rows / size | What it is | Committed? |
|---|---|---:|---|
| `data/raw/dengue-env.zip` | 37,293,635 B | Zenodo archive | No (gitignored) |
| `data/raw/dengue-environmental-dataset-main/` | ~36 MB extracted | Workbook, licence, publisher README, shapefiles | No (gitignored) |
| `data/processed/regional_weekly.csv` | 7,072 rows, 449,798 B | Cleaned weekly panel | **Yes** |
| `data/processed/features.csv` | 6,664 rows, 3,635,328 B | Modelling frame, 72 columns incl. keys/metadata | **Yes** |
| `models/feature_columns.json` | 60 names | Frozen feature order | **Yes** |
| `models/linear_regression.joblib` | 4,926 B | Fitted linear model | **Yes** |
| `models/random_forest.joblib` | 36,561,377 B | Fitted random forest | **Yes** |
| `models/gradient_boosting.joblib` | 1,288,701 B | Fitted gradient boosting | **Yes** |
| `models/best_model.joblib` | 4,960 B | Deployed model (= Linear Regression) | **Yes** |
| `models/metrics.json` | 15,120 B | Validation/test metrics, per-region, importance metadata | **Yes** |
| `models/test_predictions.csv` | 1,751 rows, 166,398 B | Test predictions for all four models | **Yes** |
| `models/forecasts.csv` | 68 rows, 8,865 B | 17 regions × 4 horizons, intervals and risk tiers | **Yes** |
| `models/interval_quantiles.json` | 741 B | Empirical interval quantiles | **Yes** |
| `models/feature_importance.csv` | 180 rows, 8,440 B | Permutation importance, three models | **Yes** |
| `models/model_card.md` | 5,171 B | Model card | **Yes** |
| `reports/evaluation.md` | — | Full retrospective evaluation | **Yes** |
| `reports/tables/*.csv` | 16 tables | Source data for every report number | **Yes** |
| `reports/figures/*.png` | 7 figures | Report figures | **Yes** |
| `docs/app-overview.png`, `docs/app-national.png` | 2 screenshots | Dashboard captures | **Yes** |

The exact file sizes above are from the submission build; they can change
slightly when the pipeline is regenerated (for example, `metrics.json` includes
a generation timestamp). Counts, dates and the split are stable and are what the
verification script checks.
