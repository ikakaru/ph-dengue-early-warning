# Q&A preparation

Fifteen likely questions, with the answer the evidence supports. Keep answers
to 30–60 seconds; lead with the number, then the caveat. Where a claim is not
measured, say so rather than improvising a figure.

## Numbers to have on the tip of your tongue

| Fact | Value |
|---|---:|
| Raw panel / modelling rows / features | 7,072 / 6,664 / 60 |
| Train (<2024) / validation (2023) / test (2024–25) | 4,913 / 884 / 1,751 |
| Validation RMSE: LR / RF / GB | 44.26 / 51.89 / 55.74 |
| Test MAE / RMSE / R²: LR | 48.594 / 89.781 / 0.961 |
| Test RMSE: RF / GB / persistence | 124.095 / 135.042 / 98.519 |
| LR vs persistence | −8.87% RMSE, −9.6% MAE; sMAPE 19.15 vs 16.56 |
| Regions won by LR | 13 / 17 |
| Alert @1.5×: events / base rate | 119 / 6.8% |
| Alert @1.5×: precision / recall / F1 | 56.2% / 68.9% / 0.619 |
| Persistence @1.5×: precision / recall / F1 | 89.7% / 21.8% / 0.351 |
| Weather peak lags: rain / humidity / temperature | 4 wk / 8 wk / 12 wk |
| Pooled rho: rain / humidity / temperature | +0.319 / +0.456 / +0.476 |
| Forecast example (Central Luzon, W1) | 384 (335–426), Low |
| Live what-if (cases 375→800, W1) | 384 → 754 (705–796), Moderate |

---

## 1. Why did Linear Regression beat Random Forest and Gradient Boosting?

**Short answer.** Validation selected it before the test window: RMSE 44.26 vs
51.89 (RF) and 55.74 (GB). The test confirmed it: 89.78 vs 124.10 and 135.04.
The signal is largely additive and highly autocorrelated, and 4,913 training
rows with 60 features favour a low-variance linear fit. The tree models
partition the feature space and cannot predict above the largest case count
they saw in training; 2024–25 contained levels above the 2023 validation year,
so their predictions saturated while the linear model could extrapolate.

**Do not overclaim.** This is a bias–variance and extrapolation result on one
test window, not proof that linear regression is universally better for dengue.

## 2. Why not ensemble all the models?

**Short answer.** No blend was measured, so I will not quote a blend number.
The selection rule was frozen before the test set was touched; choosing blend
weights after seeing 2024–25 would be test-set tuning. A defensible blend would
need pre-registered weights fitted on 2023 (or a new validation window) and a
fresh untouched test window. Given both tree models were worse than persistence
on test, an equal-weight blend would likely import their extrapolation bias —
and the simpler linear model is easier to explain to a health office.

## 3. How did you prevent leakage?

**Short answer.** The split is strictly temporal, never random:

- 2024-01-01 to 2025-12-15 is the test set, scored once and never used for
  fitting or selection.
- The 2023 validation window (884 rows) is fitted only on data before
  2023-01-01 and scored on 2023; the configuration is then frozen.
- The final model is refit on all data before 2024 (4,913 rows).
- The `StandardScaler` is inside the pipeline, so it is fitted on each training
  fold only.
- Case and weather lags/rolling windows are segment-aware; no feature crosses
  the 2020–2021 gap. The target is `cases[t+1]` in the same region and segment.
- Recursive forecasts append predictions, never future actuals. Interval
  quantiles come from a pre-2024 rolling-origin backtest.
- Feature importance is computed on the 2023 validation window, not test.

The subtle point: test-row features are built from history available at the
forecast origin. That is not leakage; using the test target or future weather
would be.

## 4. Why were 2020 and 2021 excluded?

**Short answer.** The publisher excluded 104 weeks because COVID-19 disrupted
surveillance and reporting. The missingness is not random, so including those
years would mix a reporting collapse with transmission dynamics. The feature
builder starts a new segment after a gap longer than 14 days, so no lag or
rolling window crosses the hiatus. The cost is that the model never learns how
that regime behaved, and it makes no forecasts inside the gap.

## 5. What does the 80% interval actually mean?

**Short answer.** It is an empirical **planning range**, not a formally
calibrated probability interval. A rolling-origin backtest on pre-2024 data
refits the deployed estimator at 22 origins across 2022–23, runs the same
recursive 1–4 step path, and pools residuals by horizon (374 residuals per
horizon = 22 origins × 17 regions). The 10th and 90th percentiles are added to
the point forecast and clipped at zero. For Central Luzon week 1: 384 with
335–426, from q10 −49.3 and q90 +42.1. For week 4 the band is wider
(−88.7/+126.1). The quantiles are pooled across regions, so they can be too
narrow for regions or periods unlike 2022–23.

## 6. What happens to the weather in weeks 2–4?

**Short answer.** Rainfall, temperature and humidity are held at their last
observed values for the whole four-week walk. The multi-week forecast is
therefore conditional on “weather stays as it is” — it is not a weather
forecast. Only the one-week target is evaluated, where the latest weather is
known. I do not claim weather-driven skill at horizons 2–4; replacing persisted
weather with PAGASA or numerical weather prediction is future work.

## 7. Isn’t the R² of 0.961 too good?

**Short answer.** Yes, if it is read as “96% of week-to-week variation is
explained”. The pooled R² includes large between-region differences in case
levels; getting the regional scale right earns a high R² even when the timing
of a rise is wrong. The within-region, centred R² is 0.938 — still high, but
lower. The honest view is the per-region table plus MAE/RMSE: 13 of 17 regions
beat persistence, but the worst errors are turning points in NCR, Region III,
Region IV-A and CAR. Pooled R² should never be the headline.

## 8. How does the live inference in the app work?

**Short answer.** The **Run model** tab loads `best_model.joblib`,
`feature_columns.json`, `regional_weekly.csv` and `interval_quantiles.json`. It
takes the selected region’s latest observed week, applies optional what-if
overrides to cases, rainfall, temperature or humidity, rebuilds the same
60-feature vector, and calls the same recursive forecast path used by the batch
job. It does not retrain and does not write files. With no overrides it
reproduces `models/forecasts.csv` exactly; `tests/test_inference.py` checks
this. Changing the latest cases from 375 to 800 moves week 1 from 384 to 754
(705–796), tier Moderate, a delta of +369.9 against the saved outlook. That is
a one-input what-if, not a new forecast vintage.

## 9. What happens with invalid input?

**Short answer.** The live path validates before it predicts:

- region must be one of the 17 configured keys;
- horizons must be integers 1–4;
- cases 0–20,000; rainfall 0–500 mm; temperature 15–40 °C; humidity 0–40 g/kg;
- values must be finite; unknown override keys are rejected;
- the region needs at least 30 weeks of history, and the panel must have no
  missing or non-finite cases/weather;
- missing model artifacts raise a readable error naming the regenerate command.

The UI shows the error and does not produce a number. It does not silently
impute weather or accept an arbitrary CSV.

## 10. What is the dataset licence?

**Short answer.** The Zenodo record declares **CC BY 4.0**, while the archive’s
own `LICENSE` file contains the **Project NOAH Open Data License (ODbL)**. They
are not identical: ODbL adds a share-alike condition. For redistribution, follow
the more restrictive bundled licence — attribute Project NOAH and its
contributors, and treat derivative databases as ODbL — and confirm with the
dataset authors if the discrepancy matters for your use. The repository’s code
has no licence yet; add one before redistributing code. Cite Pelitro et al.
(2026), DOI `10.5281/zenodo.21978184`.

## 11. What AI tools did you use, and what can you explain yourself?

**Short answer.** AI coding assistants were used for implementation scaffolding,
test and figure generation, and documentation. Every number in the deck is
produced by checked-in scripts (`src/train.py`, `src/forecast.py`,
`src/evaluate.py`), not hand-typed into a table. I can walk through the temporal
split, the 60 feature definitions, the validation selection rule, the empirical
interval construction, the alert backtest, and the live inference path; I can
also reproduce `make all`. Be explicit about which parts were AI-assisted rather
than claiming every line was hand-written.

## 12. What is the biggest limitation?

**Short answer.** It is retrospective, with a single test window and no
prospective validation. The absolute gain over persistence is modest — 8.87%
RMSE, 9.6% MAE — and persistence is better on relative error. Weather is held
constant after week 1, small regions are noisy, and extreme 2× surges are mostly
missed. The project demonstrates retrospective skill; it does not prove
operational value. A prospective DOH pilot is the only way to establish that.

## 13. What would you do with another month?

**Short answer.** Run a prospective pilot with DOH: issue forecasts before
outcomes exist, pre-register the threshold, and score precision, recall and lead
time over a full season. In parallel, test a hierarchical or negative-binomial
model that lets small regions borrow strength, replace persisted weather with
PAGASA/NWP inputs, add nowcasting for reporting delays, and choose alert
thresholds with explicit false-alarm costs. The pilot comes before more model
variants.

## 14. Why does persistence win sMAPE and MAPE but lose RMSE and MAE?

**Short answer.** The metrics weight errors differently. MAE and RMSE are in
cases, so large regions dominate; a 100-case miss in NCR counts the same as 100
one-case misses would in percentage terms. sMAPE and MAPE divide by the case
level, so small, noisy regions dominate; a 10-case miss on 20 cases is 50%.
Persistence is hard to beat on relative error when counts are low, but it
misses 78% of 1.5× surges (recall 21.8% vs 68.9%). For planning, absolute error
and alert recall are more decision-relevant; report both families, not one.

## 15. Why 1.5×, and not 2× or 1.25×?

**Short answer.** A surge is actual next-week cases at least 1.5× the trailing
four-week average (origin week plus three prior weeks). It was pre-specified as
a decision-relevant threshold. At 1.5× there are 119 events in 1,751
region-weeks (6.8% base rate), enough to estimate precision and recall: 56.2%
and 68.9%, F1 0.619. At 2× only 23 events occur; recall falls to 30.4% and F1
to 0.28. At 1.25× recall rises to 71.1% at 67.2% precision, but the system fires
311 alerts. The threshold is a policy and cost choice, not a statistical
optimum. The dashboard risk tier is a different rule: growth plus seasonal
level, not the 1.5× backtest.

---

## Three likely follow-ups

**Why one-week ahead rather than four?** The one-week target is the only
horizon with a real evaluation. Weeks 2–4 are a recursive planning path, with
weather held constant; their uncertainty is larger than the week-1 metrics
suggest. Four weeks is a product feature, not a validated claim.

**Why one pooled model instead of 17 regional models?** The panel has 6,664
rows; pooling shares strength and uses region one-hot indicators. It can
underfit local dynamics, which is why small regions (V, VIII) are weaker. A
hierarchical model is the right next step.

**Why not deep learning?** With 4,913 training rows, strong tabular baselines,
and a need to extrapolate beyond the training range, a deep sequence model is
not obviously better and is harder to explain. I would test it only with a
pre-registered protocol and a prospective or rolling evaluation.

---

## Answers to avoid

- “The model is 96% accurate.” It is not a classification accuracy; R² is
  pooled and inflated.
- “It predicts outbreaks.” It forecasts weekly case counts, with wide intervals
  and missed turning points.
- “Weather causes dengue.” The analysis is ecological correlation, confounded
  by season; no causal effect is estimated.
- “The four-week forecast is validated.” Only week 1 is evaluated.
- “The app uses live data.” It reads the latest prepared artifacts; refresh is
  batch.
- “We beat persistence.” Only on RMSE/MAE and 13/17 regions; persistence wins
  sMAPE/MAPE and two regions.
