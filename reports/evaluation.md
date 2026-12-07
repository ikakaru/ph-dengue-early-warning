# Philippines dengue early-warning system — evaluation report

*Retrospective evaluation of the one-week-ahead regional dengue forecasts. Report built from the modelling artifacts on 2026-12-07 11:39 UTC; test window **2025-01-06 to 2025-12-15** (850 region-weeks, 17 regions).*

## Executive summary

- **The best ML model is Linear Regression.** It reaches MAE **41.5**, RMSE **75.3**, R² **0.969**, MAPE **31.73%** and sMAPE **20.65%** on the held-out test set.
- **It beats persistence on absolute error, but the margin is modest.** Against naive persistence (cases at the origin week t: RMSE **83.9**, MAE **43.6**), Linear Regression cuts RMSE by **10.2%** and MAE by **4.7%**, winning **8/17 regions**. It does **not** beat persistence on relative error: sMAPE 20.65% vs 17.10%, MAPE 31.73% vs 22.65%.
- **Alert skill is real but imperfect.** At the pre-specified 1.5× surge threshold the model fires 52 alerts for 31 events: precision **34.6%**, recall **58.1%**, F1 **0.43** against a base rate of **3.6%**. Naive persistence is more precise but far less sensitive at the same threshold (precision 77.8%, recall 22.6%, F1 0.35). At 2.0×, model recall falls to **37.5%**.
- **Weather associations are consistent with dengue ecology but not causal.** Pooled within-region Spearman rho peaks at lag **8 weeks for humidity** (+0.46), **4 weeks for rainfall** (+0.32) and at the **edge of the 12-week window for temperature** (+0.48).
- **The 2026 W1–W4 horizon sits in a falling seasonal phase.** The seasonal index drops from 0.85 in W1 to 0.76 in W4; week 4 is below week 1 in **71%** of region-years.

### Verdict

**Verdict: yes on absolute error, no on relative error.** Linear Regression beats naive persistence on RMSE and MAE, but not on sMAPE or MAPE. It lowers pooled RMSE by 10.2% (83.9 → 75.3 cases) and wins 8 of 17 regions, while persistence remains better on relative error (sMAPE 17.10% vs 20.65%; MAPE 22.65% vs 31.73%) and wins CAR and REGION V and REGION VIII and REGION IX and REGION X and REGION XI and REGION XII and REGION XIII and BARMM. The model has materially better surge recall at 1.5× (58.1% vs 22.6%), at the cost of more false alarms. Extreme (2×) surges are still mostly missed. This is evidence of retrospective skill, **not** proof of prospective operational value; a prospective DOH pilot is the required next step.

## Data and protocol

The panel contains **7,072 weekly region observations** for **17 regions** from 2016-01-04 to 2025-12-22. The 2020–2021 COVID hiatus is absent by construction (the publisher excluded it), and lag features are segmented so they never bridge the gap. The modelling frame has **6,664 rows** and **60 features**; the split is strictly temporal, training through **2024-12-30** and testing from **2025-01-06** to **2025-12-15** (850 forecast origins). Each origin is scored against the following week, so the last outcome is 2025-12-22.

Models compared: Linear Regression (scaled), Random Forest, Gradient Boosting and naive persistence. `naive_last_week` carries forward the observed cases at the forecast origin t. Model selection used the **2023 validation window** (2023-01-02 to 2024-12-30, 1785 rows): per algorithm the lowest 2023 validation RMSE was kept, and the algorithm with the lowest validation RMSE was selected. Linear Regression scored **78.82** validation RMSE. The 2024–2025 test window was reported once and was not used for fitting or selection. All metrics are recomputed from `models/test_predictions.csv` and `data/processed/regional_weekly.csv`.

## 1. Model comparison

Linear Regression has the lowest MAE and RMSE and the highest R² among the ML models. Naive persistence has the lowest relative error: sMAPE 17.10% vs 20.65%, and MAPE 22.65% vs 31.73%. The final column is RMSE improvement over naive.

| Model | MAE | RMSE | R² | MAPE (%) | sMAPE (%) | RMSE vs naive (%) | n |
|---|---|---|---|---|---|---|---|
| Linear Regression | 41.54 | 75.29 | 0.969 | 31.73 | 20.65 | 10.2 | 850 |
| Random Forest | 54.56 | 115.63 | 0.927 | 74.51 | 21.74 | -37.8 | 850 |
| Gradient Boosting | 60.35 | 127.09 | 0.911 | 73.55 | 24.52 | -51.5 | 850 |
| Persistence (last observed week) | 43.57 | 83.88 | 0.961 | 22.65 | 17.10 | 0.0 | 850 |

![Model comparison](figures/model_comparison.png)

**Per-region results.** Linear Regression wins 8/17 regions. Random Forest wins 0 regions, and naive persistence wins 9 regions (CAR, REGION V, REGION VIII, REGION IX, REGION X, REGION XI, REGION XII, REGION XIII, BARMM). Full metrics are in [tables/per_region_rmse.csv](tables/per_region_rmse.csv).

| Region | Mean cases | LR RMSE | RF RMSE | GB RMSE | Naive RMSE | Winner | Best vs naive (%) |
|---|---|---|---|---|---|---|---|
| REGION I | 281.9 | 42.4 | 56.9 | 57.1 | 54.6 | Linear Regression | 22.4 |
| REGION II | 228.6 | 43.2 | 62.0 | 67.4 | 46.9 | Linear Regression | 7.9 |
| CAR | 161.7 | 36.3 | 51.2 | 52.4 | 33.0 | Persistence (last observed week) | 0.0 |
| REGION III | 1374.5 | 196.2 | 324.9 | 356.5 | 229.4 | Linear Regression | 14.5 |
| NCR | 771.4 | 163.9 | 259.7 | 282.0 | 174.1 | Linear Regression | 5.8 |
| REGION IV-A | 880.1 | 117.0 | 167.0 | 192.1 | 137.8 | Linear Regression | 15.1 |
| MIMAROPA | 248.9 | 47.1 | 59.5 | 62.1 | 49.0 | Linear Regression | 3.8 |
| REGION V | 39.8 | 14.4 | 12.9 | 15.2 | 10.5 | Persistence (last observed week) | 0.0 |
| REGION VI | 278.7 | 51.1 | 67.8 | 73.4 | 53.5 | Linear Regression | 4.5 |
| REGION VII | 202.7 | 27.5 | 30.2 | 41.8 | 28.0 | Linear Regression | 2.0 |
| REGION VIII | 59.2 | 23.4 | 24.6 | 26.4 | 17.1 | Persistence (last observed week) | 0.0 |
| REGION IX | 137.9 | 30.2 | 26.3 | 28.7 | 26.0 | Persistence (last observed week) | 0.0 |
| REGION X | 235.6 | 33.0 | 39.9 | 45.8 | 30.2 | Persistence (last observed week) | 0.0 |
| REGION XI | 266.3 | 39.5 | 46.0 | 52.7 | 36.6 | Persistence (last observed week) | 0.0 |
| REGION XII | 220.9 | 39.2 | 41.6 | 44.6 | 38.8 | Persistence (last observed week) | 0.0 |
| REGION XIII | 114.1 | 23.3 | 22.2 | 23.8 | 17.6 | Persistence (last observed week) | 0.0 |
| BARMM | 113.8 | 17.9 | 16.8 | 19.1 | 15.2 | Persistence (last observed week) | 0.0 |

![Per-region RMSE](figures/per_region_rmse.png)

Only Linear Regression beats persistence on pooled RMSE. Random Forest (115.6) and Gradient Boosting (127.1) are both worse than persistence (83.9). The pooled R² is inflated by between-region differences in case levels; it should not be read as 97% of week-to-week variation explained within a region. The per-region table and the within-region calibration in Section 6 are the more honest view. Among the model-based wins, the margin over persistence is narrowest in REGION VII (2.0%); in CAR and REGION V and REGION VIII and REGION IX and REGION X and REGION XI and REGION XII and REGION XIII and BARMM persistence is competitive because the case counts are small and noisy.

## 2. Error diagnostics

Residuals are defined as actual minus predicted for Linear Regression. The distribution is roughly centred but heavy-tailed: mean **-4.51**, SD **75.20**, skew **-0.78**.

| Statistic | Value |
|---|---|
| n | 850 |
| Mean residual (actual - predicted) | -4.51 |
| Residual SD | 75.20 |
| Residual skew | -0.78 |
| P10 residual | -60.84 |
| Median residual | -4.44 |
| P90 residual | 47.89 |
| Mean absolute error | 41.54 |
| Median absolute error | 24.37 |
| P90 absolute error | 85.80 |
| Share \|error\| <= 50 cases (%) | 77.4% |
| Share \|error\| <= 100 cases (%) | 91.5% |

![Residual diagnostics](figures/residuals.png)

**Are small or large regions worse?** Both, in different senses. Absolute error grows with case magnitude: RMSE is **33.6** in the smallest actual-case quintile and **137.3** in the largest, while sMAPE moves the other way (**49.1% → 10.1%**). By region size, small regions have the lowest absolute RMSE (25.3) but the highest relative error (sMAPE 25.6%); large regions have RMSE 119.1 and sMAPE 16.2%. In operational terms, large-region misses dominate the absolute case burden, while small-region forecasts are the least reliable in relative terms.

| Actual quintile | Actual range | n | Mean cases | MAE | RMSE | Bias | sMAPE (%) |
|---|---|---|---|---|---|---|---|
| Q1 (smallest) | 1–72 | 170 | 40.7 | 21.2 | 33.6 | -14.5 | 49.1 |
| Q2 | 72–155 | 170 | 112.5 | 25.5 | 57.4 | -8.8 | 19.8 |
| Q3 | 155–243 | 170 | 199.7 | 27.5 | 35.5 | -8.7 | 13.3 |
| Q4 | 244–394 | 170 | 305.7 | 35.2 | 61.7 | -2.8 | 11.0 |
| Q5 (largest) | 395–2940 | 170 | 993.1 | 98.3 | 137.3 | 12.2 | 10.1 |

| Region size | Regions | n | Mean cases | MAE | RMSE | Bias | sMAPE (%) |
|---|---|---|---|---|---|---|---|
| Small | 6 | 300 | 104.4 | 19.0 | 25.3 | -5.6 | 25.6 |
| Medium | 5 | 250 | 227.3 | 29.7 | 38.7 | -7.2 | 20.0 |
| Large | 6 | 300 | 642.2 | 74.0 | 119.1 | -1.1 | 16.2 |

**Worst 15 region-weeks.** They account for **16.6%** of all absolute error despite being 1.8% of rows. Most are epidemic-wave turning points in large regions (NCR, Region III, Region IV-A, CAR) around mid-2024 and late December 2024, where a one-week lag is enough to miss a sharp rise or fall.

| Region | Forecast origin | Actual | Predicted | Residual | Abs. error | Abs. % error |
|---|---|---|---|---|---|---|
| NCR | 2025-10-27 | 153 | 796 | -643 | 643 | 420.4 |
| REGION III | 2025-12-15 | 375 | 997 | -622 | 622 | 165.9 |
| REGION III | 2025-07-21 | 2737 | 2237 | 500 | 500 | 18.3 |
| REGION III | 2025-12-08 | 989 | 1399 | -410 | 410 | 41.4 |
| NCR | 2025-10-20 | 806 | 1214 | -408 | 408 | 50.6 |
| REGION III | 2025-11-10 | 1631 | 1234 | 397 | 397 | 24.4 |
| NCR | 2025-02-10 | 1698 | 1325 | 373 | 373 | 22.0 |
| REGION III | 2025-11-03 | 1381 | 1039 | 342 | 342 | 24.8 |
| REGION III | 2025-08-25 | 2493 | 2158 | 335 | 335 | 13.4 |
| REGION IV-A | 2025-10-20 | 767 | 1090 | -323 | 323 | 42.1 |
| REGION IV-A | 2025-07-21 | 1330 | 1011 | 319 | 319 | 24.0 |
| REGION IV-A | 2025-10-27 | 450 | 762 | -312 | 312 | 69.3 |
| REGION III | 2025-08-11 | 2512 | 2818 | -306 | 306 | 12.2 |
| REGION IV-A | 2025-09-22 | 1348 | 1068 | 280 | 280 | 20.8 |
| REGION III | 2025-11-24 | 1701 | 1422 | 279 | 279 | 16.4 |

**Autocorrelation.** Lag-1 residual correlation, computed only across consecutive weeks within a region, averages **+0.052** (Fisher-z pooled +0.053; range -0.204 to +0.330; 65% of regions positive). There is no strong positive persistence in the errors, so mistakes do not systematically compound week to week. The largest positive value is REGION V at +0.330. Per-region values are in [tables/residual_autocorrelation.csv](tables/residual_autocorrelation.csv).

## 3. Alert-system backtest

A **surge event** is defined at each forecast origin as actual next-week cases at least **1.5× the trailing 4-week average** (the average of the origin week and the three prior weeks, computed from `regional_weekly.csv`). The **predicted alert** uses the model's one-week-ahead prediction and fires when predicted growth crosses the same multiplicative threshold. This is a deliberately simple, decision-relevant rule; it is not the dashboard risk score. The backtest answers the question: *would the warning have fired?*

| Surge threshold (×) | Events | Base rate (%) | Alerts | TP | FP | FN | Precision (%) | Recall (%) | F1 |
|---|---|---|---|---|---|---|---|---|---|
| 1.25 | 101 | 11.9 | 128 | 70 | 58 | 31 | 54.7 | 69.3 | 0.611 |
| 1.50 | 31 | 3.6 | 52 | 18 | 34 | 13 | 34.6 | 58.1 | 0.434 |
| 2.00 | 8 | 0.9 | 8 | 3 | 5 | 5 | 37.5 | 37.5 | 0.375 |

![Alert confusion](figures/alert_confusion.png)

| Rule at 1.5× | Precision (%) | Recall (%) | F1 |
|---|---|---|---|
| Linear Regression | 34.6 | 58.1 | 0.434 |
| Naive persistence (cases at origin t) | 77.8 | 22.6 | 0.350 |

At the pre-specified **1.5×** threshold, 31 of 850 region-weeks are surge events (base rate **3.6%**). The model fires **52** alerts, of which **18** are true and **34** are false alarms; it misses **13** events. Precision is **34.6%**, recall **58.1%**, F1 **0.43**, a lift of **9.5×** over the base rate. Naive persistence at the same threshold fires **9** alerts, of which **7** are true, and misses **24** of **31** events (precision 77.8%, recall 22.6%, F1 0.35). The model therefore buys a large recall gain (58.1% vs 22.6%) with a precision loss (34.6% vs 77.8%).

Lowering the threshold to **1.25×** raises recall to **69.3%** at precision **54.7%** (F1 **0.61**), but fires 128 alerts. Raising it to **2.0×** is much harder: only 8 events occur, recall is **37.5%**, precision **37.5%**, and F1 **0.38**. Extreme surges remain the weak point.

**Confusion matrix at 1.5×** (rows = actual event, columns = predicted alert):

| Actual \ Predicted | No alert | Alert |
|---|---|---|
| No surge | 785 | 34 |
| Surge | 13 | 18 |

The matrix is also saved as [tables/alert_confusion_1.5x.csv](tables/alert_confusion_1.5x.csv). Per-region alert counts and recalls are in [tables/alert_by_region.csv](tables/alert_by_region.csv). Regions with no 1.5× events during the test window have undefined recall; they are reported rather than silently dropped.

## 4. Weather relationship

For each region and each weather variable, Spearman correlations were computed between weekly cases at week *t* and the weather variable at *t − lag* for lags 0–12 weeks. Shifts are taken within continuous surveillance segments, so no pair crosses the 2020–2021 gap. Region-level correlations are pooled with a Fisher-z transformation (equal weight per region). This is an **ecological association**, not an estimated causal effect.

| Variable | Best lag (weeks) | Pooled rho | CI low (across regions) | CI high (across regions) | Regions with rho > 0 |
|---|---|---|---|---|---|
| Rainfall | 4 | +0.319 | +0.172 | +0.452 | 16 |
| Temperature | 12 | +0.476 | +0.406 | +0.540 | 17 |
| Specific humidity | 8 | +0.456 | +0.337 | +0.561 | 17 |

![Weather cross-correlation](figures/weather_crosscorrelation.png)

**Strongest pooled lags.** Rainfall peaks at lag **4 weeks** (rho +0.319; 16/17 regions positive), humidity at lag **8 weeks** (+0.456; 17/17 positive), and temperature at lag **12 weeks** (+0.476; 17/17 positive). The temperature curve is still rising at the 12-week edge of the search window, so its true maximum may lie beyond the tested range; that is a limitation, not evidence that 12 weeks is biologically special.

The lag shapes are compatible with known dengue ecology — rainfall can create breeding habitat with a delay of several weeks, and humidity affects mosquito survival — but the variables are strongly seasonal and mutually correlated. The correlations therefore mostly establish **shared seasonality**, not independent predictive value.

**Region heterogeneity.** The table reports, for each region, the lag with the largest absolute correlation and its sign. Associations are strongest in CAR and several Luzon regions and weakest in BARMM. 6 of 17 regions have their strongest rainfall association at a long lag with a **negative** sign; those are best interpreted as seasonal aliasing (dry season cases paired with wet season rainfall 12 weeks earlier), not as a protective effect.

| Region | Rain lag | Rain rho | Temp lag | Temp rho | Humidity lag | Humidity rho |
|---|---|---|---|---|---|---|
| REGION I | 5 | +0.775 | 12 | +0.659 | 7 | +0.800 |
| REGION II | 2 | +0.349 | 11 | +0.576 | 8 | +0.554 |
| CAR | 3 | +0.583 | 9 | +0.740 | 6 | +0.720 |
| REGION III | 6 | +0.718 | 12 | +0.590 | 9 | +0.734 |
| NCR | 8 | +0.680 | 12 | +0.441 | 10 | +0.710 |
| REGION IV-A | 5 | +0.520 | 12 | +0.681 | 9 | +0.686 |
| MIMAROPA | 2 | +0.404 | 11 | +0.527 | 6 | +0.480 |
| REGION V | 12 | -0.156 | 12 | +0.410 | 8 | +0.335 |
| REGION VI | 0 | +0.312 | 12 | +0.521 | 6 | +0.353 |
| REGION VII | 5 | +0.208 | 12 | +0.406 | 10 | +0.356 |
| REGION VIII | 12 | -0.383 | 12 | +0.363 | 8 | +0.181 |
| REGION IX | 12 | -0.243 | 9 | +0.268 | 5 | +0.215 |
| REGION X | 12 | -0.234 | 11 | +0.443 | 7 | +0.206 |
| REGION XI | 12 | -0.142 | 11 | +0.288 | 7 | +0.429 |
| REGION XII | 12 | -0.165 | 12 | +0.364 | 5 | +0.242 |
| REGION XIII | 5 | +0.166 | 11 | +0.414 | 10 | +0.220 |
| BARMM | 2 | +0.186 | 11 | +0.318 | 7 | +0.306 |

## 5. Seasonality

Across 2016–2025 the average region-week has **307 cases**. Cases peak in ISO week **32** (mean 633, median 419) and reach their trough in week **15** (mean 127). The five highest weeks are W32 (633), W33 (628), W31 (622), W34 (583), W30 (570); the five lowest are W15 (127), W17 (127), W16 (128), W13 (131), W14 (132).

![Seasonal pattern](figures/seasonal_pattern.png)

| ISO week | Mean cases | Median cases | Seasonal index | Note |
|---|---|---|---|---|
| 1 | 262.0 | 170.0 | 0.852 | Horizon W1 |
| 2 | 257.5 | 163.5 | 0.838 | Horizon W2 |
| 3 | 241.6 | 153.5 | 0.786 | Horizon W3 |
| 4 | 234.8 | 138.5 | 0.764 | Horizon W4 |
| 15 | 126.8 | 96.5 | 0.412 | Trough |
| 30 | 570.2 | 391.5 | 1.855 | Rising |
| 31 | 621.8 | 396.0 | 2.023 | Rising |
| 32 | 632.8 | 419.0 | 2.058 | Peak |
| 33 | 627.8 | 366.0 | 2.042 | Falling |
| 34 | 582.6 | 341.5 | 1.895 | Falling |
| 52 | 213.6 | 114.0 | 0.695 | Year end |

**Horizon phase.** The latest observation is 2025-12-22 (2025-W52); horizons 1–4 therefore target **2026 W1, W2, W3, W4**. The seasonal index is 0.85 in W1 and 0.76 in W4, a change of **-10.4%** — a **falling** phase. Week 4 is below week 1 in **71%** of the 136 region-years (median W4/W1 ratio 0.82). The horizon is below the annual average level, so the seasonal baseline argues against widespread explosive growth in early 2026 — but seasonality explains levels, not outbreak turning points.

One reporting caution: mean cases in week 52 are lower than in week 1, and the week 51–52 dip is consistent with holiday reporting delays. The week 1–4 comparison is therefore more reliable than the week 52–1 step for judging the phase.

## 6. Calibration

Test predictions were ranked and split into ten equal-count deciles. Mean predicted and mean actual cases track closely across the full range (D1 31 → D10 1425 predicted). The pooled calibration slope is **1.009** with intercept **-7.41** and R² **0.969**; the within-region slope is **1.004** (R² 0.917).

![Calibration](figures/calibration.png)

| Predicted decile | n | Mean predicted | Mean actual | Actual / predicted | Difference |
|---|---|---|---|---|---|
| D1 | 85 | 30.8 | 34.3 | 1.112 | +3.5 |
| D2 | 85 | 66.2 | 58.9 | 0.889 | -7.3 |
| D3 | 85 | 100.5 | 96.7 | 0.962 | -3.8 |
| D4 | 85 | 139.1 | 129.4 | 0.930 | -9.7 |
| D5 | 85 | 186.8 | 182.7 | 0.978 | -4.1 |
| D6 | 85 | 227.1 | 219.9 | 0.968 | -7.2 |
| D7 | 85 | 274.9 | 270.8 | 0.985 | -4.1 |
| D8 | 85 | 341.4 | 333.4 | 0.977 | -8.0 |
| D9 | 85 | 556.8 | 539.9 | 0.970 | -16.9 |
| D10 | 85 | 1425.0 | 1437.6 | 1.009 | +12.6 |

| Scope | Slope | Intercept | R² | Mean actual / mean predicted |
|---|---|---|---|---|
| Pooled (all region-weeks) | 1.009 | -7.41 | 0.969 | 0.987 |
| Within region (centred) | 1.004 | 0.00 | 0.917 | — |

The within-region ratio is undefined (shown as —) because centring makes both means zero; the within-region slope and R² are the meaningful statistics in that row.

Calibration is good in the aggregate: the mean actual/predicted ratio is **0.987**, so the model is neither systematically high nor low. It is **not sharp**: residual SD is 75.2 cases, the 90th percentile absolute error is 85.8, and errors are heteroscedastic. Calibration answers 'are the predictions centered correctly?', not 'are they precise enough to act on?'.

## 7. Limitations

- **2020–2021 surveillance gap.** The publisher excluded 104 weeks. The model never sees the COVID disruption, and seasonality is estimated from eight years rather than ten. Lag features are segmented so no lag crosses the gap, but any long-run immunity or reporting-system change during 2020–2021 is unobserved.
- **Weather persistence in forecasts.** The multi-week forecaster holds rainfall, temperature and humidity at their last observed values. Multi-week forecast error therefore includes unknown weather; this evaluation only covers one-week-ahead predictions, where the latest weather is known. It does not validate weeks 2–4.
- **Surveillance reporting artifacts.** All rows carry `flag_dekadal_approx = 1` (weekly cases approximated from dekadal reports), and only a handful carry plausibility flags. Holiday weeks (especially 51–52) show reporting dips; late-year 2025 totals may be revised. These artifacts can masquerade as epidemiological turning points. Both the model features and the persistence baseline use the same finalised panel; real-time reporting delays are not simulated.
- **Correlation is not causation.** Weather coefficients are ecological associations confounded by season, region and reporting. Thirteen lags × 17 regions create many comparisons, and autocorrelated weekly series make naive confidence intervals too narrow. No weather effect should be read causally from this analysis.
- **Single retrospective test window.** 2024–2025 contains one very large epidemic year (2024) and a lower 2025. Performance may not transfer to a different outbreak composition, serotype mix, or reporting regime; the test window is only one draw.
- **Selection uses one validation year.** Model choice is based on 2023 validation RMSE, not the test window, but 2023 is a single year and hyperparameter selection can still overfit it. The 2024–2025 test result is one draw from a changing epidemic process.
- **Pooled model, heterogeneous regions.** One global model shares slopes across 17 regions, with region-specific intercepts only. Small regions have weak signal (in Region V, persistence wins) while large regions dominate pooled metrics.
- **Alert thresholds are not cost-optimised.** Precision/recall are reported at three fixed multipliers; no intervention cost, false-alarm cost, or lead-time requirement is specified. The 'best' threshold is a policy choice, not a statistical one.
- **No prospective validation.** Every number here is retrospective. A model that looks good on 2024–2025 can still fail when its forecast is made before the outcome exists.

## 8. Recommended next steps

1. **Run a prospective pilot with DOH.** Issue weekly forecasts before outcomes are observed, pre-register the alert threshold, and score precision/recall and lead time over at least one full dengue season. This is the only way to convert retrospective skill into operational evidence.
2. **Build region-specific or hierarchical models.** A negative-binomial mixed model or region-level gradient boosting with partial pooling would let small regions borrow strength while allowing large regions their own dynamics. Report per-region skill, not only pooled metrics.
3. **Calibrate outbreak thresholds, not just case counts.** Choose alert thresholds per region and season using cost-weighted precision/recall (or an ROC/PR curve), and explicitly target the 2× surges that the current model misses. Consider a two-tier system: a sensitive watch alert plus a specific emergency alert.
4. **Replace persisted weather with forecast weather.** Ingest numerical weather prediction rainfall/temperature/humidity for weeks 1–4 and validate whether weather improves multi-week skill beyond persistence. Until then, do not claim weather-driven forecast value at horizons 2–4.
5. **Add epidemic-turning-point features.** The worst errors are sharp rises and falls. Lagged acceleration, changepoint indicators, neighbouring-region case trends, and spike-aware loss functions may help more than another year of the same features.
6. **Quantify surveillance artifacts and nowcast reporting delays.** Estimate weekday/holiday reporting factors and revise recent weeks as data mature. A small nowcasting layer could remove a substantial share of the week 51–52 and year-end error.
7. **Test season-adjusted weather effects.** Re-estimate the weather associations after removing region-specific ISO-week means, and extend lags beyond 12 weeks. This would separate shared seasonality from independent meteorological signal and clarify whether weather adds value on top of case history.

## Reproducibility

```bash
python3 -m src.evaluate
```

The command reads `models\test_predictions.csv`, `models\metrics.json` and `data\processed\regional_weekly.csv`, then writes the report, 7 figures and 16 CSV tables. It is deterministic and takes a few seconds.

### Data tables

Every number in the report has a CSV source: [model comparison](tables/model_comparison.csv), [per-region RMSE](tables/per_region_rmse.csv), [residual summary](tables/residual_summary.csv), [error by actual quintile](tables/error_by_actual_quintile.csv), [error by region size](tables/error_by_region_size.csv), [worst region-weeks](tables/worst_region_weeks.csv), [residual autocorrelation](tables/residual_autocorrelation.csv), [alert performance](tables/alert_performance.csv), [alert by region](tables/alert_by_region.csv), [alert confusion](tables/alert_confusion_1.5x.csv), [pooled weather correlations](tables/weather_correlations_pooled.csv), [weather best lag by region](tables/weather_best_lag_by_region.csv), [seasonality by week](tables/seasonality_by_week.csv), [seasonality horizon](tables/seasonality_horizon.csv), [calibration deciles](tables/calibration_deciles.csv), and [calibration summary](tables/calibration_summary.csv).

Artifact fingerprints (SHA-256, first 16 hex characters):

- `metrics.json`: `64b4405af4f0bbbb`
- `test_predictions.csv`: `30bdc1b0ac38f119`
- `regional_weekly.csv`: `82c7ba4a6bbdf096`

*Generated by `src/evaluate.py` with matplotlib Agg, dpi 160. Metric definitions match `src/train.py` (sMAPE denominator clipped at 1e-6).*
