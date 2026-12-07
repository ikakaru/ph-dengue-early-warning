# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Primary: LGU and regional health-office staff (dengue coordinators, surveillance
officers, health education teams) preparing a weekly dengue briefing. They are
in a browser on a laptop, often between meetings, and need to decide where to
send vector-control effort, clinic capacity, and community messaging this week.
Secondary: community health organisations, researchers, and students who need
the same forecast with enough method detail to trust or audit it.

## Product Purpose

Turn the latest Philippine dengue surveillance and weather data into a clear
weekly regional outlook: are cases rising, where, by how much, and how sure are
we? Success means a health officer can reach an actionable regional judgement
in under a minute and explain it to colleagues without opening the model code.

## Positioning

A single pooled model trained on 17 Philippine regions, current DOH
surveillance, and local weather — with an explicit persistence baseline,
per-region error reporting, and empirical forecast intervals. It is a planning
signal for LGUs, not a black-box case prediction or a clinical tool.

## Operating Context

- Used in weekly LGU/regional epidemiology meetings and community planning.
- Data refresh is batch: surveillance and weather artifacts are regenerated,
  then the dashboard reads them. There is no live feed.
- Decisions are comparative and local: this region vs its own recent weeks and
  seasonal baseline, and vs other regions for resource allocation.
- Outputs are discussed aloud, sometimes printed or screenshotted into a
  briefing. Numbers must be legible without hover.
- No patient-level or personally identifiable data is shown.

## Capabilities and Constraints

- 17 administrative regions, weekly ISO weeks, 2016–2019 and 2022–2025.
- One-week-ahead model (Linear Regression) with a 4-week recursive forecast.
- Empirical 80% intervals, Low/Moderate/High/Very High risk tiers.
- Model comparison, per-region error, alert backtest, and evaluation report.
- Streamlit single-page app reading `data/processed/regional_weekly.csv`,
  `models/forecasts.csv`, `models/metrics.json`, `models/test_predictions.csv`.
- English UI. No authentication. Not medical advice.
- Forecast weather is persisted from the last observation for weeks 2–4.

## Evidence on Hand

- `data/processed/regional_weekly.csv`: 7,072 region-weeks, 17 regions.
- `models/metrics.json`: 2024–25 test metrics, 1,751 observations.
- `models/forecasts.csv`: 68 rows, 17 regions x 4 horizons.
- `models/test_predictions.csv`, `models/interval_quantiles.json`.
- `reports/evaluation.md` plus 7 figures and 16 tables.
- `docs/app-overview.png`, `docs/app-national.png` (current UI captures).

## Product Principles

1. **Local decision first.** Lead with "is my region rising", not the model.
2. **Uncertainty is part of the answer.** Never show a point forecast without
   its interval and its recent baseline.
3. **Earned trust, stated limits.** Show validation and known failure modes
   without turning the first screen into a methods paper.
4. **Public-health vocabulary.** Use terms health officers already use; avoid
   ML jargon in the primary path.
5. **Quiet precision.** This is a working instrument, not a showcase; density
   and legibility beat decoration.

## Accessibility & Inclusion

WCAG 2.2 AA: body text and data at >=4.5:1 contrast, risk colour never the
only carrier of meaning, keyboard-reachable controls, readable at 100% zoom on
a 1366px laptop, and usable on a phone for a quick check.
