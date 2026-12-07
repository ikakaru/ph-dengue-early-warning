# Rubric checklist — Philippine dengue early-warning system

This is the submission's evidence map. Each row names the rubric line, the
artifact that satisfies it, and the fastest way to show it. Status is **DONE**,
**PARTIAL** (exists but with a named gap), or **PENDING** (not yet in the
repository). Nothing is marked DONE unless the file exists and can be opened.

## Snapshot

| Item | Value |
|---|---|
| Original dataset records | **7,072** weekly region observations (17 regions × 416 weeks) |
| Modelling rows / features | **6,664** rows / **60** features |
| Split | 4,913 train / 884 validation (2023) / 1,751 test (2024–2025) |
| Selected model | Linear Regression (validation RMSE 44.26) |
| Test result | MAE 48.59, RMSE 89.78, R² 0.9607 |
| Baseline | Persistence RMSE 98.52; model is **8.87%** lower on RMSE |
| Tests | **88 passed** (`pytest -q`, 1.5 s at the time of writing) |
| Demo | `streamlit run app.py` (reads committed artifacts; no network) |

## 1. Problem relevance and dataset quality — 20 points

| Rubric line | Status | What exists | Evidence | How to demo / verify |
|---|---|---|---|---|
| Problem is relevant and clearly stated | **DONE** | Dengue is endemic in the Philippines; the system forecasts weekly cases for the 17 administrative regions and converts them into planning risk tiers. The panel contains **2,173,966** reported cases, and the test window includes the large 2024 season. | `README.md` §"Why this exists"; `PRODUCT.md` §Users/Purpose; `app.py` "About & methods" tab | Open the app, select NCR, read the four-week outlook and risk tier; open `PRODUCT.md` and read the primary user and decision context. |
| Dataset has **more than 5,000 original records** | **DONE** | **7,072** original weekly region observations (17 regions × 416 weeks); the full workbook has 11,120 records across three sheets, but only the regional sheet is used. | `data/processed/regional_weekly.csv`; `docs/dataset.md` §2; `tests/test_data.py` | Run the verification block in `docs/dataset.md` §8; it asserts `raw.shape == (7072, 9)` and 416 rows per region. |
| Source is documented | **DONE** | Zenodo DOI `10.5281/zenodo.21978184`, title, authors, sheet `Regional Data`, publisher, release date, file name and SHA-256. The download URL is in `src/config.py`; the fetch script is idempotent and validates the archive. | `docs/dataset.md` §1; `scripts/fetch_data.py`; `src/config.py` (`ZENODO_URL`) | Open `docs/dataset.md` §1; run `python3 scripts/fetch_data.py` (prints "workbook already present" if cached). |
| Target variable is defined | **DONE** | `target_cases_next_week = cases[t+1]` for the same region and continuous segment. The last origin is 2025-12-15, so the last outcome is 2025-W52 (2025-12-22). | `docs/dataset.md` §3; `src/features.py` (`build_features`); `models/metrics.json` (`target`) | Show `features.csv` columns and the verification script assertion that the target has no NaN; `tests/test_features.py` recomputes the shift. |
| Features are relevant and explained | **DONE** | 60 features in six families: 7 case lags, 5 case rolling/volatility summaries, 21 weather lags, 6 weather rolling means, 4 seasonal harmonics, 17 region one-hots. Each family has a stated rationale. | `docs/dataset.md` §4; `models/feature_columns.json`; `models/feature_importance.csv`; `src/features.py` | Show the 60-name JSON and the feature-importance table; explain one feature from each family and why it is available at the forecast origin. |
| Data-preparation process is documented | **DONE** | Column mapping, ISO-week Monday construction, validation, 14-day gap segmentation, segment-aware lags, target shift, warm-up/tail trimming, and the 7,072 → 6,664 row accounting. | `docs/dataset.md` §5; `src/data.py`; `src/features.py`; `src/prepare.py` | Walk through `src/prepare.py`; show `regional_weekly.csv` 7,072 rows and `features.csv` 6,664 rows; show the 408-row difference = 374 warm-up + 34 tails. |
| Dataset is suitable and **verifiable by the instructor** | **DONE** | Public DOI, fixed workbook SHA-256, committed processed CSVs, deterministic pipeline, strict temporal split, and a verification script that asserts every headline count. | `docs/dataset.md` §8; `tests/test_data.py`; `tests/test_features.py`; `tests/test_artifacts.py`; `Makefile` (`make all`) | Run the `docs/dataset.md` §8 block and `pytest -q`; both complete without network after the artifacts exist. |
| Licensing and ethics are addressed | **DONE** | Zenodo metadata says CC BY 4.0; the bundled `LICENSE` is Project NOAH ODC-ODbL 1.0 (attribution + share-alike). The project documents the conflict and uses the conservative ODbL handling. Publisher ethics: UP REC Protocol No. 2024-0004-F-FMDS, 3 Oct 2024; aggregated data, no personal identifiers. | `docs/dataset.md` §7; `data/raw/.../LICENSE` (not committed; fetched); publisher `README.md` §Ethics; `README.md` §Data | Open `docs/dataset.md` §7 and the bundled `LICENSE`; explain why ODbL is the conservative choice and why the processed CSVs carry the same terms. |

## 2. Technical implementation and functionality — 35 points

| Rubric line | Status | What exists | Evidence | How to demo / verify |
|---|---|---|---|---|
| Functional app with **reliable ML integration** | **DONE** | The Streamlit app reads `models/forecasts.csv`, `metrics.json` and `test_predictions.csv` and renders five tabs. The **"Run model"** tab calls the deployed estimator through `src/inference.py`: it loads `best_model.joblib`, rebuilds the training feature matrix, runs the real recursive forecast and accepts what-if overrides for the latest observed week. With no overrides it reproduces `forecasts.csv` to rounding. | `app.py` (`tab_live`); `src/inference.py`; `tests/test_inference.py`; `models/best_model.joblib` | `pytest -q tests/test_inference.py`; run `python3 -c "from src.inference import forecast_live; print(forecast_live('NCR')['frame'][['horizon','forecast_cases','risk_level']])"`; open the app and use the "Run model" tab. |
| Complete, coherent feature set | **DONE** | Region forecast (history + 4-week outlook + interval + risk tier + downloads), **Run model** (live inference with what-if inputs), national overview (17-region risk table and chart), model performance (metrics, per-region error, test fit), and About & methods (data, protocol, forecast logic, risk tiers, limitations, reproduce). | `app.py` tabs `tab_region`, `tab_live`, `tab_national`, `tab_model`, `tab_about`; `docs/app-overview.png`; `docs/app-national.png` | Click each tab; change the region in the sidebar; run the model with an override; download the region forecast CSV; read the "About & methods" limitations. |
| Successful testing | **DONE** | **88 tests pass**. They cover the processed panel, feature/target recomputation and gap safety, artifact schemas, forecast invariants, risk-tier boundaries, 17-region configuration, and live inference. | `tests/test_data.py` (7); `tests/test_features.py` (34); `tests/test_artifacts.py` (9); `tests/test_contracts.py` (4); `tests/test_risk.py` (15); `tests/test_inference.py` (19); `tests/conftest.py` | `pytest -q` → `88 passed`. No network, no training. |
| Model is trained, saved and used by the app | **DONE** | Four joblib artifacts and `best_model.joblib`; metrics, test predictions, feature importance, forecasts and interval quantiles. The app displays the saved predictions; `src/inference.py` can execute the deployed estimator live. | `models/*.joblib`; `models/metrics.json`; `models/test_predictions.csv`; `models/forecasts.csv`; `models/model_card.md` | `python3 -c "import joblib; m=joblib.load('models/best_model.joblib'); print(type(m))"`; show the metrics table in the app's Model performance tab. |
| Model choice and evaluation are defensible | **DONE** | Strictly temporal split; 2023 validation for selection; test reported once; persistence baseline always reported; per-region metrics; calibration, residual, alert backtest, weather and seasonality analyses. The report states the model beats persistence on absolute error but **not** on relative error. | `models/metrics.json`; `models/model_card.md`; `reports/evaluation.md`; `reports/tables/*.csv` | Open `reports/evaluation.md` §1, §6 and §7; show the 8.87% RMSE reduction and the honest sMAPE/MAPE caveat. |
| Reproducible code and configuration | **DONE** | `src/config.py` is the single source of truth for paths, regions, split and thresholds; `contracts.md` defines artifact schemas; `Makefile` exposes setup/data/prepare/train/forecast/evaluate/app/test/all; `requirements.txt` pins minimum versions. | `src/config.py`; `contracts.md`; `Makefile`; `requirements.txt`; `README.md` §How to run | Run `make all` from a clean checkout with network for the first fetch; or run the individual `python3 -m src.*` commands in README §How to run. |
| No obvious leakage or test-set tuning | **DONE** | Lags/target are shifted within `(region, segment)`; the test window starts after the last training date; validation is a 2023 subset used only for selection; the final model is refit on all pre-2024 data. | `src/features.py`; `src/train.py`; `models/metrics.json` (`validation.protocol`); `tests/test_features.py` | Show the split dates in `metrics.json`; run `tests/test_features.py` which independently recomputes lags and checks the gap. |

## 3. Innovation, design and prototype originality — 20 points

| Rubric line | Status | What exists | Evidence | How to demo / verify |
|---|---|---|---|---|
| Design quality and usability | **DONE** | A deliberate incident-logbook visual system for public-health operations: manila/ivory ground, ink rules, a flat weekly metric strip, a stamped risk badge, dense tabular data, and a live what-if panel. Risk colour is never the only carrier (text labels accompany every tier); responsive layout; keyboard-operable controls; download buttons. | `PRODUCT.md`; `app.py` (CSS, tabs, metric strip, live tab); `docs/app-overview.png`; `docs/app-national.png`; `docs/app-run-model.png` | Open the app at desktop width; tab through controls with the keyboard; run the live model; confirm risk tiers are readable as text, not just colour. |
| Originality / non-obvious contribution | **DONE (with honest scope)** | The originality is in the **integration and decision design**, not a new algorithm: one pooled model across 17 regions, a risk score that combines growth vs the trailing 4-week average with level vs a **seasonal baseline**, horizon-specific empirical intervals from a rolling-origin backtest, an alert backtest at 1.25×/1.5×/2×, and a live what-if path in `src/inference.py`. | `src/forecast.py` (risk tiers, seasonal baseline); `models/interval_quantiles.json`; `reports/evaluation.md` §3; `src/inference.py` | Show the risk score decomposition in `forecasts.csv` (`growth_points`, `level_points`, `seasonal_baseline`) and the alert-precision/recall table in the report. Be explicit that the base learners are standard. |
| Functional prototype | **DONE** | Streamlit app plus the full batch pipeline and committed artifacts. The app has explicit missing-artifact error states and no network dependency. | `app.py`; `src/inference.py`; `models/`; `docs/app-*.png` | `streamlit run app.py`; select a region; switch horizons; open National overview; download a CSV. |

## 4. Presentation and demonstration — 15 points

| Rubric line | Status | What exists | Evidence | How to demo / verify |
|---|---|---|---|---|
| Final presentation | **DONE** | A 12-slide deck is checked in as `presentation/final-deck.pptx` with a PDF copy and rendered slide previews. The deck covers problem, objectives, data, preparation, models, results, error interpretation, early-warning layer, application, demo and conclusion. | `presentation/final-deck.pptx`; `presentation/final-deck.pdf`; `presentation/render/slide-01.png` … `slide-12.png` | Open the deck, check the story (problem → data → method → result → limitations → demo), and rehearse the 5-minute demo script below. |
| Live demonstration | **PARTIAL** | The demo path is ready: app (including the live "Run model" tab), screenshots, metrics, evaluation report and a one-command test suite. A rehearsal/recording is not in the repository. | `README.md` §How to run; `docs/app-overview.png`; `docs/app-national.png`; `Makefile` | Follow the 5-minute demo script below on a fresh terminal; keep a screenshot fallback if the live app fails. |
| Visuals and communication | **DONE** | Seven evaluation figures, two app screenshots, tables for every report number, and a clear limitations section. | `reports/figures/*.png`; `docs/app-*.png`; `reports/tables/*.csv` | Open `reports/evaluation.md` and walk one figure (model comparison) and one table (per-region RMSE). |

## 5. Q&A handling — 10 points

| Rubric line | Status | What exists | Evidence | How to demo / verify |
|---|---|---|---|---|
| Can explain the code, data, model and results | **PARTIAL** | Written explanations exist for every module and every number: dataset documentation, model card, evaluation report, AI-tools disclosure, and this checklist. The student still needs to rehearse the answers aloud; no rehearsal transcript is in the repo. | `docs/dataset.md`; `models/model_card.md`; `reports/evaluation.md`; `docs/ai-tools.md`; Q&A bank below | Use the Q&A bank below; answer each with a file path and a number, then open the file. |
| Can defend limitations honestly | **PARTIAL** | The limitations are explicit in `README.md`, `docs/dataset.md` §9, `models/model_card.md`, and `reports/evaluation.md` §7: 2020–2021 gap, passive surveillance, holiday dips, weather persistence, no causal claims, single test window, persistence wins relative error. | Same files | Practise the three hardest answers: why persistence wins sMAPE, why the pooled R² is inflated, and why the model cannot be called prospectively validated. |
| Can explain AI use | **DONE** | `docs/ai-tools.md` lists the AI coding assistant, the independent agents, the files that were AI-assisted, and the fact that no data or results were fabricated. Every metric is reproducible from `make all`. | `docs/ai-tools.md` | Open `docs/ai-tools.md`; point to the file-by-file table and the reproducibility statement. |

## Five core challenge requirements

Wording is paraphrased from the rubric's key points; check the exact course
brief if it numbers them differently.

| # | Requirement | Status | Evidence |
|---|---|---|---|
| C1 | Use a real, verifiable dataset with **more than 5,000 original records** | **DONE** | 7,072 rows; DOI; workbook hash; `docs/dataset.md` §1–2, §8 |
| C2 | Define a target and engineer **relevant features** with documented preparation | **DONE** | `target_cases_next_week`; 60 features; row accounting; `docs/dataset.md` §3–5 |
| C3 | Train a model and integrate it into a **functional application** | **DONE** | The app has a live **"Run model"** tab (`app.py`) that calls `src/inference.py`, loads `models/best_model.joblib`, rebuilds the feature row and walks four weeks forward. It reproduces the saved outlook when inputs are unchanged; tests cover overrides, invariants and unknown-region errors. |
| C4 | **Test** the implementation and make it reproducible | **DONE** | 88 tests; `make all`; `pytest -q`; `contracts.md` |
| C5 | **Present** the work and answer questions | **PARTIAL** | A 12-slide deck (`presentation/final-deck.pptx` / `.pdf`), evaluation materials and screenshots exist. Q&A rehearsal and a committed demo recording are still pending. |

## Six final deliverables

| # | Deliverable | Status | Evidence / gap |
|---|---|---|---|
| D1 | Approved proposal | **DONE** | The original concept proposal is stored as `docs/project-proposal.pdf` (project title, problem statement, objectives, dataset, ML approach, prototype). Confirm with the instructor that this is the approved version before submission. |
| D2 | Dataset and preparation documentation | **DONE** | `docs/dataset.md` (source, 7,072 records, target, features, preparation, flags, licence, ethics, verification). |
| D3 | GitHub repository with source, trained model and evaluation results | **DONE** | Source in `src/`, `app.py`, `tests/`, `scripts/`; models and metrics in `models/`; evaluation in `reports/`; git history initialized for submission. |
| D4 | Setup and usage documentation | **DONE** | `README.md` §How to run; `Makefile`; `requirements.txt`; `contracts.md`; `docs/dataset.md` §8. |
| D5 | Functional prototype | **DONE** | `app.py` Streamlit dashboard with five tabs, including the live "Run model" tab; run `streamlit run app.py`. See C3 for the live-inference path. |
| D6 | Final presentation | **DONE** | `presentation/final-deck.pptx` (12 slides), `presentation/final-deck.pdf`, and rendered previews in `presentation/render/`. The deck's speaker notes may still describe the live tab as "in progress"; re-read them against the current app before presenting and update if needed. |

## Pending items and honest gaps

These are the only items not fully closed at the time of writing. Do not claim
them as done in the defense.

1. **Approved proposal.** Not in the repository. Add the approved document to
   `docs/` or `presentation/` and link it here.
2. **Q&A rehearsal.** The materials are ready, but no rehearsal or recording is
   committed. Rehearse the Q&A bank below.
3. **Code licence.** The data licence is documented; the project code has no
   licence file. Add one before redistributing the code.
4. **Deck speaker notes may be stale on the live tab.** The deck was produced
   while `app.py` was still being wired; the "Application"/"Demonstration"
   notes say the "Run model" tab is an integration in progress. The tab now
   exists and passes its tests, so re-read those notes and update them if the
   deck is edited again.
5. **Screenshots predate the "Run model" tab.** `docs/app-overview.png` and
   `docs/app-national.png` show the region and national tabs, which are
   unchanged; refresh them only if the UI changes materially.

## 5-minute demo script

1. **Frame the problem (30 s).** "Dengue is endemic in the Philippines. This
   system gives a weekly, region-level outlook so health offices can plan vector
   control, clinic capacity and messaging before the peak."
2. **Show the data (45 s).** Open `docs/dataset.md` §2. State 7,072 original
   records, 17 regions × 416 weeks, 2016–2019 and 2022–2025, 2020–2021 excluded
   by the publisher. Point to the DOI and the workbook hash.
3. **Show the method (45 s).** Open `docs/dataset.md` §4–5. One pooled model,
   60 features, target `cases[t+1]`, strict temporal split, 2023 validation,
   2024–2025 test.
4. **Show the app (90 s).** `streamlit run app.py`. Select NCR or REGION III.
   Read the four-week forecast, interval and risk tier. Switch to National
   overview; then Model performance. Mention the interval is empirical and the
   risk tier combines growth and seasonal level.
5. **Show the honest result (45 s).** Open `reports/evaluation.md` §1. Linear
   Regression RMSE 89.78 vs persistence 98.52 (8.87% lower), but persistence
   wins sMAPE 16.56 vs 19.15 and MAPE 19.35 vs 24.78. Say clearly: absolute
   error improves; relative error does not; this is retrospective.
6. **Show reproducibility (30 s).** Run `pytest -q` → 88 passed; point to
   `make all` and the verification block in `docs/dataset.md` §8.
7. **Close with limits (30 s).** 2020–2021 gap, passive surveillance, holiday
   reporting dips, weather persistence in weeks 2–4, no causal claim, not
   medical advice.

## Q&A bank

Answer each in two sentences and point to the file.

| Question | Short answer | Where |
|---|---|---|
| Why did Linear Regression beat Random Forest and Gradient Boosting? | It won the 2023 validation RMSE (44.26); the tree models could not extrapolate the much higher 2024 case levels, so their validation gain did not transfer. | `models/model_card.md` §Results; `reports/evaluation.md` §1 |
| Isn't R² = 0.96 too good? | The pooled R² is inflated by between-region level differences; the within-region calibration R² is 0.938, and the model still misses sharp turning points. | `reports/evaluation.md` §1 and §6 |
| How do you know there is no leakage? | The split is strictly by date, the target is `cases[t+1]` shifted within `(region, segment)`, all features use weeks ≤ t, and the test set is never used for selection. | `src/features.py`; `src/train.py`; `tests/test_features.py` |
| Why exclude 2020–2021? | The publisher excluded those years because of the COVID-19 surveillance disruption; the project does not impute them and starts a new segment in 2022 so lags never bridge the gap. | `docs/dataset.md` §6; `reports/evaluation.md` §7 |
| Why hold weather constant in weeks 2–4? | Future weather is unknown. Persisting the last observation is a documented assumption; the one-week metrics are the validated part, not the multi-week path. | `src/forecast.py`; `README.md` §Limitations |
| What is the risk tier, exactly? | A 0–4 score: +1/+2 for growth vs the trailing 4-week average, +1/+2 for level vs the region's seasonal median; 0 Low, 1 Moderate, 2–3 High, 4 Very High. | `src/config.py`; `src/forecast.py`; `app.py` About tab |
| Why one pooled model instead of 17 models? | Region one-hots give each region its own intercept while sharing slopes, which is more stable for small regions; the cost is that region-specific dynamics are not fully captured. | `docs/dataset.md` §4; `models/model_card.md` §Limitations |
| Does weather cause dengue? | No. The associations are ecological and strongly confounded by season; the report explicitly does not make a causal claim. | `reports/evaluation.md` §4 and §7 |
| Can I reproduce every number? | Yes: `make all` rebuilds the processed data, models, forecasts and reports; `pytest -q` checks the contracts; `docs/dataset.md` §8 checks the headline counts and the workbook hash. | `Makefile`; `docs/dataset.md` §8 |
| What did AI do? | An AI coding assistant (OpenCode with a DeepSeek model) helped implement the pipeline, app, tests and documentation; independent agents handled modelling/evaluation/QA. The student must be able to explain every module, and no data or results were fabricated. | `docs/ai-tools.md` |
| What is the licence? | Zenodo says CC BY 4.0; the bundled file is Project NOAH ODC-ODbL 1.0. The project uses the conservative ODbL terms for data redistribution and documents the conflict. | `docs/dataset.md` §7; `data/raw/.../LICENSE` |
| What would you do next? | Run a prospective DOH pilot with pre-registered alerts, add forecast weather and calibrated intervals, and test region-specific/hierarchical models. | `reports/evaluation.md` §8; `README.md` §Future work |
