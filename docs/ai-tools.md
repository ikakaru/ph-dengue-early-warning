# AI tools used — disclosure

This project was built with AI coding assistants. This page records what they
did, what they did not do, and how every claim can be checked. It is written to
be read alongside `docs/rubric-checklist.md` and `models/model_card.md`.

## Summary

| Tool | Role |
|---|---|
| **OpenCode** (AI coding-agent harness) running a **DeepSeek** model | Primary coding assistant: implementation of the data pipeline, models, forecasting, evaluation, Streamlit app, tests, and documentation drafts. |
| Independent agent sessions coordinated by the same harness (modelling, evaluation, app/design, QA, presentation, submission documentation) | Parallel workstreams that wrote and reviewed specific modules and artifacts; their output was reviewed and integrated. |
| **Git** | Version control only; no AI authorship metadata is claimed. |

No other generative AI tools were used to create the dataset, impute values, or
invent results. The raw data come from the published Zenodo record; the
processed data and every metric are produced by the code in this repository.

## What the AI assistant did

- **Implementation.** Wrote the first version of the Python modules in `src/`,
  the Streamlit dashboard in `app.py`, the tests in `tests/`, the download
  script, the `Makefile`, and the dependency list, following the design and
  schema decisions recorded in `contracts.md`.
- **Data pipeline.** Implemented column mapping, ISO-week date construction,
  validation, 14-day gap segmentation, segment-aware lags and rolling features,
  target construction, the temporal split, and artifact writing.
- **Modelling and evaluation.** Implemented the linear regression, random
  forest and gradient boosting candidates, the validation-window selection,
  the persistence baseline, per-region metrics, permutation importance, the
  recursive four-week forecast, empirical interval quantiles, the risk tiers,
  and the evaluation report.
- **Design and documentation.** Drafted the dashboard layout and CSS, the
  product brief (`PRODUCT.md`), the model card, the evaluation report, this
  documentation set, and the README.
- **Review.** Independent agent sessions re-read the code and artifacts, ran
  the test suite, checked counts against the raw workbook, and flagged
  discrepancies. Those checks are reproducible; see below.

## What the AI assistant did **not** do

- It did **not** create, synthesise, impute, or alter the dengue, rainfall,
  temperature or humidity data. The raw workbook is the publisher's file,
  downloaded by `scripts/fetch_data.py`; the processed CSVs are deterministic
  transformations of it.
- It did **not** hand-write metric values. Every number in the README, model
  card, evaluation report and presentation comes from `models/metrics.json`,
  `models/test_predictions.csv`, `models/forecasts.csv`, or a table generated
  by `src/evaluate.py`. The prose may summarise those numbers; the artifacts are
  authoritative.
- It did **not** tune on the test set. The 2023 validation window is used for
  selection; the 2024–2025 test window is scored once after the configuration is
  frozen. This is enforced by `src/train.py` and described in
  `models/metrics.json` (`validation.protocol`).
- It did **not** produce the final presentation unaided. A separate presentation
  workstream produced `presentation/final-deck.pptx` and its PDF/renders with AI
  assistance; the student must review the story, numbers and speaker notes
  before delivery.

## Files that were AI-assisted

"AI-assisted" means the file was drafted or substantially written with the
assistant, then reviewed. Generated artifacts are listed separately because
they are produced by running the code, not written by hand.

| Area | Files | Notes |
|---|---|---|
| Core pipeline | `src/config.py`, `src/data.py`, `src/features.py`, `src/prepare.py` | Shared foundations; schemas frozen in `contracts.md`. |
| Modelling | `src/train.py`, `src/forecast.py`, `src/evaluate.py`, `src/inference.py` | Candidate grid, split, metrics, recursion, intervals, risk tiers, reports, live path. |
| App | `app.py`, `.streamlit/config.toml` | Streamlit dashboard and theme. |
| Tests / QA | `tests/conftest.py`, `tests/test_data.py`, `tests/test_features.py`, `tests/test_artifacts.py`, `tests/test_contracts.py`, `tests/test_risk.py`, `tests/test_inference.py` | Independent recomputation of lags/target and contract checks. |
| Tooling | `scripts/fetch_data.py`, `Makefile`, `requirements.txt` | Download/extract, commands, dependencies. |
| Documentation | `README.md`, `contracts.md`, `PRODUCT.md`, `models/model_card.md`, `reports/evaluation.md`, `docs/*.md` | Drafted with the assistant; numbers checked against artifacts. |
| Presentation | `presentation/build_deck.py`, `presentation/final-deck.pptx`, `presentation/final-deck.pdf`, `presentation/render/*.png` | Produced by the presentation workstream (AI-assisted drafting and rendering); the student reviews the story, numbers and speaker notes before delivery. |
| Generated data | `data/processed/regional_weekly.csv`, `data/processed/features.csv` | Produced by `src/prepare.py`. |
| Generated models / metrics | `models/*.joblib`, `models/metrics.json`, `models/test_predictions.csv`, `models/forecasts.csv`, `models/feature_importance.csv`, `models/feature_columns.json`, `models/interval_quantiles.json` | Produced by `src/train.py` and `src/forecast.py`. |
| Generated evaluation | `reports/evaluation.md`, `reports/tables/*.csv`, `reports/figures/*.png` | Produced by `src/evaluate.py`. |
| Publisher data | `data/raw/*` | Not AI-generated; downloaded from Zenodo and gitignored. |
| Screenshots | `docs/app-overview.png`, `docs/app-national.png` | Captures of the running app, not generated imagery. |

## Reproducibility statement

**No data or results were fabricated.** The dataset is the published Zenodo
record `10.5281/zenodo.21978184`, sheet `Regional Data`; the workbook SHA-256 is
fixed in `docs/dataset.md` §1. The processed panels are deterministic outputs of
`src/prepare.py`. The models are fitted by `src/train.py` with
`random_state=42`; the forecasts and intervals are produced by
`src/forecast.py`; the report tables are produced by `src/evaluate.py`.

Every headline metric is reproducible from a clean checkout:

```bash
python3 scripts/fetch_data.py     # first run only; needs network
python3 -m src.prepare
python3 -m src.train
python3 -m src.forecast
python3 -m src.evaluate
python3 -m pytest -q
# or simply:
make all
```

The only values that change between runs are the generation timestamps
(`generated_at` in `models/metrics.json` and the report's "built" time) and the
wall-clock `train_seconds` fields; the metrics themselves are stable to the
reported rounding. `docs/dataset.md` §8 contains a read-only verification
script that checks the 7,072 → 6,664 row accounting, the 60 features, the split
sizes and the 68 forecast rows.

## What the student must be able to explain

The assistant is a tool, not a substitute for understanding. For the defense,
be ready to walk through each of these without reading the code line by line:

1. **`src/data.py`** — how the nine publisher columns are renamed, how
   `YR`/`WN` becomes a Monday date, and which validation checks can fail.
2. **`src/features.py`** — why segments are split at gaps greater than 14 days,
   how each lag/rolling feature is built, and why the target is `cases[t+1]`.
3. **`src/prepare.py`** — why 7,072 rows become 6,664 (374 warm-up + 34 tails)
   and what the two output CSVs contain.
4. **`src/train.py`** — the temporal split, the 2023 validation window, the
   candidate grid, the persistence baseline, and how `best_model` is chosen.
5. **`src/forecast.py`** — the recursive four-week walk, the weather-persistence
   assumption, the empirical interval quantiles, and the 0–4 risk score.
6. **`src/evaluate.py`** — where each table in `reports/` comes from, including
   the per-region metrics, calibration, residual diagnostics, alert backtest,
   weather correlations and seasonality.
7. **`src/inference.py`** — how the live path reloads the deployed estimator,
   rebuilds the feature row, and reproduces `forecasts.csv` when there are no
   overrides.
8. **`app.py`** — which artifact feeds each tab, how missing artifacts are
   handled, and why the app makes no network calls.
9. **`tests/`** — what each test file protects, especially the independent
   recomputation of lags and the check that no lag crosses 2020–2021.
10. **`docs/dataset.md`** — the source, the 7,072 records, the target, the 60
    features, the row accounting, the quality flags, and the licence conflict.

## Known AI-assisted-code risks and how they were handled

- **Silent numerical errors.** The linear design matrix is rank-deficient
  because `cases_roll4` is the mean of `cases_lag1..4`; OLS coefficients cancel.
  The project therefore reports permutation importance, checks predictions
  against a manual matrix product, and documents the issue in
  `models/model_card.md`.
- **Metadata ambiguity.** The publisher's Data Dictionary calls `WN` an ISO
  week, while its Dataset Summary describes continuous 7-day blocks. The
  project uses ISO weeks and documents the choice in `docs/dataset.md` §6.
- **Plausibility flags.** Six rows exceed a ±500% week-to-week change; they are
  documented and retained rather than silently dropped. See
  `docs/dataset.md` §6.
- **Test count drift.** The test suite is run before submission; the count in
  the README/checklist should be refreshed if tests are added. The pass/fail
  result matters more than the exact count.

## Declaration

> I used the AI tools listed above. I did not use them to fabricate data,
> results, citations, or evaluation numbers. The dataset is the published Zenodo
> record, and every metric in this submission is reproducible from `make all`.
> I can explain the code, data, model and results, including the limitations.

Add the student's name, signature and date here before submitting if the course
requires a signed declaration.
