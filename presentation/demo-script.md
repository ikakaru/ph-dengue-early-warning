# Live demonstration script

**Target time: 6 min 30 s.** Hard stop at 7:00, then Q&A.
**App:** Streamlit, five tabs: Region forecast · Run model · National overview ·
Model performance · About & methods.

The demo is a walk through one weekly briefing, then one live what-if. Do not
tour every control. The point is that a health officer can reach a decision,
and that the model can be run for real rather than only read from a CSV.

---

## Pre-flight (do this 10 minutes before)

```bash
cd ~/Documents/Projects/dengue
make all          # optional if artifacts are already current; takes a few minutes
make app          # leave this terminal running
```

Open **http://localhost:8501** in the browser.

Checklist:

- [ ] Five tabs are visible, including **Run model**.
- [ ] Default region is **Central Luzon (III)** and the KPI cards read
      **375 / 384 / 1,497 / Low / −65.5%**.
- [ ] Browser zoom is 110–125%; the app is legible from the back of the room.
- [ ] Notifications and other tabs are closed.
- [ ] A second terminal is open at the repo root for the fallback commands.
- [ ] The deck is open on slide 11 (the run-sheet), not slide 1.
- [ ] If port 8501 is occupied, stop the old server first:
      `lsof -ti tcp:8501 | xargs kill 2>/dev/null || true`

If `make all` would need to download the Zenodo workbook and there is no
network, **skip it**. The checked-in artifacts under `models/` and
`data/processed/` are enough for the demo. `make app` itself makes no network
calls.

---

## Run of show

| Time | Screen | Do | Say |
|---|---|---|---|
| 0:00–0:35 | Slide 1 / app header | Stand still, no clicking. | “This is a weekly dengue early-warning system for the 17 regions of the Philippines. The question is not whether we can fit a model; it is whether a regional health office gets a defensible signal one week earlier.” |
| 0:35–1:35 | **Region forecast** | Confirm Central Luzon (III). Point to the five KPI cards, then the shaded four-week band. Drag the horizon slider from 1 to 4 and back. | “For the week ending 22 December, the latest report is 375 cases. The model's week-1 forecast is 384, with an 80% planning range of 335 to 426 — Low risk. The next four weeks total 1,497 cases. The band is empirical, not a guarantee, and weather is held constant after week 1.” |
| 1:35–2:25 | **National overview** | Click the tab. Point to the top three rows: Eastern Visayas (High), MIMAROPA (High), Davao Region (Moderate). Point to the national total. | “This is the allocation view: all 17 regions for the selected horizon, sorted by risk score and then forecast cases. Two regions are High this week; the national week-1 total is 1,367 cases. The tier is a conversation starter, not an outbreak declaration.” |
| 2:25–3:25 | **Model performance** | Click the tab. Point to the model comparison table, then the RMSE-by-model chart, then one per-region row. | “The selected model is Linear Regression. On 1,751 held-out region-weeks it has RMSE 89.78 and MAE 48.59. That is 8.87% lower RMSE than persistence, and it wins 13 of 17 regions. But persistence has the better sMAPE, 16.56 versus 19.15, so I will not claim we beat it on relative error.” |
| 3:25–4:45 | **Run model** | Click the tab. Point to the four inputs: 375 cases, 10.91 mm, 24.08 °C, 15.80 g/kg. Change **Reported cases** to **800**. Click **Run model**. Wait for the result. | “This is live inference, not the saved outlook. The tab loads `best_model.joblib`, rebuilds the same 60 features, and walks four weeks forward. I am changing only the latest reported cases, from 375 to 800. The week-1 forecast moves to 754, range 705–796, and the tier becomes Moderate. The saved outlook was 384, so the delta is about +370. That is a what-if on one input, not a new data forecast.” |
| 4:45–5:00 | **Run model** | Click **Reset to observed values**. Confirm the result clears and the inputs return to 375 / 10.91 / 24.08 / 15.80. | “Reset returns to the observed week, so the live path reproduces the saved outlook.” |
| 5:00–6:00 | **About & methods** | Click the tab. Scroll slowly through “Strictly temporal evaluation”, “Four recursive weekly steps”, and “An early-warning signal, not a diagnosis”. | “The evaluation is strictly temporal: 2023 for selection, 2024–25 reported once. The four-week path is recursive, and weather is persisted after week 1. This is a planning aid, not medical advice. The biggest limitation is that every number is retrospective; the next step is a prospective DOH pilot.” |
| 6:00–6:30 | Slide 11 / 12 | Stop clicking. | “That is the system: a reproducible panel, an honest benchmark, a four-week outlook, and a live model path. I am happy to take questions on the data, the split, or the errors.” |

### Why the live number moves (say this if asked)

The latest cases are a strong feature in every model. Raising the origin-week
count from 375 to 800 lifts the level and the growth signal, so the week-1
forecast rises from 384 to 754. The model still says **Moderate**, not Very
High, because the seasonal baseline for early January is also relatively high.
The interval is wider in absolute terms because the level is higher.

---

## Exact click path for live inference

1. Click **Run model** (second tab).
2. The form is prefilled with the region's latest observed week:
   **Reported cases 375**, **Rainfall 10.91 mm**, **Mean temperature 24.08 °C**,
   **Specific humidity 15.80 g/kg**.
3. Click the **Reported cases** field, select all (`⌘A`), type `800`.
4. Click **Run model**.
5. Read the line under the form: `Live inference · best_model.joblib ·
   LinearRegression · ~59 ms`.
6. Read the week-1 row: **754** cases, **705–796**, **−38.2% vs 4-week
   average**, **Moderate**, saved outlook **384**, delta **+369.9**.
7. Click **Reset to observed values**. The result clears and the inputs return
   to the observed week.

If the result does not appear, wait two seconds; Streamlit reruns the script
and the inference call is synchronous. Do not click **Run model** repeatedly.

---

## Fallback plan

### A. Port 8501 is already in use

```bash
lsof -ti tcp:8501 | xargs kill 2>/dev/null || true
make app
```

Or use another port:

```bash
python3 -m streamlit run app.py --server.port 8502
```

Then open **http://localhost:8502**.

### B. Streamlit will not start

Run the checks in this order:

```bash
python3 -c "import streamlit, pandas, sklearn, plotly; print('deps ok')"
python3 -m pytest -q
python3 -m src.evaluate
```

- If `pytest` passes and `src.evaluate` writes `reports/`, the artifacts are
  sound; the problem is the UI layer. Continue on **slides 7–10**, which carry
  the results table, the error interpretation, the alert backtest, and the app
  screenshots.
- If `src.evaluate` fails, show `reports/evaluation.md` and `models/metrics.json`
  directly. Do not rebuild during the talk.

### C. The Run model tab errors

Run the same call outside Streamlit:

```bash
python3 - <<'PY'
from src.inference import forecast_live
r = forecast_live("REGION III", overrides={"cases": 800})
print(r["model_name"], r["origin"], r["latency_ms"])
print(r["frame"][["horizon", "forecast_cases", "lower", "upper", "risk_level"]])
PY
```

Expected: `LinearRegression`, origin `2025-12-22`, week 1 `754.3` with interval
`705.0–796.4`, tier `Moderate`.

- If this works, the model is fine; the UI wiring is the issue. Say so and move
  to the saved outlook and the methods tab.
- If this fails, do **not** improvise a prediction. Say: “The live path is not
  available in this run; the saved forecast and the evaluation are the
  evidence.” Continue with slides 8–10.

### D. No network

The app reads local CSV/JSON/joblib artifacts and makes no network calls. Do
not run `make data` or `make all`; just `make app`. If the browser cannot reach
`localhost`, check that the server is still running in the terminal.

### E. Time is running short

Cut the national tab to one sentence and skip the per-region row in Model
performance. Keep the live inference demo and the limitation. The live demo is
the part the audience remembers; the national table is a screenshot in the deck.

---

## What not to say

- Do not say the model “predicts outbreaks” or “is 96% accurate”. It predicts
  weekly case counts, and the pooled R² is inflated by between-region levels.
- Do not say weather “drives” dengue. The correlations are ecological and
  seasonal; no causal effect is estimated.
- Do not say the four-week forecast is validated. Only the one-week target is
  evaluated; weeks 2–4 are a recursive planning path with weather held constant.
- Do not call the risk tier a DOH alert. The 1.5× alert backtest is a separate,
  simpler rule used for evaluation.
- Do not claim the app uses a live data feed. It reads the latest prepared
  artifacts; refresh is batch.
