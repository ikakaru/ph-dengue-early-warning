"""Fact-check the generated deck against the checked-in artifacts.

Run from the repository root:
    python3 presentation/verify_numbers.py

It checks the required headline facts, chart values, slide count, speaker
notes, and prints every numeric token in the deck for a final manual scan.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "presentation/final-deck.pptx"
metrics = json.loads((ROOT / "models/metrics.json").read_text())
models = metrics["models"]

prs = Presentation(DECK)
print(f"slide count: {len(prs.slides)}")
assert len(prs.slides) >= 10, "deck must have at least 10 slides"

texts: list[str] = []
chart_values: list[float] = []
notes_missing: list[int] = []

for i, slide in enumerate(prs.slides, start=1):
    for shape in slide.shapes:
        if shape.has_text_frame:
            texts.append(shape.text_frame.text)
        if getattr(shape, "has_table", False) and shape.has_table:
            for row in shape.table.rows:
                for cell in row.cells:
                    texts.append(cell.text)
        if getattr(shape, "has_chart", False) and shape.has_chart:
            for plot in shape.chart.plots:
                for series in plot.series:
                    chart_values.extend(float(v) for v in series.values)
    note = slide.notes_slide.notes_text_frame.text.strip()
    if len(note) < 60:
        notes_missing.append(i)

corpus = "\n".join(texts)
if notes_missing:
    raise SystemExit(f"speaker notes missing/too short on slides: {notes_missing}")
print("speaker notes present on all slides")

required = {
    "7,072": "raw region-weeks",
    "6,664": "modelling rows",
    "4,913": "train rows",
    "884": "validation rows",
    "1,751": "test rows",
    "60": "feature count",
    "44.26": "LR validation RMSE",
    "51.89": "RF validation RMSE",
    "55.74": "GB validation RMSE",
    "48.594": "LR test MAE",
    "89.781": "LR test RMSE",
    "0.961": "LR test R2",
    "19.15": "LR test sMAPE",
    "62.571": "RF test MAE",
    "124.095": "RF test RMSE",
    "66.469": "GB test MAE",
    "135.042": "GB test RMSE",
    "53.755": "persistence MAE",
    "98.519": "persistence RMSE",
    "16.56": "persistence sMAPE",
    "8.87": "RMSE reduction",
    "9.6": "MAE reduction",
    "13 / 17": "regional wins",
    "119": "alert events",
    "6.8": "alert base rate",
    "56.2": "alert precision",
    "68.9": "alert recall",
    "0.619": "alert F1",
    "89.7": "persistence precision",
    "21.8": "persistence recall",
    "0.351": "persistence F1",
    "1,497": "Central Luzon 4-week total",
    "1,367": "national week-1 total",
    "754": "live inference week-1 cases",
    "705": "live inference lower bound",
    "796": "live inference upper bound",
}
missing = [f"{key} ({desc})" for key, desc in required.items() if key not in corpus]
if missing:
    raise SystemExit("missing facts in deck: " + ", ".join(missing))
print(f"all {len(required)} headline facts present")

expected_chart = [
    models["linear_regression"]["rmse"],
    models["random_forest"]["rmse"],
    models["gradient_boosting"]["rmse"],
    models["naive_last_week"]["rmse"],
]
if len(chart_values) != 4:
    raise SystemExit(f"expected 4 chart values, found {chart_values}")
for got, want in zip(chart_values, expected_chart):
    if abs(got - want) > 1e-6:
        raise SystemExit(f"chart value mismatch: {got} vs {want}")
print(f"RMSE chart matches metrics.json: {chart_values}")

if "Planning aid, not medical advice." not in corpus:
    raise SystemExit("missing the not-medical-advice line")

# Every numeric token, printed for a final manual scan. This is deliberately
# not an allowlist: dates and arithmetic labels are numerous, and the goal is
# a reviewable inventory rather than a brittle regex.
tokens = sorted(set(re.findall(r"\d[\d,]*(?:\.\d+)?%?", corpus)))
print(f"\n{len(tokens)} distinct numeric tokens:")
print("  " + "  ".join(tokens))

bad_patterns = ["96%", "99%", "100%", "TODO", "TBD", "Lorem"]
bad = [p for p in bad_patterns if p in corpus]
if bad:
    raise SystemExit(f"suspicious strings in deck: {bad}")
print("\nno forbidden overclaims/placeholders found")
print("\nverification passed")
