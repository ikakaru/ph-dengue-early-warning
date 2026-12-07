"""Build processed datasets from the raw workbook.

Usage:
    python -m src.prepare
"""

from __future__ import annotations

import json

import pandas as pd

from . import config
from .data import load_regional_weekly, validate
from .features import modelling_frame, feature_columns


def main() -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    weekly = load_regional_weekly()
    summary = validate(weekly)
    weekly.to_csv(config.REGIONAL_WEEKLY_CSV, index=False)
    print(f"[prepare] regional_weekly.csv  rows={len(weekly):,}  regions={summary['regions']}")

    feats = modelling_frame(weekly)
    cols = feature_columns(feats)
    feats.to_csv(config.FEATURES_CSV, index=False)
    (config.MODEL_DIR).mkdir(parents=True, exist_ok=True)
    config.FEATURE_COLUMNS_JSON.write_text(json.dumps(cols, indent=2))
    print(f"[prepare] features.csv        rows={len(feats):,}  features={len(cols)}")
    print(f"[prepare] window              {summary['start']} -> {summary['end']}")


if __name__ == "__main__":
    main()
