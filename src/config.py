"""Central configuration: paths, columns, regions, split, risk thresholds.

Every module reads paths and constants from here so the pipeline has a single
source of truth. Artifact schemas are documented in ``contracts.md``.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

RAW_XLSX = RAW_DIR / "dengue-environmental-dataset-main" / "Dengue_Environmental Vars_Dataset.xlsx"
ZENODO_URL = (
    "https://zenodo.org/api/records/21978184/files/"
    "dengue-environmental-dataset-main.zip/content"
)

REGIONAL_WEEKLY_CSV = PROCESSED_DIR / "regional_weekly.csv"
FEATURES_CSV = PROCESSED_DIR / "features.csv"

METRICS_JSON = MODEL_DIR / "metrics.json"
TEST_PREDICTIONS_CSV = MODEL_DIR / "test_predictions.csv"
FEATURE_IMPORTANCE_CSV = MODEL_DIR / "feature_importance.csv"
FEATURE_COLUMNS_JSON = MODEL_DIR / "feature_columns.json"
FORECASTS_CSV = MODEL_DIR / "forecasts.csv"
BEST_MODEL_PATH = MODEL_DIR / "best_model.joblib"

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
TARGET_COL = "target_cases_next_week"
CASE_COL = "cases"
REGION_COL = "region"
DATE_COL = "date"

# Column names used in the published workbook ("Regional Data" sheet).
RAW_RENAME = {
    "REGION": "region",
    "YR": "year",
    "WN": "week",
    "DC_DOH": "cases",
    "RF_HDX": "rainfall",
    "Temp_ERA5-Land": "temperature",
    "SH_ERA5-Land": "humidity",
    "FLAG_DEKADAL_APPROX": "flag_dekadal_approx",
    "FLAG_PLAUSIBILITY": "flag_plausibility",
}

MET_COLS = ["rainfall", "temperature", "humidity"]

# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
CASE_LAGS = [1, 2, 3, 4, 5, 6, 8]
MET_LAGS = [0, 1, 2, 3, 4, 6, 8]
ROLL_WINDOWS = [4, 8, 12]
# A gap larger than this many days starts a new continuous segment, so lags
# never reach across the 2020-2021 COVID hiatus in surveillance.
SEGMENT_GAP_DAYS = 14

# --------------------------------------------------------------------------
# Train / test split (time based, never random)
# --------------------------------------------------------------------------
TEST_START = "2025-01-01"
VAL_START = "2023-01-01"  # optional model-selection window inside training
MIN_TRAIN_YEAR = 2016

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
RANDOM_STATE = 42
MODEL_NAMES = ["linear_regression", "random_forest", "gradient_boosting"]
MODEL_LABELS = {
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "naive_last_week": "Persistence (last observed week)",
}

# --------------------------------------------------------------------------
# Forecasting
# --------------------------------------------------------------------------
HORIZONS = [1, 2, 3, 4]  # weeks ahead
INTERVAL_QUANTILES = (0.1, 0.9)
# Classroom dashboard mode: records after this Monday are held back for the
# 2025 validation demo and are never shown as observed history in the app.
DEMO_CUTOFF = "2024-12-30"

# --------------------------------------------------------------------------
# Regional display names (PSA / DOH naming)
# --------------------------------------------------------------------------
REGION_NAMES = {
    "NCR": "National Capital Region",
    "CAR": "Cordillera Administrative Region",
    "REGION I": "Ilocos Region (I)",
    "REGION II": "Cagayan Valley (II)",
    "REGION III": "Central Luzon (III)",
    "REGION IV-A": "CALABARZON (IV-A)",
    "MIMAROPA": "MIMAROPA",
    "REGION V": "Bicol Region (V)",
    "REGION VI": "Western Visayas (VI)",
    "REGION VII": "Central Visayas (VII)",
    "REGION VIII": "Eastern Visayas (VIII)",
    "REGION IX": "Zamboanga Peninsula (IX)",
    "REGION X": "Northern Mindanao (X)",
    "REGION XI": "Davao Region (XI)",
    "REGION XII": "SOCCSKSARGEN (XII)",
    "REGION XIII": "Caraga (XIII)",
    "BARMM": "Bangsamoro Autonomous Region in Muslim Mindanao",
}

# Fixed order: north to south, used for stable dropdowns and tables.
REGION_ORDER = [
    "REGION I", "REGION II", "CAR", "REGION III", "NCR", "REGION IV-A",
    "MIMAROPA", "REGION V", "REGION VI", "REGION VII", "REGION VIII",
    "REGION IX", "REGION X", "REGION XI", "REGION XII", "REGION XIII", "BARMM",
]

# --------------------------------------------------------------------------
# Early-warning risk tiers
# --------------------------------------------------------------------------
# risk_score in [0, 4] -> tier
RISK_TIERS = [
    (0, 0, "Low"),
    (1, 1, "Moderate"),
    (2, 3, "High"),
    (4, 4, "Very High"),
]
RISK_COLORS = {
    "Low": "#2e7d32",
    "Moderate": "#f9a825",
    "High": "#ef6c00",
    "Very High": "#c62828",
}
# Growth thresholds (forecast vs. trailing 4-week average)
GROWTH_MODERATE = 0.20
GROWTH_HIGH = 0.50
# Level thresholds (forecast vs. region historical median)
LEVEL_MODERATE = 1.00
LEVEL_HIGH = 1.50
