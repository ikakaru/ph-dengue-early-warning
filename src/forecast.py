"""Multi-week regional dengue forecasts and early-warning risk tiers.

For every region the forecaster walks forward four weeks. Each step rebuilds
the same feature matrix used in training, predicts the next week's cases,
appends the prediction to the history and repeats. Because future weather is
unknown, meteorological variables are held at their last observed value (a
documented, conservative assumption, not a weather forecast).

Prediction intervals
--------------------
Intervals are empirical and horizon-specific. A rolling-origin backtest on
pre-2024 data refits the deployed estimator at origins spaced four weeks apart
across 2022-2023, runs the same recursive 1-4 step procedure, and pools the
residuals ``y_true - y_pred`` across regions for each horizon. The stored
``q10``/``q90`` are the 10th/90th percentiles of those residuals, added to the
point forecast. If a horizon has fewer than ``MIN_RESIDUALS`` residuals the
h=1 quantiles are scaled by ``sqrt(h)`` (the previous shortcut) as a documented
fallback, and the method is recorded per row in ``interval_method``.

Risk signal
-----------
Two independent signals, each worth 0-2 points:

* **growth** - forecast vs. the observed trailing 4-week average;
* **level** - forecast vs. a seasonal baseline, the median of the same ISO
  week in prior years for that region. When fewer than
  ``MIN_BASELINE_YEARS`` prior seasons exist the region's overall historical
  median is used instead.

The sum is ``risk_score`` 0-4, mapped to the four contract tiers through
``config.RISK_TIERS``. Diagnostic columns expose the baseline, the number of
prior seasons used, and the two point components.

Usage:
    python3 -m src.forecast
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from . import config
from .features import assign_segments, build_features

# --------------------------------------------------------------------------
# Constants owned by this module
# --------------------------------------------------------------------------
INTERVAL_QUANTILES_JSON = config.MODEL_DIR / "interval_quantiles.json"

# Backtest window: every four weeks across 2022-2023, always ending at least
# four weeks before the 2024 test period so every residual is pre-2024.
BACKTEST_START = pd.Timestamp("2022-01-01")
BACKTEST_STEP_WEEKS = 4
MIN_RESIDUALS = 30
MIN_BASELINE_YEARS = 3
MIN_TRAIN_ROWS = 100

REQUIRED_COLUMNS = [
    "region",
    "region_name",
    "horizon",
    "forecast_date",
    "iso_year",
    "iso_week",
    "forecast_cases",
    "lower",
    "upper",
    "trailing_avg4",
    "pct_change",
    "level_ratio",
    "risk_score",
    "risk_level",
]
NUMERIC_COLUMNS = [
    "horizon",
    "iso_year",
    "iso_week",
    "forecast_cases",
    "lower",
    "upper",
    "trailing_avg4",
    "pct_change",
    "level_ratio",
    "risk_score",
    "seasonal_baseline",
    "baseline_years",
    "growth_points",
    "level_points",
]


# --------------------------------------------------------------------------
# Small IO helpers (the modelling agent may rewrite metrics.json mid-run)
# --------------------------------------------------------------------------
def _read_json_with_retry(path: Path, attempts: int = 2, delay: float = 0.75) -> Any:
    """Read JSON, retrying once because ``metrics.json`` may be mid-rewrite."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(delay)
    assert last_error is not None
    raise last_error


def _load_joblib_with_retry(path: Path, attempts: int = 2, delay: float = 0.75):
    """Load a joblib artifact, retrying once in case it is being replaced."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return joblib.load(path)
        except Exception as exc:  # joblib can raise several exception types
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(delay)
    assert last_error is not None
    raise last_error


def _model_label(model, declared: str | None = None) -> str:
    """Human/model-registry label for the estimator, for interval metadata."""
    if declared:
        return str(declared)
    if isinstance(model, Pipeline) and "model" in model.named_steps:
        return type(model.named_steps["model"]).__name__
    return type(model).__name__


# --------------------------------------------------------------------------
# Risk scoring
# --------------------------------------------------------------------------
def _risk_points(growth: float, level_ratio: float) -> tuple[int, int, int]:
    """Return (score, growth_points, level_points) from the two signals."""
    growth_points = 0
    if growth >= config.GROWTH_HIGH:
        growth_points = 2
    elif growth >= config.GROWTH_MODERATE:
        growth_points = 1

    level_points = 0
    if level_ratio >= config.LEVEL_HIGH:
        level_points = 2
    elif level_ratio >= config.LEVEL_MODERATE:
        level_points = 1

    return growth_points + level_points, growth_points, level_points


def risk_tier(growth: float, level_ratio: float) -> tuple[int, str]:
    """Score 0-4 from growth vs. trailing average and level vs. baseline."""
    score, _, _ = _risk_points(growth, level_ratio)
    tier = next(label for low, high, label in config.RISK_TIERS if low <= score <= high)
    return score, tier


# --------------------------------------------------------------------------
# Recursive forecasting
# --------------------------------------------------------------------------
def _next_week(date: pd.Timestamp) -> tuple[pd.Timestamp, int, int]:
    nxt = date + pd.Timedelta(days=7)
    iso = nxt.isocalendar()
    return nxt, int(iso.year), int(iso.week)


def _prep_history(history: pd.DataFrame) -> pd.DataFrame:
    """Sort one region's history and make cases/weather finite and complete."""
    history = history.copy()
    history["date"] = pd.to_datetime(history["date"])
    hist = assign_segments(history).sort_values("date").reset_index(drop=True)

    hist["cases"] = (
        pd.to_numeric(hist["cases"], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    for col in config.MET_COLS:
        if col not in hist.columns:
            hist[col] = 0.0
        values = pd.to_numeric(hist[col], errors="coerce").ffill().bfill()
        if values.isna().any():
            fill = float(values.mean()) if values.notna().any() else 0.0
            values = values.fillna(fill)
        hist[col] = values.astype(float)
    return hist


def _seasonal_baselines(observed: pd.DataFrame) -> tuple[dict[int, dict], float]:
    """Median cases for each ISO week across the region's prior seasons.

    Returns ``({week: {...}}, overall_median)``. A week with fewer than
    ``MIN_BASELINE_YEARS`` observations, or a non-positive median, falls back
    to the region's overall historical median so the level ratio stays stable
    for low-incidence regions.
    """
    overall = float(observed["cases"].median()) if len(observed) else 0.0
    if not np.isfinite(overall):
        overall = 0.0
    overall = max(overall, 0.0)

    lookup: dict[int, dict] = {}
    for week, group in observed.groupby("week"):
        values = group["cases"].astype(float)
        years = int(group["year"].nunique())
        if len(values) >= MIN_BASELINE_YEARS and years >= MIN_BASELINE_YEARS:
            baseline = float(values.median())
            method = "iso_week_median"
        else:
            baseline = overall
            method = "history_median"

        if not np.isfinite(baseline) or baseline <= 0:
            baseline = overall
            method = "history_median"

        lookup[int(week)] = {
            "baseline": baseline,
            "years": years,
            "method": method,
        }
    return lookup, overall


def _recursive_path(
    history: pd.DataFrame,
    model,
    features: list[str],
    horizons: list[int],
) -> list[dict]:
    """Run the 1..max(horizons) recursive path for a single region."""
    hist = _prep_history(history)
    if hist.empty:
        raise ValueError("Cannot forecast an empty region history")

    trailing_avg = float(hist["cases"].tail(4).mean())
    if not np.isfinite(trailing_avg):
        trailing_avg = 0.0
    baselines, overall_baseline = _seasonal_baselines(hist)

    last = hist.iloc[-1]
    path: list[dict] = []

    for step in range(1, max(horizons) + 1):
        built = build_features(hist)

        # Reindex to the exact saved feature list: region one-hots absent from
        # a single-region history become 0, and every other missing column is
        # explicit rather than silently reordered.
        x = built.iloc[[-1]].reindex(columns=features, fill_value=0.0)
        x = x.replace([np.inf, -np.inf], np.nan)
        if x.isna().any().any():
            # Should not happen with a complete history, but never hand the
            # model a NaN/inf matrix. Missing lags become 0; weather was
            # forward-filled in _prep_history.
            x = x.fillna(0.0)
        x = x.astype(float)

        raw = float(np.asarray(model.predict(x), dtype=float).ravel()[0])
        if not np.isfinite(raw):
            raw = trailing_avg
        yhat = max(raw, 0.0)

        date, iso_year, iso_week = _next_week(hist["date"].iloc[-1])
        base = baselines.get(
            iso_week,
            {"baseline": overall_baseline, "years": 0, "method": "history_median"},
        )
        baseline = float(base["baseline"])
        if not np.isfinite(baseline):
            baseline = 0.0

        growth = (yhat - trailing_avg) / max(trailing_avg, 1.0)
        level_ratio = yhat / max(baseline, 1.0)
        score, growth_points, level_points = _risk_points(growth, level_ratio)
        tier = next(
            label for low, high, label in config.RISK_TIERS if low <= score <= high
        )

        path.append(
            {
                "region": str(last["region"]),
                "horizon": step,
                "date": date,
                "iso_year": iso_year,
                "iso_week": iso_week,
                "yhat": yhat,
                "trailing_avg4": trailing_avg,
                "growth": growth,
                "level_ratio": level_ratio,
                "seasonal_baseline": baseline,
                "baseline_years": int(base["years"]),
                "baseline_method": str(base["method"]),
                "growth_points": int(growth_points),
                "level_points": int(level_points),
                "risk_score": int(score),
                "risk_level": tier,
            }
        )

        # Append the prediction so the next step can use it as a lag. Weather
        # is deliberately held at the last observed value.
        hist = pd.concat(
            [
                hist,
                pd.DataFrame(
                    [
                        {
                            "region": last["region"],
                            "year": iso_year,
                            "week": iso_week,
                            "date": date,
                            "segment": int(hist["segment"].iloc[-1]),
                            "cases": yhat,
                            "rainfall": float(last["rainfall"]),
                            "temperature": float(last["temperature"]),
                            "humidity": float(last["humidity"]),
                            "flag_dekadal_approx": last.get("flag_dekadal_approx", 1),
                            "flag_plausibility": 0,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    return path


# --------------------------------------------------------------------------
# Empirical intervals
# --------------------------------------------------------------------------
def _quantile_lookup(quantiles: Any, horizon: int) -> dict | None:
    """Find a horizon entry in either the payload or a plain {h: {...}} map."""
    if not isinstance(quantiles, dict):
        return None
    horizons = quantiles.get("horizons", quantiles)
    if not isinstance(horizons, dict):
        return None
    entry = horizons.get(str(horizon), horizons.get(horizon))
    return entry if isinstance(entry, dict) else None


def _quantile_for(
    horizon: int,
    quantiles: Any,
    metrics_quantiles: dict | None,
    yhat: float,
) -> tuple[float, float, str]:
    """Return (q10, q90, method) for one horizon, with graceful fallbacks."""
    entry = _quantile_lookup(quantiles, horizon)
    if entry is not None:
        q10, q90 = entry.get("q10"), entry.get("q90")
        if q10 is not None and q90 is not None:
            q10, q90 = float(q10), float(q90)
            if np.isfinite(q10) and np.isfinite(q90):
                return q10, q90, str(entry.get("method", "empirical"))

    # Fallback 1: scale the h=1 empirical quantiles by sqrt(h).
    base = _quantile_lookup(quantiles, 1)
    if base is not None:
        q10, q90 = base.get("q10"), base.get("q90")
        if q10 is not None and q90 is not None:
            q10, q90 = float(q10), float(q90)
            if np.isfinite(q10) and np.isfinite(q90):
                scale = math.sqrt(horizon)
                return q10 * scale, q90 * scale, "sqrt_scaled_h1"

    # Fallback 2: the training/test residual quantiles stored by src/train.py.
    if isinstance(metrics_quantiles, dict):
        q10, q90 = metrics_quantiles.get("q10"), metrics_quantiles.get("q90")
        if q10 is not None and q90 is not None:
            scale = math.sqrt(horizon)
            return float(q10) * scale, float(q90) * scale, "sqrt_scaled_metrics"

    # Last resort: a relative +/-50% band so every row still has an interval.
    half = 0.5 * max(abs(yhat), 1.0)
    return -half, half, "relative_fallback"


def compute_interval_quantiles(
    weekly: pd.DataFrame,
    features_df: pd.DataFrame,
    model,
    features: list[str],
    horizons: list[int] | None = None,
    metrics_quantiles: dict | None = None,
    model_name: str | None = None,
) -> dict:
    """Rolling-origin backtest -> empirical q10/q90 per horizon.

    Origins are every four weeks across 2022-2023. At each origin the deployed
    estimator is cloned and refitted on feature rows whose target is already
    observed (origin date <= origin - 7 days), then the same recursive path is
    run. Residuals are pooled across regions per horizon.
    """
    horizons = list(horizons or config.HORIZONS)
    max_horizon = max(horizons)

    weekly = weekly.copy()
    weekly["date"] = pd.to_datetime(weekly["date"])
    features_df = features_df.copy()
    features_df["date"] = pd.to_datetime(features_df["date"])

    all_dates = pd.DatetimeIndex(pd.to_datetime(weekly["date"].unique())).sort_values()
    pre_2024 = all_dates[all_dates < pd.Timestamp(config.TEST_START)]
    if len(pre_2024) == 0:
        return _fallback_payload(horizons, metrics_quantiles, model, model_name)

    last_observed = pd.Timestamp(pre_2024[-1])
    last_origin = last_observed - pd.Timedelta(weeks=max_horizon)

    candidates = all_dates[
        (all_dates >= BACKTEST_START) & (all_dates <= last_origin)
    ]
    start_index = max(config.ROLL_WINDOWS)
    origins = (
        list(candidates[start_index::BACKTEST_STEP_WEEKS])
        if len(candidates) > start_index
        else []
    )

    residuals: dict[int, list[float]] = {h: [] for h in horizons}
    skipped = 0

    for origin in origins:
        # Target of a training row is cases one week after its origin date.
        # At a forecast origin t, rows dated t-7 (target t) are the newest
        # rows whose target is observed.
        train = features_df[
            features_df["date"] <= origin - pd.Timedelta(days=7)
        ].dropna(subset=[config.TARGET_COL])
        if train.empty:
            skipped += 1
            continue

        x_train = train.reindex(columns=features, fill_value=0.0).astype(float)
        y_train = train[config.TARGET_COL].astype(float)
        finite = np.isfinite(x_train).all(axis=1).to_numpy() & np.isfinite(
            y_train
        ).to_numpy()
        x_train, y_train = x_train.loc[finite], y_train.loc[finite]
        if len(x_train) < MIN_TRAIN_ROWS:
            skipped += 1
            continue

        try:
            fitted = clone(model).fit(x_train, y_train)
        except Exception:
            skipped += 1
            continue

        origin_history = weekly[weekly["date"] <= origin]
        for region, hist in origin_history.groupby("region", sort=True):
            try:
                path = _recursive_path(hist, fitted, features, horizons)
            except Exception:
                skipped += 1
                continue

            for point in path:
                if point["horizon"] not in residuals:
                    continue
                target_date = pd.Timestamp(point["date"])
                if target_date >= pd.Timestamp(config.TEST_START):
                    continue
                actual = weekly[
                    (weekly["region"] == region) & (weekly["date"] == target_date)
                ]
                if actual.empty:
                    continue
                y_true = float(actual["cases"].iloc[0])
                if not np.isfinite(y_true):
                    continue
                residuals[point["horizon"]].append(y_true - float(point["yhat"]))

    payload_horizons: dict[str, dict] = {}
    fallback_horizons: list[int] = []

    for horizon in horizons:
        values = np.asarray(residuals[horizon], dtype=float)
        values = values[np.isfinite(values)]
        if len(values) >= MIN_RESIDUALS:
            q10 = float(np.quantile(values, config.INTERVAL_QUANTILES[0]))
            q90 = float(np.quantile(values, config.INTERVAL_QUANTILES[1]))
            payload_horizons[str(horizon)] = {
                "q10": round(q10, 4),
                "q90": round(q90, 4),
                "n": int(len(values)),
                "method": "empirical",
            }
        else:
            fallback_horizons.append(horizon)

    # Complete the payload with sqrt-scaled fallbacks where a horizon had too
    # few residuals. Every horizon gets an entry when any reference exists.
    for horizon in fallback_horizons:
        reference = payload_horizons.get("1")
        if reference is not None:
            scale = math.sqrt(horizon)
            payload_horizons[str(horizon)] = {
                "q10": round(float(reference["q10"]) * scale, 4),
                "q90": round(float(reference["q90"]) * scale, 4),
                "n": int(len(residuals[horizon])),
                "method": "sqrt_scaled_h1",
            }
        elif isinstance(metrics_quantiles, dict):
            scale = math.sqrt(horizon)
            payload_horizons[str(horizon)] = {
                "q10": round(float(metrics_quantiles["q10"]) * scale, 4),
                "q90": round(float(metrics_quantiles["q90"]) * scale, 4),
                "n": int(len(residuals[horizon])),
                "method": "sqrt_scaled_metrics",
            }

    return {
        "method": "rolling_origin_empirical",
        "model": _model_label(model, model_name),
        "refit_per_origin": True,
        "origin_count": int(len(origins)),
        "origin_start": origins[0].date().isoformat() if origins else None,
        "origin_end": origins[-1].date().isoformat() if origins else None,
        "backtest_end": last_observed.date().isoformat(),
        "min_residuals": MIN_RESIDUALS,
        "horizons": payload_horizons,
        "fallback_horizons": sorted(fallback_horizons),
        "skipped_origins": int(skipped),
    }


def _fallback_payload(
    horizons: list[int],
    metrics_quantiles: dict | None,
    model,
    model_name: str | None,
) -> dict:
    """Interval payload used when no pre-2024 origin is available."""
    payload_horizons: dict[str, dict] = {}
    if isinstance(metrics_quantiles, dict):
        for horizon in horizons:
            scale = math.sqrt(horizon)
            payload_horizons[str(horizon)] = {
                "q10": round(float(metrics_quantiles["q10"]) * scale, 4),
                "q90": round(float(metrics_quantiles["q90"]) * scale, 4),
                "n": 0,
                "method": "sqrt_scaled_metrics",
            }
    return {
        "method": "sqrt_scaled_metrics"
        if payload_horizons
        else "relative_fallback",
        "model": _model_label(model, model_name),
        "refit_per_origin": True,
        "origin_count": 0,
        "origin_start": None,
        "origin_end": None,
        "backtest_end": None,
        "min_residuals": MIN_RESIDUALS,
        "horizons": payload_horizons,
        "fallback_horizons": sorted(horizons),
        "skipped_origins": 0,
    }


# --------------------------------------------------------------------------
# Row assembly and validation
# --------------------------------------------------------------------------
def forecast_region(
    history: pd.DataFrame,
    model,
    features: list[str],
    horizons: list[int],
    quantiles: Any = None,
    metrics_quantiles: dict | None = None,
) -> list[dict]:
    """Recursively forecast one region and assemble contract rows."""
    path = _recursive_path(history, model, features, horizons)
    rows: list[dict] = []

    for point in path:
        if point["horizon"] not in horizons:
            continue

        yhat = float(point["yhat"])
        q10, q90, method = _quantile_for(
            point["horizon"], quantiles, metrics_quantiles, yhat
        )
        low_raw, high_raw = sorted((yhat + q10, yhat + q90))

        forecast_cases = round(yhat, 1)
        lower = round(max(low_raw, 0.0), 1)
        upper = round(max(high_raw, lower), 1)
        # Rounding must never break lower <= forecast_cases <= upper.
        lower = max(min(lower, forecast_cases), 0.0)
        upper = max(upper, forecast_cases)

        rows.append(
            {
                "region": point["region"],
                "region_name": config.REGION_NAMES.get(
                    point["region"], point["region"]
                ),
                "horizon": int(point["horizon"]),
                "forecast_date": point["date"].date().isoformat(),
                "iso_year": int(point["iso_year"]),
                "iso_week": int(point["iso_week"]),
                "forecast_cases": forecast_cases,
                "lower": lower,
                "upper": upper,
                "trailing_avg4": round(float(point["trailing_avg4"]), 1),
                "pct_change": round(float(point["growth"]) * 100.0, 1),
                "level_ratio": round(float(point["level_ratio"]), 2),
                "risk_score": int(point["risk_score"]),
                "risk_level": point["risk_level"],
                "seasonal_baseline": round(float(point["seasonal_baseline"]), 1),
                "baseline_years": int(point["baseline_years"]),
                "baseline_method": point["baseline_method"],
                "growth_points": int(point["growth_points"]),
                "level_points": int(point["level_points"]),
                "interval_method": method,
            }
        )

    return rows


def _finalize_rows(rows: list[dict]) -> pd.DataFrame:
    """Build a typed, deterministically ordered DataFrame with required cols."""
    out = pd.DataFrame(rows)
    missing = [col for col in REQUIRED_COLUMNS if col not in out.columns]
    if missing:
        raise ValueError(f"Forecast frame is missing required columns: {missing}")

    extra = [col for col in out.columns if col not in REQUIRED_COLUMNS]
    out = out[REQUIRED_COLUMNS + extra]

    for col in (
        "horizon",
        "iso_year",
        "iso_week",
        "risk_score",
        "baseline_years",
        "growth_points",
        "level_points",
    ):
        out[col] = out[col].astype(int)
    for col in (
        "forecast_cases",
        "lower",
        "upper",
        "trailing_avg4",
        "pct_change",
        "level_ratio",
        "seasonal_baseline",
    ):
        out[col] = out[col].astype(float)

    # Stable order: horizon, then highest forecast, then the fixed PSA order.
    region_rank = {region: i for i, region in enumerate(config.REGION_ORDER)}
    out["_region_rank"] = out["region"].map(region_rank).fillna(len(region_rank))
    out = out.sort_values(
        ["horizon", "forecast_cases", "_region_rank"],
        ascending=[True, False, True],
        kind="mergesort",
    ).drop(columns="_region_rank")
    return out.reset_index(drop=True)


def validate_forecasts(
    out: pd.DataFrame, expected_regions: int | None = None
) -> pd.DataFrame:
    """Assert the contract invariants; return the frame unchanged."""
    missing = [col for col in REQUIRED_COLUMNS if col not in out.columns]
    if missing:
        raise ValueError(f"Forecasts missing required columns: {missing}")

    expected = (
        expected_regions * len(config.HORIZONS)
        if expected_regions is not None
        else None
    )
    if expected is not None and len(out) != expected:
        raise ValueError(
            f"Expected {expected} rows ({expected_regions} regions x "
            f"{len(config.HORIZONS)} horizons), got {len(out)}"
        )

    if out.duplicated(["region", "horizon"]).any():
        raise ValueError("Duplicate (region, horizon) rows in forecasts")

    if out[REQUIRED_COLUMNS].isna().any().any():
        bad = out[REQUIRED_COLUMNS].isna().sum()
        raise ValueError(f"NaN in required forecast columns: {bad[bad > 0].to_dict()}")

    numeric = out[NUMERIC_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Non-finite numeric value in forecasts")

    if (out[["lower", "forecast_cases", "upper"]] < 0).any().any():
        raise ValueError("Negative forecast or interval bound")

    if (out["lower"] > out["forecast_cases"] + 1e-9).any():
        raise ValueError("lower > forecast_cases")
    if (out["forecast_cases"] > out["upper"] + 1e-9).any():
        raise ValueError("forecast_cases > upper")

    if not out["risk_score"].between(0, 4).all():
        raise ValueError("risk_score outside 0-4")

    valid_tiers = {label for _, _, label in config.RISK_TIERS}
    if not set(out["risk_level"]).issubset(valid_tiers):
        raise ValueError(f"Unknown risk_level values: {set(out['risk_level']) - valid_tiers}")

    expected_tier = {
        score: label
        for low, high, label in config.RISK_TIERS
        for score in range(low, high + 1)
    }
    mapped = out["risk_score"].map(expected_tier)
    if not (mapped == out["risk_level"]).all():
        raise ValueError("risk_score / risk_level mapping does not match config")

    if set(out["horizon"]) != set(config.HORIZONS):
        raise ValueError(f"Unexpected horizons: {sorted(set(out['horizon']))}")

    return out


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------
def forecast_all(
    weekly: pd.DataFrame | None = None,
    model=None,
    features: list[str] | None = None,
    quantiles: Any = None,
    metrics: dict | None = None,
) -> pd.DataFrame:
    """Forecast every region and horizon; return the contract DataFrame.

    Pass ``weekly``/``model``/``features`` to reuse already-loaded artifacts.
    When ``quantiles`` is None the empirical intervals are recomputed with a
    pre-2024 rolling-origin backtest. The interval payload is also available
    as ``out.attrs["interval_quantiles"]``.
    """
    if weekly is None:
        weekly = pd.read_csv(config.REGIONAL_WEEKLY_CSV, parse_dates=["date"])
    else:
        weekly = weekly.copy()
        weekly["date"] = pd.to_datetime(weekly["date"])

    if features is None:
        features = _read_json_with_retry(config.FEATURE_COLUMNS_JSON)
    features = [str(feature) for feature in features]

    if model is None:
        model = _load_joblib_with_retry(config.BEST_MODEL_PATH)

    if metrics is None:
        try:
            metrics = _read_json_with_retry(config.METRICS_JSON)
        except Exception as exc:  # metadata is optional; intervals still work
            print(f"[forecast] warning: could not read metrics.json ({exc})")
            metrics = {}
    metrics_quantiles = (
        metrics.get("residual_quantiles") if isinstance(metrics, dict) else None
    )

    if quantiles is None:
        features_df = pd.read_csv(config.FEATURES_CSV, parse_dates=["date"])
        quantiles = compute_interval_quantiles(
            weekly,
            features_df,
            model,
            features,
            config.HORIZONS,
            metrics_quantiles,
            metrics.get("best_model") if isinstance(metrics, dict) else None,
        )

    rows: list[dict] = []
    for _, history in weekly.groupby("region", sort=True):
        rows.extend(
            forecast_region(
                history,
                model,
                features,
                config.HORIZONS,
                quantiles=quantiles,
                metrics_quantiles=metrics_quantiles,
            )
        )

    out = _finalize_rows(rows)
    validate_forecasts(out, expected_regions=int(weekly["region"].nunique()))
    out.attrs["interval_quantiles"] = quantiles or {}
    return out


def main() -> None:
    started = time.perf_counter()
    out = forecast_all()
    interval_payload = out.attrs.get("interval_quantiles", {})

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    INTERVAL_QUANTILES_JSON.write_text(
        json.dumps(interval_payload, indent=2) + "\n"
    )
    out.to_csv(config.FORECASTS_CSV, index=False)

    print(f"[forecast] wrote {len(out)} rows -> {config.FORECASTS_CSV}")
    print(f"[forecast] intervals -> {INTERVAL_QUANTILES_JSON}")
    print("[forecast] per-horizon residual quantiles:")
    for horizon in config.HORIZONS:
        entry = interval_payload.get("horizons", {}).get(str(horizon))
        if entry is None:
            print(f"  h={horizon}: <no quantiles; relative fallback>")
        else:
            print(
                f"  h={horizon}: q10={entry['q10']:8.2f}  q90={entry['q90']:8.2f}"
                f"  n={entry['n']:<4d} method={entry['method']}"
            )

    week1 = out[out["horizon"] == 1].head(5)
    print("[forecast] top regions, week 1:")
    print(
        week1[
            [
                "region",
                "forecast_cases",
                "lower",
                "upper",
                "pct_change",
                "level_ratio",
                "risk_level",
            ]
        ].to_string(index=False)
    )

    tier_order = [label for _, _, label in config.RISK_TIERS]
    counts = out["risk_level"].value_counts().reindex(tier_order, fill_value=0)
    print("[forecast] risk tiers, all horizons:")
    for label in tier_order:
        print(f"  {label:<9s} {int(counts[label]):>3d}")
    week1_counts = (
        out[out["horizon"] == 1]["risk_level"]
        .value_counts()
        .reindex(tier_order, fill_value=0)
    )
    print("[forecast] risk tiers, week 1:")
    for label in tier_order:
        print(f"  {label:<9s} {int(week1_counts[label]):>3d}")

    print(f"[forecast] done in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
