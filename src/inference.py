"""Live, on-demand inference for the Streamlit dashboard.

The dashboard ships precomputed four-week outlooks in ``models/forecasts.csv``.
This module proves the trained estimator can be run for real: it loads the
deployed artifact, rebuilds the same feature matrix used in training, and walks
four weeks forward from the region's latest observed week.

``forecast_live`` also accepts *what-if* overrides for the values of the latest
observed week (reported cases, rainfall, temperature, specific humidity), so a
user can ask "what would the model say if this week's report looked like X?".

The implementation deliberately reuses :func:`src.forecast.forecast_region`, so
the live path is the same recursive feature/interval/risk code as the batch
forecast. With no overrides it reproduces ``models/forecasts.csv`` exactly (to
rounding), which is the regression check in ``tests/test_inference.py``.

Usage:
    from src.inference import forecast_live
    result = forecast_live("NCR")
    result["frame"][["horizon", "forecast_cases", "risk_level"]]
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from . import config
from .forecast import REQUIRED_COLUMNS, _prep_history, forecast_region

# --------------------------------------------------------------------------
# Constants owned by this module
# --------------------------------------------------------------------------
INTERVAL_QUANTILES_JSON = config.MODEL_DIR / "interval_quantiles.json"
MIN_HISTORY_WEEKS = 30
MIN_HORIZON = min(config.HORIZONS)
MAX_HORIZON = max(config.HORIZONS)
UPLOAD_REQUIRED_COLUMNS = (
    "region", "year", "week", "date", "cases", "rainfall", "temperature",
    "humidity", "flag_dekadal_approx", "flag_plausibility",
)

# key -> (minimum, maximum, unit, human label)
OVERRIDE_SPECS: dict[str, tuple[float, float, str, str]] = {
    "cases": (0.0, 20_000.0, "cases", "Reported cases"),
    "rainfall": (0.0, 500.0, "mm", "Rainfall"),
    "temperature": (15.0, 40.0, "°C", "Temperature"),
    "humidity": (0.0, 40.0, "g/kg", "Specific humidity"),
}

INT_COLUMNS = (
    "horizon",
    "iso_year",
    "iso_week",
    "risk_score",
    "baseline_years",
    "growth_points",
    "level_points",
)
FLOAT_COLUMNS = (
    "forecast_cases",
    "lower",
    "upper",
    "trailing_avg4",
    "pct_change",
    "level_ratio",
    "seasonal_baseline",
)
_TIER_BY_SCORE = {
    score: label
    for low, high, label in config.RISK_TIERS
    for score in range(low, high + 1)
}

_ARTIFACT_PATHS = (
    config.REGIONAL_WEEKLY_CSV,
    config.BEST_MODEL_PATH,
    config.FEATURE_COLUMNS_JSON,
    INTERVAL_QUANTILES_JSON,
    config.METRICS_JSON,
)

_CACHE_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"stamp": None, "bundle": None}


# --------------------------------------------------------------------------
# Artifact bundle (lazy, reloaded when any artifact changes on disk)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class _Bundle:
    weekly: pd.DataFrame
    model: Any
    features: list[str]
    quantiles: dict
    metrics: dict
    metrics_quantiles: dict | None
    model_name: str
    model_key: str


def _stamps() -> tuple[tuple[str, int | None], ...]:
    stamps: list[tuple[str, int | None]] = []
    for path in _ARTIFACT_PATHS:
        try:
            stamps.append((str(path), path.stat().st_mtime_ns))
        except OSError:
            stamps.append((str(path), None))
    return tuple(stamps)


def _read_json(path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Could not read {path.name} for live inference ({type(exc).__name__}). "
            "Regenerate the model artifacts with `python3 -m src.train` and "
            "`python3 -m src.forecast`."
        ) from exc


def _estimator_label(model: Any) -> str:
    """Class name of the fitted estimator, e.g. ``LinearRegression``."""
    if isinstance(model, Pipeline) and "model" in model.named_steps:
        return type(model.named_steps["model"]).__name__
    return type(model).__name__


def _load_bundle() -> _Bundle:
    missing = [path for path in _ARTIFACT_PATHS if not path.exists()]
    if missing:
        names = ", ".join(f"`{path.name}`" for path in missing)
        raise ValueError(
            f"Live inference is unavailable because {names} is missing. "
            "Build the artifacts with `python3 -m src.train` and "
            "`python3 -m src.forecast`."
        )

    try:
        weekly = pd.read_csv(config.REGIONAL_WEEKLY_CSV, parse_dates=["date"])
    except Exception as exc:  # noqa: BLE001 - human message, never a traceback
        raise ValueError(
            "Could not read the weekly panel for live inference "
            f"({type(exc).__name__}). Regenerate it with `python3 -m src.prepare`."
        ) from exc

    required = {"region", "date", "cases", *config.MET_COLS}
    absent = sorted(required.difference(weekly.columns))
    if absent:
        raise ValueError(
            "The weekly panel is missing columns needed for live inference: "
            f"{', '.join(absent)}. Regenerate it with `python3 -m src.prepare`."
        )

    try:
        model = joblib.load(config.BEST_MODEL_PATH)
    except Exception as exc:  # noqa: BLE001 - joblib can raise several types
        raise ValueError(
            "Could not load `best_model.joblib` for live inference "
            f"({type(exc).__name__}). Retrain it with `python3 -m src.train`."
        ) from exc

    feature_payload = _read_json(config.FEATURE_COLUMNS_JSON)
    if isinstance(feature_payload, dict):
        feature_payload = feature_payload.get("features", feature_payload)
    if not isinstance(feature_payload, list) or not feature_payload:
        raise ValueError(
            "`feature_columns.json` did not contain a non-empty list; "
            "regenerate it with `python3 -m src.prepare`."
        )
    features = [str(feature) for feature in feature_payload]

    quantiles = _read_json(INTERVAL_QUANTILES_JSON)
    metrics = _read_json(config.METRICS_JSON)
    if not isinstance(quantiles, dict):
        raise ValueError(
            "`interval_quantiles.json` did not contain a JSON object; "
            "regenerate it with `python3 -m src.forecast`."
        )
    if not isinstance(metrics, dict):
        raise ValueError(
            "`metrics.json` did not contain a JSON object; regenerate it with "
            "`python3 -m src.train`."
        )
    metrics_quantiles = metrics.get("residual_quantiles")
    if not isinstance(metrics_quantiles, dict):
        metrics_quantiles = None

    model_key = str(metrics.get("best_model") or "")
    if not model_key:
        model_key = _estimator_label(model)

    return _Bundle(
        weekly=weekly,
        model=model,
        features=features,
        quantiles=quantiles,
        metrics=metrics,
        metrics_quantiles=metrics_quantiles,
        model_name=_estimator_label(model),
        model_key=model_key,
    )


def _get_bundle() -> _Bundle:
    """Return the cached bundle, reloading only when an artifact changes."""
    stamps = _stamps()
    with _CACHE_LOCK:
        if _CACHE["bundle"] is not None and _CACHE["stamp"] == stamps:
            return _CACHE["bundle"]
        bundle = _load_bundle()
        _CACHE["stamp"] = stamps
        _CACHE["bundle"] = bundle
        return bundle


def clear_cache() -> None:
    """Drop the cached artifacts (useful after regenerating models in-process)."""
    with _CACHE_LOCK:
        _CACHE["stamp"] = None
        _CACHE["bundle"] = None


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------
def _canonical_region(region: object) -> str:
    if not isinstance(region, str) or not region.strip():
        raise ValueError("Region must be one of the 17 DOH regions, e.g. NCR.")
    text = region.strip()
    if text in config.REGION_NAMES:
        return text
    folded = {name.casefold(): name for name in config.REGION_NAMES}
    match = folded.get(text.casefold())
    if match is None:
        raise ValueError(
            f"Unknown region {text!r}. Choose one of the 17 DOH regions: "
            + ", ".join(config.REGION_ORDER)
            + "."
        )
    return match


def _clean_horizons(horizons: Iterable[int] | None) -> list[int]:
    if horizons is None:
        return list(config.HORIZONS)
    if isinstance(horizons, (str, bytes)) or not isinstance(horizons, Iterable):
        raise ValueError("Horizons must be a list of integers from 1 to 4.")

    cleaned: list[int] = []
    for horizon in horizons:
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
            raise ValueError(
                f"Horizon {horizon!r} is not an integer. Use 1, 2, 3 or 4."
            )
        value = int(horizon)
        if value < MIN_HORIZON or value > MAX_HORIZON:
            raise ValueError(
                f"Horizon {value} is outside the supported range "
                f"{MIN_HORIZON}-{MAX_HORIZON} weeks."
            )
        cleaned.append(value)
    if not cleaned:
        raise ValueError("At least one horizon from 1 to 4 is required.")
    return sorted(set(cleaned))


def _clean_overrides(overrides: dict | None) -> dict[str, float]:
    if overrides is None:
        return {}
    if not isinstance(overrides, dict):
        raise ValueError(
            "Overrides must be a mapping with any of: cases, rainfall, "
            "temperature, humidity."
        )

    unknown = sorted(set(overrides).difference(OVERRIDE_SPECS))
    if unknown:
        raise ValueError(
            f"Unknown override key(s): {', '.join(map(str, unknown))}. "
            "Allowed keys are cases, rainfall, temperature, humidity."
        )

    cleaned: dict[str, float] = {}
    for key, raw in overrides.items():
        low, high, unit, label = OVERRIDE_SPECS[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float, np.integer, np.floating)):
            raise ValueError(
                f"{label} must be a number between {low:g} and {high:g} {unit}."
            )
        value = float(raw)
        if not np.isfinite(value):
            raise ValueError(
                f"{label} must be a finite number between {low:g} and {high:g} {unit}."
            )
        if value < low or value > high:
            raise ValueError(
                f"{label} must be between {low:g} and {high:g} {unit} "
                f"(received {value:g})."
            )
        cleaned[key] = value
    return cleaned


def _region_history(weekly: pd.DataFrame, region: str) -> pd.DataFrame:
    hist = weekly.loc[weekly["region"] == region].copy()
    if hist.empty:
        raise ValueError(
            f"No weekly observations are available for {region}. "
            "Regenerate the panel with `python3 -m src.prepare`."
        )

    hist["date"] = pd.to_datetime(hist["date"], errors="coerce")
    if hist["date"].isna().any():
        raise ValueError(
            f"The weekly panel has invalid dates for {region}; "
            "regenerate it with `python3 -m src.prepare`."
        )

    for column in ("cases", *config.MET_COLS):
        values = pd.to_numeric(hist[column], errors="coerce")
        array = values.to_numpy(dtype=float)
        if values.isna().any() or not np.isfinite(array).all():
            raise ValueError(
                f"The weekly panel has missing or non-finite {column} values "
                f"for {region}. Clean it with `python3 -m src.prepare`."
            )
        hist[column] = values.astype(float)

    hist = hist.sort_values("date").drop_duplicates(
        subset=["date"], keep="last"
    ).reset_index(drop=True)

    if len(hist) < MIN_HISTORY_WEEKS:
        raise ValueError(
            f"{region} has only {len(hist)} weeks of history; at least "
            f"{MIN_HISTORY_WEEKS} are required for live inference."
        )
    return hist


def _clean_as_of(as_of: object | None) -> pd.Timestamp | None:
    """Parse an optional inclusive historical cutoff for a demo forecast."""
    if as_of is None:
        return None
    value = pd.to_datetime(as_of, errors="coerce")
    if pd.isna(value):
        raise ValueError("The demo cutoff date is invalid. Use YYYY-MM-DD.")
    return pd.Timestamp(value).normalize()


def validate_uploaded_weekly(
    uploaded: pd.DataFrame,
    region: str,
    history_end: object,
) -> pd.DataFrame:
    """Validate new consecutive weekly observations for temporary inference.

    The upload is deliberately strict: it contains exactly one selected region,
    starts on the Monday immediately after ``history_end``, and has no missing
    weeks. This prevents an accidental future-data leak in the classroom demo.
    """
    canonical = _canonical_region(region)
    if not isinstance(uploaded, pd.DataFrame):
        raise ValueError("Upload data must be a CSV or Excel table.")
    missing = [column for column in UPLOAD_REQUIRED_COLUMNS if column not in uploaded.columns]
    if missing:
        raise ValueError("Upload is missing required column(s): " + ", ".join(missing) + ".")
    if uploaded.empty:
        raise ValueError("Upload has no data rows. Add at least one weekly record.")

    frame = uploaded.loc[:, list(UPLOAD_REQUIRED_COLUMNS)].copy()
    raw_regions = frame["region"].astype(str).str.strip()
    invalid_regions: list[str] = []
    cleaned_regions: list[str] = []
    for value in raw_regions:
        try:
            cleaned_regions.append(_canonical_region(value))
        except ValueError:
            invalid_regions.append(value)
    if invalid_regions:
        examples = ", ".join(repr(value) for value in invalid_regions[:3])
        raise ValueError(f"Upload contains an unknown region: {examples}.")
    frame["region"] = cleaned_regions
    if set(frame["region"]) != {canonical}:
        raise ValueError(
            f"Upload must contain only {canonical} for this demo. "
            "Choose a matching region or upload one region at a time."
        )

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("Every upload date must be valid and use YYYY-MM-DD format.")
    if not (frame["date"].dt.dayofweek == 0).all():
        raise ValueError("Weekly dates must fall on a Monday.")
    if frame["date"].duplicated().any():
        raise ValueError("Upload contains duplicate weekly dates.")

    integer_columns = ("year", "week", "cases", "flag_dekadal_approx", "flag_plausibility")
    for column in integer_columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must contain finite numbers only.")
        if not np.isclose(values.to_numpy(dtype=float), np.round(values.to_numpy(dtype=float))).all():
            raise ValueError(f"{column} must contain whole numbers only.")
        frame[column] = values.astype(int)
    if (frame["year"] < 2016).any() or (frame["week"] < 1).any() or (frame["week"] > 53).any():
        raise ValueError("year must be 2016 or later and week must be between 1 and 53.")
    if (frame["cases"] < 0).any() or (frame["cases"] > 20_000).any():
        raise ValueError("cases must be a whole number from 0 to 20,000.")
    for column in ("flag_dekadal_approx", "flag_plausibility"):
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f"{column} must be 0 or 1.")

    for column in config.MET_COLS:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must contain finite numbers only.")
        low, high, unit, label = OVERRIDE_SPECS[column]
        if ((values < low) | (values > high)).any():
            raise ValueError(f"{label} must be between {low:g} and {high:g} {unit}.")
        frame[column] = values.astype(float)

    iso = frame["date"].dt.isocalendar()
    if not ((frame["year"] == iso.year.astype(int)) & (frame["week"] == iso.week.astype(int))).all():
        raise ValueError("year and week must match the ISO week of each Monday date.")

    frame = frame.sort_values("date").reset_index(drop=True)
    previous = _clean_as_of(history_end)
    if previous is None:
        raise ValueError("A valid historical cutoff is required for uploaded data.")
    expected = pd.date_range(previous + pd.Timedelta(days=7), periods=len(frame), freq="7D")
    if not frame["date"].reset_index(drop=True).equals(pd.Series(expected)):
        expected_first = (previous + pd.Timedelta(days=7)).date().isoformat()
        raise ValueError(
            f"Upload must start on {expected_first} and contain consecutive Monday weeks "
            "without gaps or overlaps."
        )
    return frame


# --------------------------------------------------------------------------
# Result validation
# --------------------------------------------------------------------------
def _validate_frame(
    frame: pd.DataFrame, region: str, horizons: list[int]
) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            "Live inference produced a frame missing required columns: "
            f"{', '.join(missing)}."
        )

    if frame.empty:
        raise ValueError("Live inference returned no forecast rows.")
    if len(frame) != len(horizons):
        raise ValueError(
            f"Expected {len(horizons)} live forecast rows, got {len(frame)}."
        )
    if set(frame["region"].astype(str)) != {region}:
        raise ValueError("Live inference returned rows for an unexpected region.")
    if set(int(value) for value in frame["horizon"]) != set(horizons):
        raise ValueError(
            "Live inference did not return exactly the requested horizons."
        )
    if frame[REQUIRED_COLUMNS].isna().any().any():
        bad = frame[REQUIRED_COLUMNS].isna().sum()
        raise ValueError(
            "Live inference produced missing values in required columns: "
            f"{bad[bad > 0].to_dict()}."
        )

    finite_columns = [column for column in FLOAT_COLUMNS + INT_COLUMNS if column in frame]
    numeric = frame[finite_columns].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Live inference produced a non-finite numeric value.")

    if (frame[["lower", "forecast_cases", "upper"]] < 0).any().any():
        raise ValueError("Live inference produced a negative forecast or bound.")
    if (frame["lower"] > frame["forecast_cases"] + 1e-9).any():
        raise ValueError("Live inference produced lower > forecast_cases.")
    if (frame["forecast_cases"] > frame["upper"] + 1e-9).any():
        raise ValueError("Live inference produced forecast_cases > upper.")

    scores = frame["risk_score"].astype(int)
    if not scores.between(0, 4).all():
        raise ValueError("Live inference produced a risk score outside 0-4.")
    expected_tiers = scores.map(_TIER_BY_SCORE)
    if not (expected_tiers == frame["risk_level"]).all():
        raise ValueError("Live inference produced an inconsistent risk tier.")
    return frame


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def forecast_live(
    region: str,
    horizons: list[int] | None = None,
    overrides: dict | None = None,
    *,
    as_of: object | None = None,
    uploaded_weekly: pd.DataFrame | None = None,
) -> dict:
    """Run the deployed model live for one region.

    Parameters
    ----------
    region:
        One of the 17 region keys in ``config.REGION_NAMES`` (e.g. ``"NCR"``).
    horizons:
        Weeks ahead to return; defaults to ``[1, 2, 3, 4]``.
    overrides:
        Optional what-if values for the **latest observed week** of that region.
        Allowed keys: ``cases`` (0-20,000), ``rainfall`` (0-500 mm),
        ``temperature`` (15-40 °C), ``humidity`` (0-40 g/kg).
    as_of:
        Optional inclusive cutoff for a historical demonstration. Observations
        after this date are excluded before forecasting.
    uploaded_weekly:
        Optional, validated weekly rows to append temporarily after ``as_of``.
        They are never written to the project dataset or model artifacts.

    Returns
    -------
    dict
        ``frame``: contract forecast columns, one row per horizon.
        ``model_name``: estimator class name, e.g. ``"LinearRegression"``.
        ``model_key``: registry key, e.g. ``"linear_regression"``.
        ``latency_ms``: inference time for this call (artifacts already loaded).
        ``origin``: ISO date of the latest observed week (forecast origin).
        ``overrides``: the what-if values actually applied.

    Raises
    ------
    ValueError
        For an unknown region, invalid horizon, out-of-range override, too
        little history, or non-finite input. The message is safe to show to a
        user; it never contains a traceback.
    """
    canonical = _canonical_region(region)
    wanted = _clean_horizons(horizons)
    applied = _clean_overrides(overrides)
    cutoff = _clean_as_of(as_of)

    bundle = _get_bundle()

    started = time.perf_counter()
    history = _region_history(bundle.weekly, canonical)
    if cutoff is not None:
        history = history.loc[history["date"] <= cutoff].copy()
        if history.empty:
            raise ValueError(
                f"No {canonical} history is available on or before {cutoff.date().isoformat()}."
            )
        if len(history) < MIN_HISTORY_WEEKS:
            raise ValueError(
                f"{canonical} has only {len(history)} weeks on or before the demo cutoff; "
                f"at least {MIN_HISTORY_WEEKS} are required."
            )
    if uploaded_weekly is not None:
        history_end = pd.Timestamp(history["date"].max())
        addition = validate_uploaded_weekly(uploaded_weekly, canonical, history_end)
        history = pd.concat([history, addition], ignore_index=True, sort=False)

    # What-if: replace the values of the last observed week before the same
    # feature builder / recursive path used by the batch forecast runs.
    if applied:
        last_index = history.index[-1]
        for key, value in applied.items():
            history.loc[last_index, key] = value

    try:
        rows = forecast_region(
            history,
            bundle.model,
            bundle.features,
            wanted,
            quantiles=bundle.quantiles,
            metrics_quantiles=bundle.metrics_quantiles,
        )
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - model errors stay human-readable
        raise ValueError(
            "The model could not produce a live forecast for "
            f"{canonical} ({type(exc).__name__}). Check the trained artifacts "
            "with `python3 -m src.train`."
        ) from exc

    frame = pd.DataFrame(rows)
    extra = [column for column in frame.columns if column not in REQUIRED_COLUMNS]
    frame = frame[REQUIRED_COLUMNS + extra].copy()
    for column in INT_COLUMNS:
        if column in frame.columns:
            frame[column] = frame[column].astype(int)
    for column in FLOAT_COLUMNS:
        if column in frame.columns:
            frame[column] = frame[column].astype(float)
    frame = frame.sort_values("horizon", kind="mergesort").reset_index(drop=True)
    frame = _validate_frame(frame, canonical, wanted)

    prepared = _prep_history(history)
    origin = pd.Timestamp(prepared["date"].iloc[-1]).date().isoformat()
    latency_ms = (time.perf_counter() - started) * 1000.0

    return {
        "frame": frame,
        "model_name": bundle.model_name,
        "model_key": bundle.model_key,
        "latency_ms": round(float(latency_ms), 2),
        "origin": origin,
        "overrides": dict(applied),
        "uploaded_rows": int(len(uploaded_weekly)) if uploaded_weekly is not None else 0,
    }
