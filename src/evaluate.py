"""Retrospective evaluation of the Philippine dengue early-warning system.

This module never trains a model. It reads the modelling artifacts
(``models/metrics.json`` and ``models/test_predictions.csv``) plus the cleaned
weekly panel and produces:

* ``reports/evaluation.md``          - the written analysis
* ``reports/tables/*.csv``           - every table shown in the report
* ``reports/figures/*.png``          - seven publication-style figures

All numbers are recomputed from the artifacts so a model refresh is picked up
automatically.  Reads are retried and the artifact hashes are checked again at
the end; if another agent rewrites an artifact mid-run the whole evaluation is
replayed against the new snapshot.

Usage:
    python3 -m src.evaluate
"""

from __future__ import annotations

import hashlib
import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from . import config
from .features import assign_segments

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
MODEL_ORDER = list(config.MODEL_NAMES) + ["naive_last_week"]
NAIVE = "naive_last_week"
ALERT_THRESHOLDS = (1.25, 1.50, 2.00)
PRIMARY_ALERT = 1.50
MET_VARS = list(config.MET_COLS)
MODEL_LABELS = dict(config.MODEL_LABELS)
MET_LABELS = {
    "rainfall": "Rainfall",
    "temperature": "Temperature",
    "humidity": "Specific humidity",
}
MODEL_COLORS = {
    "linear_regression": "#1f77b4",
    "random_forest": "#2ca02c",
    "gradient_boosting": "#ff7f0e",
    "naive_last_week": "#8c8c8c",
}
MODEL_SHORT = {
    "linear_regression": "Linear\nRegression",
    "random_forest": "Random\nForest",
    "gradient_boosting": "Gradient\nBoosting",
    "naive_last_week": "Naive\n(last week)",
}
C_BLUE = "#1f4e79"
C_ORANGE = "#d97706"
C_RED = "#b91c1c"


# --------------------------------------------------------------------------
# I/O helpers with retry and consistency checks
# --------------------------------------------------------------------------
def _read_bytes(path: Path, attempts: int = 6) -> bytes:
    """Read bytes, tolerating a concurrent writer for a few seconds."""
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            raw = path.read_bytes()
            if raw:
                return raw
        except OSError as exc:  # transient rename/lock on macOS
            last = exc
        time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Could not read {path} after {attempts} attempts") from last


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_json(path: Path, attempts: int = 6) -> tuple[dict[str, Any], str]:
    last: Exception | None = None
    for attempt in range(attempts):
        raw = _read_bytes(path)
        try:
            payload = json.loads(raw.decode("utf-8"))
            if isinstance(payload, dict) and payload:
                return payload, _digest(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            last = exc
        time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Could not parse {path}") from last


def _read_csv(path: Path, attempts: int = 6, **kwargs: Any) -> tuple[pd.DataFrame, str]:
    last: Exception | None = None
    for attempt in range(attempts):
        raw = _read_bytes(path)
        try:
            frame = pd.read_csv(BytesIO(raw), **kwargs)
            if not frame.empty:
                return frame, _digest(raw)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as exc:
            last = exc
        time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Could not parse {path}") from last


def load_artifacts() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Load the three inputs and return a snapshot fingerprint."""
    metrics, h_metrics = _read_json(config.METRICS_JSON)
    preds, h_preds = _read_csv(config.TEST_PREDICTIONS_CSV, parse_dates=["date"])
    weekly, h_weekly = _read_csv(config.REGIONAL_WEEKLY_CSV, parse_dates=["date"])

    required_preds = {"region", "year", "week", "date", "y_true"} | {
        f"y_pred_{name}" for name in MODEL_ORDER
    }
    missing = required_preds - set(preds.columns)
    if missing:
        raise ValueError(f"test_predictions.csv is missing columns: {sorted(missing)}")
    required_weekly = {"region", "year", "week", "date", "cases"} | set(MET_VARS)
    missing_w = required_weekly - set(weekly.columns)
    if missing_w:
        raise ValueError(f"regional_weekly.csv is missing columns: {sorted(missing_w)}")
    for key in ("models", "split", "best_model", "per_region"):
        if key not in metrics:
            raise ValueError(f"metrics.json is missing key: {key}")

    preds = preds.sort_values(["region", "date"]).reset_index(drop=True)
    weekly = weekly.sort_values(["region", "date"]).reset_index(drop=True)
    if preds[list(required_preds)].isna().any().any():
        raise ValueError("test_predictions.csv contains missing values")
    if not np.isfinite(preds[[f"y_pred_{n}" for n in MODEL_ORDER]].to_numpy()).all():
        raise ValueError("test_predictions.csv contains non-finite predictions")

    fingerprints = {
        "metrics.json": h_metrics,
        "test_predictions.csv": h_preds,
        "regional_weekly.csv": h_weekly,
    }
    return metrics, preds, weekly, fingerprints


def artifacts_unchanged(fingerprints: dict[str, str]) -> bool:
    paths = {
        "metrics.json": config.METRICS_JSON,
        "test_predictions.csv": config.TEST_PREDICTIONS_CSV,
        "regional_weekly.csv": config.REGIONAL_WEEKLY_CSV,
    }
    for name, expected in fingerprints.items():
        try:
            if _digest(_read_bytes(paths[name], attempts=1)) != expected:
                return False
        except RuntimeError:
            return False
    return True


# --------------------------------------------------------------------------
# Metric helpers
# --------------------------------------------------------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, R2 and sMAPE, matching the training implementation."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    denom = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - np.sum(err**2) / denom) if denom > 0 else float("nan")
    smape_den = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    smape = float(np.mean(np.abs(err) / np.clip(smape_den, 1e-6, None)) * 100.0)
    positive = y_true > 0
    mape = (
        float(np.mean(np.abs(err[positive] / y_true[positive])) * 100.0)
        if positive.any()
        else float("nan")
    )
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mape": mape,
        "smape": smape,
        "n_test": int(len(y_true)),
    }


def _spearman(x: pd.Series, y: pd.Series) -> float:
    """Spearman rho via ranks and a Pearson correlation (no scipy needed)."""
    if len(x) < 5 or x.nunique() < 3 or y.nunique() < 3:
        return float("nan")
    return float(x.rank().corr(y.rank()))


# --------------------------------------------------------------------------
# 1. Model comparison
# --------------------------------------------------------------------------
def build_model_comparison(preds: pd.DataFrame) -> pd.DataFrame:
    naive_rmse = regression_metrics(preds["y_true"], preds[f"y_pred_{NAIVE}"])["rmse"]
    rows = []
    for name in MODEL_ORDER:
        m = regression_metrics(preds["y_true"], preds[f"y_pred_{name}"])
        rows.append(
            {
                "model": name,
                "label": MODEL_LABELS.get(name, name),
                "mae": m["mae"],
                "rmse": m["rmse"],
                "r2": m["r2"],
                "mape": m["mape"],
                "smape": m["smape"],
                "n_test": m["n_test"],
                "rmse_improvement_vs_naive_pct": (1.0 - m["rmse"] / naive_rmse) * 100.0,
            }
        )
    return pd.DataFrame(rows)


def build_per_region(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for region in config.REGION_ORDER:
        sub = preds[preds["region"] == region]
        if sub.empty:
            continue
        row: dict[str, Any] = {
            "region": region,
            "region_name": config.REGION_NAMES.get(region, region),
            "n_test": int(len(sub)),
            "mean_cases": float(sub["y_true"].mean()),
        }
        for name in MODEL_ORDER:
            row[f"rmse_{name}"] = float(
                np.sqrt(np.mean((sub["y_true"] - sub[f"y_pred_{name}"]) ** 2))
            )
        candidates = {name: row[f"rmse_{name}"] for name in MODEL_ORDER}
        best = min(candidates, key=candidates.get)
        row["best_model"] = best
        row["best_label"] = MODEL_LABELS.get(best, best)
        row["best_rmse"] = candidates[best]
        row["winner_improvement_vs_naive_pct"] = (
            1.0 - candidates[best] / candidates[NAIVE]
        ) * 100.0
        row["smape_best"] = regression_metrics(
            sub["y_true"], sub[f"y_pred_{best}"]
        )["smape"]
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 2. Error diagnostics
# --------------------------------------------------------------------------
def _bin_metrics(frame: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for label, group in frame.groupby(group_col, observed=True, sort=True):
        y = group["y_true"].to_numpy()
        p = group["y_pred"].to_numpy()
        err = y - p
        smape_den = (np.abs(y) + np.abs(p)) / 2.0
        rows.append(
            {
                "bin": str(label),
                "n": int(len(group)),
                "mean_cases": float(np.mean(y)),
                "mae": float(np.mean(np.abs(err))),
                "rmse": float(np.sqrt(np.mean(err**2))),
                "bias": float(np.mean(err)),
                "smape": float(
                    np.mean(np.abs(err) / np.clip(smape_den, 1e-6, None)) * 100.0
                ),
            }
        )
    return pd.DataFrame(rows)


def build_error_diagnostics(
    preds: pd.DataFrame, best_model: str
) -> dict[str, Any]:
    frame = preds.copy()
    frame["y_pred"] = frame[f"y_pred_{best_model}"]
    frame["residual"] = frame["y_true"] - frame["y_pred"]
    frame["abs_error"] = frame["residual"].abs()
    frame["abs_pct_error"] = frame["abs_error"] / frame["y_true"] * 100.0

    resid = frame["residual"]
    summary = pd.DataFrame(
        {
            "statistic": [
                "n",
                "Mean residual (actual - predicted)",
                "Residual SD",
                "Residual skew",
                "P10 residual",
                "Median residual",
                "P90 residual",
                "Mean absolute error",
                "Median absolute error",
                "P90 absolute error",
                "Share |error| <= 50 cases (%)",
                "Share |error| <= 100 cases (%)",
            ],
            "value": [
                float(len(resid)),
                float(resid.mean()),
                float(resid.std(ddof=1)),
                float(resid.skew()),
                float(resid.quantile(0.10)),
                float(resid.median()),
                float(resid.quantile(0.90)),
                float(frame["abs_error"].mean()),
                float(frame["abs_error"].median()),
                float(frame["abs_error"].quantile(0.90)),
                float((frame["abs_error"] <= 50).mean() * 100.0),
                float((frame["abs_error"] <= 100).mean() * 100.0),
            ],
        }
    )

    # Absolute error and relative error by magnitude of the actual value.
    frame["actual_bin"] = pd.qcut(
        frame["y_true"].rank(method="first"),
        5,
        labels=["Q1 (smallest)", "Q2", "Q3", "Q4", "Q5 (largest)"],
    )
    by_actual = _bin_metrics(frame, "actual_bin")
    ranges = frame.groupby("actual_bin", observed=True)["y_true"].agg(["min", "max"])
    by_actual["actual_range"] = [
        f"{ranges.loc[row.bin, 'min']:.0f}–{ranges.loc[row.bin, 'max']:.0f}"
        for row in by_actual.itertuples()
    ]
    by_actual = by_actual[
        ["bin", "actual_range", "n", "mean_cases", "mae", "rmse", "bias", "smape"]
    ]

    # Region size tertiles: does the model struggle in small regions?
    region_mean = frame.groupby("region")["y_true"].mean()
    size_labels = pd.qcut(
        region_mean.rank(method="first"), 3, labels=["Small", "Medium", "Large"]
    )
    frame["region_size"] = frame["region"].map(size_labels)
    by_size = _bin_metrics(frame, "region_size")
    size_counts = frame.groupby("region_size", observed=True)["region"].nunique()
    by_size.insert(1, "regions", [int(size_counts.loc[b]) for b in by_size["bin"]])

    # Worst region-weeks.
    worst = frame.nlargest(15, "abs_error")[
        ["region", "date", "y_true", "y_pred", "residual", "abs_error", "abs_pct_error"]
    ].copy()
    worst = worst.sort_values(
        ["abs_error", "region", "date"], ascending=[False, True, True]
    ).reset_index(drop=True)
    worst["date"] = pd.to_datetime(worst["date"]).dt.strftime("%Y-%m-%d")
    worst["share_of_total_abs_error_pct"] = (
        worst["abs_error"] / frame["abs_error"].sum() * 100.0
    )

    # Lag-1 residual autocorrelation, computed only on consecutive weeks.
    auto_rows = []
    for region, group in frame.groupby("region"):
        group = group.sort_values("date").reset_index(drop=True)
        pairs = [
            (group.loc[i - 1, "residual"], group.loc[i, "residual"])
            for i in range(1, len(group))
            if (group.loc[i, "date"] - group.loc[i - 1, "date"]).days == 7
        ]
        if len(pairs) < 10:
            rho = float("nan")
        else:
            left, right = zip(*pairs)
            rho = _spearman(pd.Series(left), pd.Series(right))
        auto_rows.append(
            {"region": region, "n_pairs": len(pairs), "lag1_residual_corr": rho}
        )
    autocorr = pd.DataFrame(auto_rows)

    finite = autocorr["lag1_residual_corr"].dropna()
    z = np.arctanh(np.clip(finite.to_numpy(), -0.999, 0.999))
    pooled_rho = float(np.tanh(z.mean())) if len(z) else float("nan")
    auto_summary = {
        "mean_rho": float(finite.mean()) if len(finite) else float("nan"),
        "fisher_mean_rho": pooled_rho,
        "min_rho": float(finite.min()) if len(finite) else float("nan"),
        "max_rho": float(finite.max()) if len(finite) else float("nan"),
        "share_positive": float((finite > 0).mean()) if len(finite) else float("nan"),
        "max_region": (
            autocorr.loc[autocorr["lag1_residual_corr"].idxmax(), "region"]
            if len(finite)
            else ""
        ),
    }
    return {
        "frame": frame,
        "summary": summary,
        "by_actual": by_actual,
        "by_size": by_size,
        "worst": worst,
        "autocorr": autocorr,
        "auto_summary": auto_summary,
        "top15_share_pct": float(
            worst["abs_error"].sum() / frame["abs_error"].sum() * 100.0
        ),
    }


# --------------------------------------------------------------------------
# 3. Alert-system backtest
# --------------------------------------------------------------------------
def build_alert_frame(preds: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    """Attach the trailing 4-week average observed at each forecast origin."""
    w = weekly.sort_values(["region", "date"]).copy()
    w["trailing_avg4"] = w.groupby("region")["cases"].transform(
        lambda s: s.rolling(4, min_periods=4).mean()
    )
    frame = preds.merge(
        w[["region", "date", "trailing_avg4"]],
        on=["region", "date"],
        how="left",
        validate="one_to_one",
    )
    if frame["trailing_avg4"].isna().any():
        raise ValueError("Some forecast origins have no trailing 4-week average")
    # Never divide by zero; the minimum observed average is well above 1.
    frame["trailing_avg4"] = frame["trailing_avg4"].clip(lower=1.0)
    frame["actual_growth"] = frame["y_true"] / frame["trailing_avg4"] - 1.0
    for name in MODEL_ORDER:
        frame[f"growth_{name}"] = (
            frame[f"y_pred_{name}"] / frame["trailing_avg4"] - 1.0
        )
    return frame


def _alert_stats(
    frame: pd.DataFrame, model: str, multiplier: float
) -> dict[str, Any]:
    threshold = multiplier - 1.0
    event = frame["actual_growth"] >= threshold
    alert = frame[f"growth_{model}"] >= threshold
    tp = int((event & alert).sum())
    fp = int((~event & alert).sum())
    fn = int((event & ~alert).sum())
    tn = int((~event & ~alert).sum())
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if np.isfinite(precision) and np.isfinite(recall) and (precision + recall)
        else float("nan")
    )
    base_rate = float(event.mean())
    alert_rate = float(alert.mean())
    return {
        "model": model,
        "model_label": MODEL_LABELS.get(model, model),
        "threshold_multiplier": float(multiplier),
        "threshold_growth_pct": float(threshold * 100.0),
        "n": int(len(frame)),
        "events": int(event.sum()),
        "base_rate_pct": base_rate * 100.0,
        "alerts": int(alert.sum()),
        "alert_rate_pct": alert_rate * 100.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision_pct": precision * 100.0,
        "recall_pct": recall * 100.0,
        "f1": f1,
        "lift": precision / base_rate if base_rate > 0 else float("nan"),
        "accuracy_pct": (tp + tn) / len(frame) * 100.0,
        "specificity_pct": (
            tn / (tn + fp) * 100.0 if (tn + fp) else float("nan")
        ),
    }


def build_alert_analysis(
    alert_frame: pd.DataFrame, best_model: str
) -> dict[str, Any]:
    rows = []
    for multiplier in ALERT_THRESHOLDS:
        for model in (best_model, NAIVE):
            rows.append(_alert_stats(alert_frame, model, multiplier))
    summary = pd.DataFrame(rows)

    primary = _alert_stats(alert_frame, best_model, PRIMARY_ALERT)
    confusion = pd.DataFrame(
        [
            [primary["tn"], primary["fp"]],
            [primary["fn"], primary["tp"]],
        ],
        index=["No surge", "Surge"],
        columns=["No alert", "Alert"],
    )
    confusion.index.name = "actual"
    confusion.columns.name = "predicted"

    # Per-region detail at the primary threshold.
    threshold = PRIMARY_ALERT - 1.0
    per_region_rows = []
    for region, group in alert_frame.groupby("region"):
        event = group["actual_growth"] >= threshold
        alert = group[f"growth_{best_model}"] >= threshold
        tp = int((event & alert).sum())
        fp = int((~event & alert).sum())
        fn = int((event & ~alert).sum())
        per_region_rows.append(
            {
                "region": region,
                "n": int(len(group)),
                "events": int(event.sum()),
                "event_rate_pct": float(event.mean() * 100.0),
                "alerts": int(alert.sum()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision_pct": tp / (tp + fp) * 100.0 if (tp + fp) else np.nan,
                "recall_pct": tp / (tp + fn) * 100.0 if (tp + fn) else np.nan,
            }
        )
    per_region = pd.DataFrame(per_region_rows)

    return {
        "frame": alert_frame,
        "summary": summary,
        "primary": primary,
        "confusion": confusion,
        "per_region": per_region,
    }


# --------------------------------------------------------------------------
# 4. Weather relationship
# --------------------------------------------------------------------------
def build_weather_analysis(weekly: pd.DataFrame) -> dict[str, Any]:
    """Lagged within-region Spearman correlations, pooled with Fisher z."""
    w = assign_segments(weekly)
    lags = list(range(13))
    records = []

    for region, group in w.groupby("region", sort=False):
        group = group.sort_values("date").copy()
        for var in MET_VARS:
            for lag in lags:
                shifted = group.groupby("segment")[var].shift(lag)
                pair = pd.DataFrame(
                    {"cases": group["cases"].to_numpy(), "weather": shifted.to_numpy()}
                ).dropna()
                if len(pair) < 20:
                    rho = float("nan")
                else:
                    rho = _spearman(pair["cases"], pair["weather"])
                records.append(
                    {
                        "region": region,
                        "variable": var,
                        "lag": lag,
                        "rho": rho,
                        "n": int(len(pair)),
                    }
                )

    long = pd.DataFrame(records)

    pooled_rows = []
    for var in MET_VARS:
        for lag in lags:
            sub = long[(long["variable"] == var) & (long["lag"] == lag)]
            rho = sub["rho"].dropna().to_numpy()
            if len(rho) == 0:
                continue
            z = np.arctanh(np.clip(rho, -0.999, 0.999))
            z_mean = float(z.mean())
            se = float(z.std(ddof=1) / np.sqrt(len(z))) if len(z) > 1 else 0.0
            pooled_rows.append(
                {
                    "variable": var,
                    "lag": lag,
                    "pooled_rho": float(np.tanh(z_mean)),
                    "ci_low": float(np.tanh(z_mean - 1.96 * se)),
                    "ci_high": float(np.tanh(z_mean + 1.96 * se)),
                    "n_regions": int(len(rho)),
                    "regions_positive": int((rho > 0).sum()),
                    "rho_q25": float(np.quantile(rho, 0.25)),
                    "rho_q75": float(np.quantile(rho, 0.75)),
                    "n_obs": int(sub["n"].sum()),
                }
            )
    pooled = pd.DataFrame(pooled_rows)

    best_rows = []
    for var in MET_VARS:
        sub = pooled[pooled["variable"] == var]
        best = sub.loc[sub["pooled_rho"].abs().idxmax()]
        best_rows.append(best.to_dict())
    best_by_variable = pd.DataFrame(best_rows)
    best_by_variable["at_window_edge"] = best_by_variable["lag"] == max(lags)

    region_rows = []
    for region in config.REGION_ORDER:
        row: dict[str, Any] = {"region": region}
        for var in MET_VARS:
            sub = long[(long["region"] == region) & (long["variable"] == var)]
            sub = sub.dropna(subset=["rho"])
            if sub.empty:
                row[f"{var}_lag"] = np.nan
                row[f"{var}_rho"] = np.nan
            else:
                best = sub.loc[sub["rho"].abs().idxmax()]
                row[f"{var}_lag"] = int(best["lag"])
                row[f"{var}_rho"] = float(best["rho"])
        region_rows.append(row)
    by_region = pd.DataFrame(region_rows)

    return {
        "long": long,
        "pooled": pooled,
        "best_by_variable": best_by_variable,
        "by_region": by_region,
    }


# --------------------------------------------------------------------------
# 5. Seasonality
# --------------------------------------------------------------------------
def build_seasonality(
    weekly: pd.DataFrame,
) -> dict[str, Any]:
    overall_mean = float(weekly["cases"].mean())
    stats = (
        weekly.groupby("week")["cases"]
        .agg(
            count="size",
            mean="mean",
            median="median",
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75),
        )
        .reindex(range(1, 53))
    )
    stats["seasonal_index"] = stats["mean"] / overall_mean
    stats.index.name = "iso_week"

    peak_week = int(stats["mean"].idxmax())
    trough_week = int(stats["mean"].idxmin())
    peak_weeks = stats["mean"].nlargest(5)
    trough_weeks = stats["mean"].nsmallest(5)

    last_date = pd.Timestamp(weekly["date"].max())
    horizon_rows = []
    for h in config.HORIZONS:
        target = last_date + pd.Timedelta(days=7 * h)
        iso = target.isocalendar()
        week = int(iso.week)
        horizon_rows.append(
            {
                "horizon": int(h),
                "date": target.strftime("%Y-%m-%d"),
                "iso_year": int(iso.year),
                "iso_week": week,
                "seasonal_mean": float(stats.loc[week, "mean"]),
                "seasonal_median": float(stats.loc[week, "median"]),
                "seasonal_index": float(stats.loc[week, "seasonal_index"]),
            }
        )
    horizon = pd.DataFrame(horizon_rows)
    delta = float(
        horizon["seasonal_index"].iloc[-1] - horizon["seasonal_index"].iloc[0]
    )
    phase = "falling" if delta < 0 else "rising"
    phase_change_pct = (
        (horizon["seasonal_index"].iloc[-1] / horizon["seasonal_index"].iloc[0] - 1.0)
        * 100.0
        if horizon["seasonal_index"].iloc[0] != 0
        else float("nan")
    )

    # How often does week 4 sit below week 1 within the same region-year?
    pivot = weekly.pivot_table(
        index=["region", "year"], columns="week", values="cases", aggfunc="mean"
    )
    if 1 in pivot.columns and 4 in pivot.columns:
        ratios = (pivot[4] / pivot[1]).replace([np.inf, -np.inf], np.nan).dropna()
        median_ratio = float(ratios.median())
        share_declining = float((ratios < 1).mean())
        n_region_years = int(len(ratios))
    else:
        median_ratio = float("nan")
        share_declining = float("nan")
        n_region_years = 0

    return {
        "stats": stats,
        "overall_mean": overall_mean,
        "peak_week": peak_week,
        "trough_week": trough_week,
        "peak_weeks": peak_weeks,
        "trough_weeks": trough_weeks,
        "horizon": horizon,
        "phase": phase,
        "phase_change_pct": phase_change_pct,
        "median_w4_w1_ratio": median_ratio,
        "share_region_years_w4_below_w1": share_declining,
        "n_region_years": n_region_years,
    }


# --------------------------------------------------------------------------
# 6. Calibration
# --------------------------------------------------------------------------
def build_calibration(
    preds: pd.DataFrame, best_model: str
) -> dict[str, Any]:
    frame = preds.copy()
    frame["y_pred"] = frame[f"y_pred_{best_model}"]
    frame["pred_rank"] = frame["y_pred"].rank(method="first")
    frame["decile"] = pd.qcut(
        frame["pred_rank"], 10, labels=[f"D{i}" for i in range(1, 11)]
    )

    deciles = (
        frame.groupby("decile", observed=True)
        .agg(n=("y_true", "size"), mean_pred=("y_pred", "mean"), mean_actual=("y_true", "mean"))
        .reset_index()
    )
    deciles["difference"] = deciles["mean_actual"] - deciles["mean_pred"]
    deciles["ratio"] = deciles["mean_actual"] / deciles["mean_pred"]

    slope, intercept = np.polyfit(frame["y_pred"], frame["y_true"], 1)
    r2 = float(np.corrcoef(frame["y_pred"], frame["y_true"])[0, 1] ** 2)

    pred_c = frame["y_pred"] - frame.groupby("region")["y_pred"].transform("mean")
    true_c = frame["y_true"] - frame.groupby("region")["y_true"].transform("mean")
    slope_w, intercept_w = np.polyfit(pred_c, true_c, 1)
    if abs(intercept_w) < 1e-9:
        intercept_w = 0.0
    r2_w = float(np.corrcoef(pred_c, true_c)[0, 1] ** 2)

    summary = pd.DataFrame(
        {
            "scope": ["Pooled (all region-weeks)", "Within region (centred)"],
            "slope": [float(slope), float(slope_w)],
            "intercept": [float(intercept), float(intercept_w)],
            "r2": [r2, r2_w],
            "mean_predicted": [float(frame["y_pred"].mean()), float(pred_c.mean())],
            "mean_actual": [float(frame["y_true"].mean()), float(true_c.mean())],
            "actual_over_predicted": [
                float(frame["y_true"].mean() / frame["y_pred"].mean()),
                np.nan,  # centred means are zero by construction
            ],
        }
    )
    return {"frame": frame, "deciles": deciles, "summary": summary}


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _save(fig: plt.Figure, name: str) -> Path:
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURE_DIR / name
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def fig_model_comparison(comp: pd.DataFrame, test_label: str) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.3))
    panels = [
        ("rmse", "RMSE (cases per week)"),
        ("mae", "MAE (cases per week)"),
        ("smape", "sMAPE (%)"),
    ]
    for ax, (key, label) in zip(axes, panels):
        values = comp[key].to_numpy()
        colors = [MODEL_COLORS[m] for m in comp["model"]]
        bars = ax.bar(range(len(comp)), values, color=colors, edgecolor="white", linewidth=1)
        best_idx = int(np.argmin(values))
        bars[best_idx].set_edgecolor("black")
        bars[best_idx].set_linewidth(1.8)
        naive_value = float(comp.loc[comp["model"] == NAIVE, key].iloc[0])
        ax.axhline(naive_value, color="#444444", linestyle="--", linewidth=1.1)
        ax.set_xticks(range(len(comp)))
        ax.set_xticklabels([MODEL_SHORT[m] for m in comp["model"]], fontsize=8)
        ax.set_ylabel(label)
        ax.set_title(label.replace(" (cases per week)", ""))
        ax.grid(axis="y", color="#dddddd", linewidth=0.7, alpha=0.9)
        ax.set_axisbelow(True)
        ax.set_ylim(0, values.max() * 1.18)
        for i, value in enumerate(values):
            if key == "rmse":
                text = f"{value:.1f}"
                if comp.iloc[i]["model"] != NAIVE:
                    text += (
                        f"\n({comp.iloc[i]['rmse_improvement_vs_naive_pct']:+.1f}%)"
                    )
            elif key == "mae":
                text = f"{value:.1f}"
            else:
                text = f"{value:.2f}"
            ax.text(i, value + values.max() * 0.015, text, ha="center", va="bottom", fontsize=7.5)
        ax.text(
            0.02,
            0.96,
            "dashed line = naive persistence",
            transform=ax.transAxes,
            fontsize=7.8,
            color="#444444",
            va="top",
        )
    fig.suptitle(
        "Philippines dengue EWS — test-set model comparison\n"
        f"17 regions · {test_label} · one-week-ahead forecasts",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.015,
        "Black outline = best value in each panel; dashed line = naive persistence.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.90))
    return _save(fig, "model_comparison.png")


def fig_per_region(per_region: pd.DataFrame, best_model: str) -> Path:
    order = per_region.sort_values(f"rmse_{best_model}", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(13, 10))
    y = np.arange(len(order))
    height = 0.20
    offset = {
        name: (i - (len(MODEL_ORDER) - 1) / 2) * height
        for i, name in enumerate(MODEL_ORDER)
    }
    for name in MODEL_ORDER:
        ax.barh(
            y + offset[name],
            order[f"rmse_{name}"],
            height=height,
            color=MODEL_COLORS[name],
            label=MODEL_LABELS.get(name, name),
            edgecolor="white",
            linewidth=0.4,
        )
    for i, row in order.iterrows():
        winner = row["best_model"]
        ax.scatter(
            row[f"rmse_{winner}"],
            i + offset[winner],
            s=34,
            color="black",
            zorder=5,
            marker="o",
            linewidths=0,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(order["region"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE (cases per week)")
    ax.set_title(
        "Per-region RMSE by model — 17 Philippine regions\n"
        "Test period 2024–2025; black dot marks the best model for each region",
        fontsize=12,
    )
    ax.grid(axis="x", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="o", color="black", linestyle="None", markersize=5))
    labels.append("Best model in region")
    ax.legend(handles, labels, loc="lower right", fontsize=8.5, framealpha=0.95)
    fig.tight_layout()
    return _save(fig, "per_region_rmse.png")


def fig_residuals(
    diag: dict[str, Any],
    best_model: str,
    test_label: str,
) -> Path:
    frame = diag["frame"]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10))
    ax = axes[0, 0]
    ax.hist(frame["residual"], bins=55, color="#4c78a8", edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="black", linewidth=1)
    ax.axvline(frame["residual"].mean(), color=C_ORANGE, linewidth=1.4, linestyle="--")
    ax.set_xlabel("Residual (actual - predicted cases)")
    ax.set_ylabel("Region-weeks")
    ax.set_title("Residual distribution")
    ax.text(
        0.97,
        0.95,
        f"mean {frame['residual'].mean():.1f}\nSD {frame['residual'].std():.1f}\n"
        f"skew {frame['residual'].skew():.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"),
    )

    ax = axes[0, 1]
    ax.scatter(
        frame["y_true"].clip(lower=1),
        frame["residual"],
        s=9,
        alpha=0.35,
        color="#4c78a8",
        linewidths=0,
    )
    ax.axhline(0, color="black", linewidth=1)
    frame["_actual_decile"] = pd.qcut(frame["y_true"].rank(method="first"), 10, labels=False)
    binned = frame.groupby("_actual_decile").agg(
        actual=("y_true", "mean"), residual=("residual", "mean")
    )
    ax.plot(binned["actual"], binned["residual"], color=C_ORANGE, marker="o", linewidth=1.6)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Actual next-week cases (log scale)")
    ax.set_ylabel("Residual")
    ax.set_title("Residual vs case magnitude")
    ax.text(
        0.02,
        0.05,
        "orange: mean residual by actual-value decile",
        transform=ax.transAxes,
        fontsize=8,
        color=C_ORANGE,
    )

    ax = axes[1, 0]
    by_actual = diag["by_actual"]
    x = np.arange(len(by_actual))
    ax.bar(x, by_actual["rmse"], color="#4c78a8", width=0.62, label="RMSE (left)")
    ax.set_xticks(x)
    ax.set_xticklabels([b.split(" (")[0] for b in by_actual["bin"]])
    ax.set_xlabel("Quintile of actual next-week cases (smallest → largest)")
    ax.set_ylabel("RMSE (cases)")
    ax.set_title("Absolute vs relative error (bars: RMSE; line: sMAPE)")
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_ylim(0, by_actual["rmse"].max() * 1.35)
    ax2 = ax.twinx()
    ax2.plot(x, by_actual["smape"], color=C_ORANGE, marker="o", linewidth=1.8, label="sMAPE (right)")
    ax2.set_ylabel("sMAPE (%)", color=C_ORANGE)
    ax2.tick_params(axis="y", colors=C_ORANGE)
    ax2.spines["right"].set_visible(True)

    ax = axes[1, 1]
    auto = diag["autocorr"].sort_values("lag1_residual_corr").reset_index(drop=True)
    colors = [C_RED if v > 0 else "#4c78a8" for v in auto["lag1_residual_corr"]]
    ax.bar(range(len(auto)), auto["lag1_residual_corr"], color=colors, width=0.7)
    ax.axhline(0, color="black", linewidth=1)
    mean_rho = diag["auto_summary"]["mean_rho"]
    ax.axhline(mean_rho, color=C_ORANGE, linestyle="--", linewidth=1.2)
    ax.set_xticks(range(len(auto)))
    ax.set_xticklabels(auto["region"], rotation=90, fontsize=7)
    ax.set_ylabel("Lag-1 residual correlation")
    ax.set_title("Residual autocorrelation by region")
    ax.set_ylim(-0.55, 0.55)
    ax.text(
        0.02,
        0.05,
        f"mean {mean_rho:+.2f}; range {auto['lag1_residual_corr'].min():+.2f} to "
        f"{auto['lag1_residual_corr'].max():+.2f}",
        transform=ax.transAxes,
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"),
    )

    fig.suptitle(
        f"Philippines dengue EWS — error diagnostics for {MODEL_LABELS.get(best_model, best_model)}\n"
        f"17 regions · {test_label} · one-week-ahead forecasts",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, "residuals.png")


def fig_seasonal(season: dict[str, Any]) -> Path:
    stats = season["stats"]
    weeks = stats.index.to_numpy()
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.fill_between(
        weeks,
        stats["q25"],
        stats["q75"],
        color="#9ecae1",
        alpha=0.35,
        label="IQR across region-weeks",
    )
    ax.plot(weeks, stats["mean"], color=C_BLUE, linewidth=2.6, label="Mean cases")
    ax.plot(
        weeks,
        stats["median"],
        color=C_ORANGE,
        linewidth=1.9,
        linestyle="--",
        label="Median cases",
    )
    ax.axvspan(0.5, 4.5, color=C_RED, alpha=0.08)
    ax.text(
        2.5,
        stats["mean"].max() * 1.02,
        "2026 forecast\nhorizon W1–W4",
        ha="center",
        va="top",
        fontsize=8.5,
        color=C_RED,
    )
    peak = season["peak_week"]
    trough = season["trough_week"]
    ax.annotate(
        f"Peak W{peak}\n{stats.loc[peak, 'mean']:.0f} cases",
        xy=(peak, stats.loc[peak, "mean"]),
        xytext=(peak + 2.5, stats.loc[peak, "mean"] * 1.08),
        arrowprops=dict(arrowstyle="->", color="#333333"),
        fontsize=9,
    )
    ax.annotate(
        f"Trough W{trough}\n{stats.loc[trough, 'mean']:.0f} cases",
        xy=(trough, stats.loc[trough, "mean"]),
        xytext=(trough + 2.5, stats.loc[trough, "mean"] * 0.72),
        arrowprops=dict(arrowstyle="->", color="#333333"),
        fontsize=9,
    )
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52])
    ax.set_xlabel("ISO week")
    ax.set_ylabel("Weekly dengue cases per region")
    ax.set_title(
        "Seasonal pattern — weekly dengue cases by ISO week, Philippines 2016–2025\n"
        "17 regions, 8 surveillance years (2020–2021 gap excluded)",
        fontsize=12,
    )
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_xlim(0.5, 52.5)
    ax.set_ylim(0, stats["q75"].max() * 1.18)
    fig.tight_layout()
    return _save(fig, "seasonal_pattern.png")


def fig_weather(weather: dict[str, Any]) -> Path:
    long = weather["long"]
    pooled = weather["pooled"]
    fig = plt.figure(figsize=(16, 9.6))
    gs = fig.add_gridspec(
        2,
        4,
        height_ratios=(4.2, 1.35),
        width_ratios=(1, 1, 1, 0.035),
        hspace=0.30,
        wspace=0.16,
    )
    for j, var in enumerate(MET_VARS):
        ax = fig.add_subplot(gs[0, j])
        matrix = (
            long[long["variable"] == var]
            .pivot(index="region", columns="lag", values="rho")
            .reindex(config.REGION_ORDER)
        )
        im = ax.imshow(
            matrix.to_numpy(),
            aspect="auto",
            cmap="RdBu_r",
            vmin=-0.8,
            vmax=0.8,
            interpolation="nearest",
        )
        ax.set_xticks(range(0, 13, 2))
        ax.set_xticklabels(range(0, 13, 2), fontsize=8)
        ax.set_yticks(range(len(config.REGION_ORDER)))
        if j == 0:
            ax.set_yticklabels(config.REGION_ORDER, fontsize=7.5)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Weather lag (weeks)")
        if j == 0:
            ax.set_ylabel("Region (north → south)")
        ax.set_title(MET_LABELS[var], fontsize=11)

        ax2 = fig.add_subplot(gs[1, j])
        sub = pooled[pooled["variable"] == var].sort_values("lag")
        ax2.fill_between(
            sub["lag"], sub["ci_low"], sub["ci_high"], color="#9ecae1", alpha=0.35
        )
        ax2.plot(sub["lag"], sub["pooled_rho"], color=C_BLUE, marker="o", linewidth=1.8)
        ax2.axhline(0, color="#555555", linewidth=0.9, linestyle=":")
        ax2.set_xticks(range(0, 13, 2))
        ax2.set_xlabel("Lag (weeks)", fontsize=8)
        ax2.set_ylabel("Pooled rho", fontsize=8)
        ax2.tick_params(labelsize=8)
        best = sub.loc[sub["pooled_rho"].abs().idxmax()]
        ax2.set_title(
            f"Pooled: peak |rho| {best['pooled_rho']:+.2f} at lag {int(best['lag'])}w",
            fontsize=8.5,
        )
        ax2.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax2.set_axisbelow(True)

    cax = fig.add_subplot(gs[0, 3])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Spearman rho (blue = negative, red = positive)", fontsize=9)
    fig.suptitle(
        "Weather–dengue cross-correlation — within-region Spearman rho by lag\n"
        "Philippines, 17 regions, 2016–2025; top: each region, bottom: Fisher-z pooled "
        "(shaded = 95% across-region interval)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.subplots_adjust(top=0.88)
    return _save(fig, "weather_crosscorrelation.png")


def fig_calibration(
    calibration: dict[str, Any], best_model: str, test_label: str
) -> Path:
    deciles = calibration["deciles"]
    frame = calibration["frame"]
    summary = calibration["summary"]
    raw = summary.iloc[0]
    within = summary.iloc[1]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    ax = axes[0]
    lim = max(deciles["mean_pred"].max(), deciles["mean_actual"].max()) * 1.06
    ax.plot([0, lim], [0, lim], color="#555555", linestyle="--", linewidth=1, label="Perfect calibration")
    ax.plot(
        deciles["mean_pred"],
        deciles["mean_actual"],
        color=C_BLUE,
        marker="o",
        linewidth=1.8,
        markersize=6,
        label="Decile mean",
    )
    for row in deciles.itertuples():
        if int(row.decile[1:]) in (1, 5, 10):
            ax.annotate(
                row.decile,
                (row.mean_pred, row.mean_actual),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
                color="#333333",
            )
    ax.set_xlabel("Mean predicted cases")
    ax.set_ylabel("Mean actual cases")
    ax.set_title("Calibration by decile of predicted cases")
    ax.grid(color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.text(
        0.03,
        0.97,
        f"slope {raw['slope']:.3f}\nintercept {raw['intercept']:.2f}\nR² {raw['r2']:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc"),
    )
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[1]
    ax.scatter(
        frame["y_pred"].clip(lower=0.5),
        frame["y_true"].clip(lower=0.5),
        s=9,
        alpha=0.28,
        color="#4c78a8",
        linewidths=0,
    )
    upper = max(frame["y_true"].max(), frame["y_pred"].max()) * 1.1
    ax.plot([0.5, upper], [0.5, upper], color="#555555", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Predicted cases (log scale)")
    ax.set_ylabel("Actual cases (log scale)")
    ax.set_title("Prediction scatter (log–log)")
    ax.grid(color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.text(
        0.03,
        0.97,
        f"within-region slope {within['slope']:.3f}\n"
        f"within-region R² {within['r2']:.3f}\n"
        f"mean actual / mean predicted {raw['actual_over_predicted']:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc"),
    )
    fig.suptitle(
        f"Philippines dengue EWS — calibration of {MODEL_LABELS.get(best_model, best_model)}\n"
        f"17 regions · {test_label} · one-week-ahead forecasts",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return _save(fig, "calibration.png")


def fig_alert(
    alert: dict[str, Any], best_model: str, test_label: str
) -> Path:
    conf = alert["confusion"]
    primary = alert["primary"]
    summary = alert["summary"]
    sub = summary[summary["model"] == best_model].sort_values("threshold_multiplier")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    ax = axes[0]
    values = conf.to_numpy()
    im = ax.imshow(values, cmap="Blues", vmin=0, vmax=values.max() * 1.05)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No alert", "Alert"])
    ax.set_yticklabels(["No surge", "Surge"])
    ax.set_xlabel("Predicted alert")
    ax.set_ylabel("Actual event")
    row_sums = values.sum(axis=1, keepdims=True)
    for i in range(2):
        for j in range(2):
            count = int(values[i, j])
            share = count / row_sums[i, 0] * 100.0 if row_sums[i, 0] else 0.0
            color = "white" if count > values.max() * 0.55 else "black"
            ax.text(
                j,
                i,
                f"{count}\n({share:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )
    ax.set_title(
        f"Confusion matrix at {PRIMARY_ALERT:.2f}× surge threshold\n"
        f"precision {primary['precision_pct']:.1f}% · recall {primary['recall_pct']:.1f}% · "
        f"F1 {primary['f1']:.2f}"
    )
    fig.colorbar(im, ax=ax, shrink=0.8, label="Region-weeks")

    ax = axes[1]
    x = np.arange(len(sub))
    width = 0.26
    ax.bar(x - width, sub["precision_pct"] / 100, width, color="#1f77b4", label="Precision")
    ax.bar(x, sub["recall_pct"] / 100, width, color="#2ca02c", label="Recall")
    ax.bar(x + width, sub["f1"], width, color="#ff7f0e", label="F1")
    base_rate = sub["base_rate_pct"].to_numpy() / 100
    ax.scatter(
        x,
        base_rate,
        marker="_",
        s=420,
        color=C_RED,
        linewidths=2.2,
        label="Base rate",
        zorder=5,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            f"{row.threshold_multiplier:.2f}×\n{row.events} events"
            for row in sub.itertuples()
        ]
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_xlabel("Surge threshold (actual growth vs trailing 4-week average)")
    ax.set_title("Alert skill vs threshold")
    ax.grid(axis="y", color="#dddddd", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8.5)
    for i, row in enumerate(sub.itertuples()):
        ax.text(i - width, row.precision_pct / 100 + 0.02, f"{row.precision_pct / 100:.2f}", ha="center", fontsize=7.5)
        ax.text(i, row.recall_pct / 100 + 0.02, f"{row.recall_pct / 100:.2f}", ha="center", fontsize=7.5)
        ax.text(i + width, row.f1 + 0.02, f"{row.f1:.2f}", ha="center", fontsize=7.5)

    fig.suptitle(
        f"Philippines dengue EWS — would the warning have fired?\n"
        f"{MODEL_LABELS.get(best_model, best_model)} · 17 regions · {test_label}",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return _save(fig, "alert_confusion.png")


# --------------------------------------------------------------------------
# Report helpers
# --------------------------------------------------------------------------
def md_table(df: pd.DataFrame, fmt: dict[str, str] | None = None) -> str:
    """Render a small DataFrame as a GitHub Markdown table."""
    fmt = fmt or {}
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            value = row[col]
            if pd.isna(value):
                text = "—"
            elif isinstance(value, (float, np.floating)):
                text = format(float(value), fmt.get(col, ".2f"))
            elif isinstance(value, (bool, np.bool_)):
                text = "yes" if value else "no"
            elif isinstance(value, (int, np.integer)):
                text = str(int(value))
            else:
                text = str(value)
            cells.append(text.replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(ctx: dict[str, Any]) -> str:
    """Assemble ``reports/evaluation.md`` from computed tables."""
    comp = ctx["comparison"]
    per_region = ctx["per_region"]
    best_name = ctx["best_model"]
    best_label = MODEL_LABELS.get(best_name, best_name)
    best = comp[comp["model"] == best_name].iloc[0]
    naive = comp[comp["model"] == NAIVE].iloc[0]
    wins = int((per_region["best_model"] == best_name).sum())
    naive_wins = per_region.loc[per_region["best_model"] == NAIVE, "region"].tolist()
    rf_wins = per_region.loc[per_region["best_model"] == "random_forest", "region"].tolist()
    diag = ctx["diagnostics"]
    alert = ctx["alert"]
    primary = alert["primary"]
    alert_rows = alert["summary"][alert["summary"]["model"] == best_name].sort_values(
        "threshold_multiplier"
    )
    naive_primary = alert["summary"][
        (alert["summary"]["model"] == NAIVE)
        & (alert["summary"]["threshold_multiplier"] == PRIMARY_ALERT)
    ].iloc[0]
    weather = ctx["weather"]
    best_weather = weather["best_by_variable"].set_index("variable")
    season = ctx["seasonality"]
    calibration = ctx["calibration"]
    cal_summary = calibration["summary"]
    raw_cal = cal_summary.iloc[0]
    within_cal = cal_summary.iloc[1]
    auto = diag["auto_summary"]
    metrics = ctx["metrics"]
    split = metrics["split"]
    validation = metrics.get("validation", {})
    val_models = validation.get("models", {})
    val_window = validation.get("window", {})
    val_rmse = float(val_models.get(best_name, {}).get("rmse", np.nan))
    val_rmse_text = f"{val_rmse:.2f}" if np.isfinite(val_rmse) else "not recorded"
    test_label = f"{split['test_start']} to {split['test_end']}"
    n_test = int(len(ctx["preds"]))
    horizon = season["horizon"]
    h_first = horizon.iloc[0]
    h_last = horizon.iloc[-1]
    horizon_weeks = ", ".join(
        f"W{int(r.iso_week)}" for r in horizon.itertuples()
    )
    top_actual = diag["by_actual"].iloc[0]
    large_actual = diag["by_actual"].iloc[-1]
    small_size = diag["by_size"].iloc[0]
    large_size = diag["by_size"].iloc[-1]
    negative_rain_regions = int((weather["by_region"]["rainfall_rho"] < 0).sum())
    smape_winner_name = comp.loc[comp["smape"].idxmin(), "model"]
    smape_winner_value = float(comp.loc[comp["model"] == smape_winner_name, "smape"].iloc[0])
    mape_winner_name = comp.loc[comp["mape"].idxmin(), "model"]
    mape_winner_value = float(comp.loc[comp["model"] == mape_winner_name, "mape"].iloc[0])
    ml_wins = per_region[per_region["best_model"] != NAIVE].copy()
    rf = comp[comp["model"] == "random_forest"].iloc[0]
    gb = comp[comp["model"] == "gradient_boosting"].iloc[0]
    if not ml_wins.empty:
        narrow = ml_wins.loc[ml_wins["winner_improvement_vs_naive_pct"].idxmin()]
        narrowest_text = (
            f"the margin over persistence is narrowest in {narrow['region']} "
            f"({narrow['winner_improvement_vs_naive_pct']:.1f}%)"
        )
    else:
        narrowest_text = "there are no model-based regional wins"
    naive_f1_text = (
        f"{naive_primary['f1']:.2f}"
        if np.isfinite(naive_primary["f1"])
        else "undefined"
    )
    naive_precision_text = (
        f"{naive_primary['precision_pct']:.1f}%"
        if np.isfinite(naive_primary["precision_pct"])
        else "undefined"
    )
    naive_recall_text = (
        f"{naive_primary['recall_pct']:.1f}%"
        if np.isfinite(naive_primary["recall_pct"])
        else "undefined"
    )

    comp_display = comp[
        [
            "label",
            "mae",
            "rmse",
            "r2",
            "mape",
            "smape",
            "rmse_improvement_vs_naive_pct",
            "n_test",
        ]
    ].rename(
        columns={
            "label": "Model",
            "mae": "MAE",
            "rmse": "RMSE",
            "r2": "R²",
            "mape": "MAPE (%)",
            "smape": "sMAPE (%)",
            "rmse_improvement_vs_naive_pct": "RMSE vs naive (%)",
            "n_test": "n",
        }
    )
    per_region_display = per_region[
        [
            "region",
            "mean_cases",
            "rmse_linear_regression",
            "rmse_random_forest",
            "rmse_gradient_boosting",
            "rmse_naive_last_week",
            "best_label",
            "winner_improvement_vs_naive_pct",
        ]
    ].rename(
        columns={
            "region": "Region",
            "mean_cases": "Mean cases",
            "rmse_linear_regression": "LR RMSE",
            "rmse_random_forest": "RF RMSE",
            "rmse_gradient_boosting": "GB RMSE",
            "rmse_naive_last_week": "Naive RMSE",
            "best_label": "Winner",
            "winner_improvement_vs_naive_pct": "Best vs naive (%)",
        }
    )

    alert_display = alert_rows[
        [
            "threshold_multiplier",
            "events",
            "base_rate_pct",
            "alerts",
            "tp",
            "fp",
            "fn",
            "precision_pct",
            "recall_pct",
            "f1",
        ]
    ].rename(
        columns={
            "threshold_multiplier": "Surge threshold (×)",
            "events": "Events",
            "base_rate_pct": "Base rate (%)",
            "alerts": "Alerts",
            "tp": "TP",
            "fp": "FP",
            "fn": "FN",
            "precision_pct": "Precision (%)",
            "recall_pct": "Recall (%)",
            "f1": "F1",
        }
    )

    conf = alert["confusion"].reset_index().rename(columns={"actual": "Actual \\ Predicted"})

    weather_best_display = best_weather.reset_index()[
        ["variable", "lag", "pooled_rho", "ci_low", "ci_high", "regions_positive"]
    ].rename(
        columns={
            "variable": "Variable",
            "lag": "Best lag (weeks)",
            "pooled_rho": "Pooled rho",
            "ci_low": "CI low (across regions)",
            "ci_high": "CI high (across regions)",
            "regions_positive": "Regions with rho > 0",
        }
    )
    weather_best_display["Variable"] = weather_best_display["Variable"].map(MET_LABELS)
    weather_region_display = weather["by_region"].rename(
        columns={
            "region": "Region",
            "rainfall_lag": "Rain lag",
            "rainfall_rho": "Rain rho",
            "temperature_lag": "Temp lag",
            "temperature_rho": "Temp rho",
            "humidity_lag": "Humidity lag",
            "humidity_rho": "Humidity rho",
        }
    )

    key_weeks = [1, 2, 3, 4, 15, 30, 31, 32, 33, 34, 52]
    notes = {
        1: "Horizon W1",
        2: "Horizon W2",
        3: "Horizon W3",
        4: "Horizon W4",
        15: "Trough",
        30: "Rising",
        31: "Rising",
        32: "Peak",
        33: "Falling",
        34: "Falling",
        52: "Year end",
    }
    stats = season["stats"]
    season_rows = []
    for week in key_weeks:
        if week not in stats.index or pd.isna(stats.loc[week, "mean"]):
            continue
        season_rows.append(
            {
                "ISO week": week,
                "Mean cases": float(stats.loc[week, "mean"]),
                "Median cases": float(stats.loc[week, "median"]),
                "Seasonal index": float(stats.loc[week, "seasonal_index"]),
                "Note": notes.get(week, ""),
            }
        )
    season_display = pd.DataFrame(season_rows)

    decile_display = calibration["deciles"][
        ["decile", "n", "mean_pred", "mean_actual", "ratio", "difference"]
    ].rename(
        columns={
            "decile": "Predicted decile",
            "n": "n",
            "mean_pred": "Mean predicted",
            "mean_actual": "Mean actual",
            "ratio": "Actual / predicted",
            "difference": "Difference",
        }
    )
    cal_display = cal_summary[
        ["scope", "slope", "intercept", "r2", "actual_over_predicted"]
    ].rename(
        columns={
            "scope": "Scope",
            "slope": "Slope",
            "intercept": "Intercept",
            "r2": "R²",
            "actual_over_predicted": "Mean actual / mean predicted",
        }
    )

    worst_display = diag["worst"][
        ["region", "date", "y_true", "y_pred", "residual", "abs_error", "abs_pct_error"]
    ].rename(
        columns={
            "region": "Region",
            "date": "Forecast origin",
            "y_true": "Actual",
            "y_pred": "Predicted",
            "residual": "Residual",
            "abs_error": "Abs. error",
            "abs_pct_error": "Abs. % error",
        }
    )

    resid_display = diag["summary"].copy()
    resid_display["Value"] = [
        str(int(value))
        if statistic == "n"
        else (f"{value:.1f}%" if "Share" in statistic else f"{value:.2f}")
        for statistic, value in zip(
            resid_display["statistic"], resid_display["value"]
        )
    ]
    resid_display = resid_display[["statistic", "Value"]].rename(
        columns={"statistic": "Statistic"}
    )

    by_actual_display = diag["by_actual"].rename(
        columns={
            "bin": "Actual quintile",
            "actual_range": "Actual range",
            "n": "n",
            "mean_cases": "Mean cases",
            "mae": "MAE",
            "rmse": "RMSE",
            "bias": "Bias",
            "smape": "sMAPE (%)",
        }
    )
    by_size_display = diag["by_size"].rename(
        columns={
            "bin": "Region size",
            "regions": "Regions",
            "n": "n",
            "mean_cases": "Mean cases",
            "mae": "MAE",
            "rmse": "RMSE",
            "bias": "Bias",
            "smape": "sMAPE (%)",
        }
    )

    rain_best = best_weather.loc["rainfall"]
    temp_best = best_weather.loc["temperature"]
    humid_best = best_weather.loc["humidity"]
    peak_str = ", ".join(
        f"W{int(w)} ({v:.0f})" for w, v in season["peak_weeks"].items()
    )
    trough_str = ", ".join(
        f"W{int(w)} ({v:.0f})" for w, v in season["trough_weeks"].items()
    )

    lines: list[str] = []
    add = lines.append

    add("# Philippines dengue early-warning system — evaluation report")
    add("")
    add(
        f"*Retrospective evaluation of the one-week-ahead regional dengue forecasts. "
        f"Report built from the modelling artifacts on {ctx['report_time']}; "
        f"test window **{test_label}** ({n_test:,} region-weeks, 17 regions).*"
    )
    add("")
    add("## Executive summary")
    add("")
    add(
        f"- **The best ML model is {best_label}.** It reaches MAE **{best['mae']:.1f}**, "
        f"RMSE **{best['rmse']:.1f}**, R² **{best['r2']:.3f}**, MAPE **{best['mape']:.2f}%** "
        f"and sMAPE **{best['smape']:.2f}%** on the held-out test set."
    )
    add(
        f"- **It beats persistence on absolute error, but the margin is modest.** Against naive "
        f"persistence (cases at the origin week t: RMSE **{naive['rmse']:.1f}**, MAE "
        f"**{naive['mae']:.1f}**), {best_label} cuts RMSE by "
        f"**{best['rmse_improvement_vs_naive_pct']:.1f}%** and MAE by "
        f"**{(1 - best['mae'] / naive['mae']) * 100:.1f}%**, winning **{wins}/17 regions**. "
        f"It does **not** beat persistence on relative error: sMAPE {best['smape']:.2f}% vs "
        f"{naive['smape']:.2f}%, MAPE {best['mape']:.2f}% vs {naive['mape']:.2f}%."
    )
    add(
        f"- **Alert skill is real but imperfect.** At the pre-specified 1.5× surge threshold the "
        f"model fires {primary['alerts']} alerts for {primary['events']} events: precision "
        f"**{primary['precision_pct']:.1f}%**, recall **{primary['recall_pct']:.1f}%**, F1 "
        f"**{primary['f1']:.2f}** against a base rate of **{primary['base_rate_pct']:.1f}%**. "
        f"Naive persistence is more precise but far less sensitive at the same threshold "
        f"(precision {naive_primary['precision_pct']:.1f}%, recall "
        f"{naive_primary['recall_pct']:.1f}%, F1 {naive_f1_text}). At 2.0×, model recall "
        f"falls to **{alert_rows.iloc[-1]['recall_pct']:.1f}%**."
    )
    add(
        f"- **Weather associations are consistent with dengue ecology but not causal.** Pooled "
        f"within-region Spearman rho peaks at lag **{int(humid_best['lag'])} weeks for humidity** "
        f"({humid_best['pooled_rho']:+.2f}), **{int(rain_best['lag'])} weeks for rainfall** "
        f"({rain_best['pooled_rho']:+.2f}) and at the **edge of the 12-week window for temperature** "
        f"({temp_best['pooled_rho']:+.2f})."
    )
    add(
        f"- **The 2026 W1–W4 horizon sits in a falling seasonal phase.** The seasonal index drops "
        f"from {h_first['seasonal_index']:.2f} in W{int(h_first['iso_week'])} to "
        f"{h_last['seasonal_index']:.2f} in W{int(h_last['iso_week'])}; week 4 is below week 1 in "
        f"**{season['share_region_years_w4_below_w1'] * 100:.0f}%** of region-years."
    )
    add("")
    add("### Verdict")
    add("")
    add(
        f"**Verdict: yes on absolute error, no on relative error.** {best_label} beats naive "
        f"persistence on RMSE and MAE, but not on sMAPE or MAPE. It lowers pooled RMSE by "
        f"{best['rmse_improvement_vs_naive_pct']:.1f}% ({naive['rmse']:.1f} → "
        f"{best['rmse']:.1f} cases) and wins {wins} of 17 regions, while persistence remains "
        f"better on relative error (sMAPE {naive['smape']:.2f}% vs {best['smape']:.2f}%; MAPE "
        f"{naive['mape']:.2f}% vs {best['mape']:.2f}%) and wins "
        f"{' and '.join(naive_wins) if naive_wins else 'no region'}. The model has materially "
        f"better surge recall at 1.5× ({primary['recall_pct']:.1f}% vs "
        f"{naive_primary['recall_pct']:.1f}%), at the cost of more false alarms. Extreme (2×) "
        f"surges are still mostly missed. This is evidence of retrospective skill, **not** proof "
        f"of prospective operational value; a prospective DOH pilot is the required next step."
    )
    add("")

    add("## Data and protocol")
    add("")
    add(
        f"The panel contains **{len(ctx['weekly']):,} weekly region observations** for "
        f"**{ctx['weekly']['region'].nunique()} regions** from "
        f"{ctx['weekly']['date'].min().date()} to {ctx['weekly']['date'].max().date()}. "
        f"The 2020–2021 COVID hiatus is absent by construction (the publisher excluded it), and "
        f"lag features are segmented so they never bridge the gap. The modelling frame has "
        f"**{int(metrics.get('dataset', {}).get('rows', 0)):,} rows** and "
        f"**{metrics.get('feature_count', '—')} features**; the split is strictly temporal, "
        f"training through **{split['train_end']}** and testing from **{split['test_start']}** "
        f"to **{split['test_end']}** ({split['test_rows']:,} forecast origins). Each origin is "
        f"scored against the following week, so the last outcome is "
        f"{ctx['weekly']['date'].max().date()}."
    )
    add("")
    add(
        "Models compared: Linear Regression (scaled), Random Forest, Gradient Boosting and naive "
        "persistence. `naive_last_week` carries forward the observed cases at the forecast origin "
        "t. Model selection used the **2023 validation window** "
        f"({val_window.get('start', '—')} to {val_window.get('end', '—')}, "
        f"{val_window.get('rows', '—')} rows): per algorithm the lowest 2023 validation RMSE was "
        f"kept, and the algorithm with the lowest validation RMSE was selected. {best_label} "
        f"scored **{val_rmse_text}** validation RMSE. The 2024–2025 test window was reported once "
        "and was not used for fitting or selection. All metrics are recomputed from "
        "`models/test_predictions.csv` and `data/processed/regional_weekly.csv`."
    )
    add("")

    add("## 1. Model comparison")
    add("")
    add(
        f"{best_label} has the lowest MAE and RMSE and the highest R² among the ML models. "
        f"Naive persistence has the lowest relative error: sMAPE {smape_winner_value:.2f}% vs "
        f"{best['smape']:.2f}%, and MAPE {mape_winner_value:.2f}% vs {best['mape']:.2f}%. "
        f"The final column is RMSE improvement over naive."
    )
    add("")
    add(
        md_table(
            comp_display,
            fmt={
                "MAE": ".2f",
                "RMSE": ".2f",
                "R²": ".3f",
                "MAPE (%)": ".2f",
                "sMAPE (%)": ".2f",
                "RMSE vs naive (%)": ".1f",
            },
        )
    )
    add("")
    add("![Model comparison](figures/model_comparison.png)")
    add("")
    add(
        f"**Per-region results.** {best_label} wins {wins}/17 regions. Random Forest wins "
        f"{len(rf_wins)} region"
        + ("" if len(rf_wins) == 1 else "s")
        + (f" ({', '.join(rf_wins)})" if rf_wins else "")
        + ", and naive persistence wins "
        + (
            f"{len(naive_wins)} region"
            + ("" if len(naive_wins) == 1 else "s")
            + f" ({', '.join(naive_wins)})"
            if naive_wins
            else "none"
        )
        + ". Full metrics are in "
        f"[tables/per_region_rmse.csv](tables/per_region_rmse.csv)."
    )
    add("")
    add(
        md_table(
            per_region_display,
            fmt={
                "Mean cases": ".1f",
                "LR RMSE": ".1f",
                "RF RMSE": ".1f",
                "GB RMSE": ".1f",
                "Naive RMSE": ".1f",
                "Best vs naive (%)": ".1f",
            },
        )
    )
    add("")
    add("![Per-region RMSE](figures/per_region_rmse.png)")
    add("")
    add(
        f"Only {best_label} beats persistence on pooled RMSE. Random Forest "
        f"({rf['rmse']:.1f}) and Gradient Boosting ({gb['rmse']:.1f}) are both worse than "
        f"persistence ({naive['rmse']:.1f}). The pooled R² is inflated by between-region "
        f"differences in case levels; it should not be read as {best['r2'] * 100:.0f}% of "
        f"week-to-week variation explained within a region. The per-region table and the "
        f"within-region calibration in Section 6 are the more honest view. Among the model-based "
        f"wins, {narrowest_text}; in "
        f"{' and '.join(naive_wins) if naive_wins else 'no region'} persistence is competitive "
        f"because the case counts are small and noisy."
    )
    add("")

    add("## 2. Error diagnostics")
    add("")
    add(
        f"Residuals are defined as actual minus predicted for {best_label}. The distribution is "
        f"roughly centred but heavy-tailed: mean **{diag['frame']['residual'].mean():+.2f}**, "
        f"SD **{diag['frame']['residual'].std():.2f}**, skew "
        f"**{diag['frame']['residual'].skew():.2f}**."
    )
    add("")
    add(md_table(resid_display, fmt={"Value": ".2f"}))
    add("")
    add("![Residual diagnostics](figures/residuals.png)")
    add("")
    add(
        f"**Are small or large regions worse?** Both, in different senses. Absolute error grows "
        f"with case magnitude: RMSE is **{top_actual['rmse']:.1f}** in the smallest actual-case "
        f"quintile and **{large_actual['rmse']:.1f}** in the largest, while sMAPE moves the other "
        f"way (**{top_actual['smape']:.1f}% → {large_actual['smape']:.1f}%**). By region size, "
        f"small regions have the lowest absolute RMSE ({small_size['rmse']:.1f}) but the highest "
        f"relative error (sMAPE {small_size['smape']:.1f}%); large regions have RMSE "
        f"{large_size['rmse']:.1f} and sMAPE {large_size['smape']:.1f}%. In operational terms, "
        f"large-region misses dominate the absolute case burden, while small-region forecasts are "
        f"the least reliable in relative terms."
    )
    add("")
    add(
        md_table(
            by_actual_display,
            fmt={
                "Mean cases": ".1f",
                "MAE": ".1f",
                "RMSE": ".1f",
                "Bias": ".1f",
                "sMAPE (%)": ".1f",
            },
        )
    )
    add("")
    add(
        md_table(
            by_size_display,
            fmt={
                "Mean cases": ".1f",
                "MAE": ".1f",
                "RMSE": ".1f",
                "Bias": ".1f",
                "sMAPE (%)": ".1f",
            },
        )
    )
    add("")
    add(
        f"**Worst 15 region-weeks.** They account for **{diag['top15_share_pct']:.1f}%** of all "
        f"absolute error despite being {15 / n_test * 100:.1f}% of rows. Most are epidemic-wave "
        f"turning points in large regions (NCR, Region III, Region IV-A, CAR) around mid-2024 and "
        f"late December 2024, where a one-week lag is enough to miss a sharp rise or fall."
    )
    add("")
    add(
        md_table(
            worst_display,
            fmt={
                "Actual": ".0f",
                "Predicted": ".0f",
                "Residual": ".0f",
                "Abs. error": ".0f",
                "Abs. % error": ".1f",
            },
        )
    )
    add("")
    add(
        f"**Autocorrelation.** Lag-1 residual correlation, computed only across consecutive "
        f"weeks within a region, averages **{auto['mean_rho']:+.3f}** (Fisher-z pooled "
        f"{auto['fisher_mean_rho']:+.3f}; range {auto['min_rho']:+.3f} to {auto['max_rho']:+.3f}; "
        f"{auto['share_positive'] * 100:.0f}% of regions positive). There is no strong positive "
        f"persistence in the errors, so mistakes do not systematically compound week to week. "
        f"The largest positive value is {auto['max_region']} at {auto['max_rho']:+.3f}. "
        f"Per-region values are in [tables/residual_autocorrelation.csv](tables/residual_autocorrelation.csv)."
    )
    add("")

    add("## 3. Alert-system backtest")
    add("")
    add(
        "A **surge event** is defined at each forecast origin as actual next-week cases at least "
        "**1.5× the trailing 4-week average** (the average of the origin week and the three prior "
        "weeks, computed from `regional_weekly.csv`). The **predicted alert** uses the model's "
        "one-week-ahead prediction and fires when predicted growth crosses the same multiplicative "
        "threshold. This is a deliberately simple, decision-relevant rule; it is not the dashboard "
        "risk score. The backtest answers the question: *would the warning have fired?*"
    )
    add("")
    add(
        md_table(
            alert_display,
            fmt={
                "Surge threshold (×)": ".2f",
                "Events": ".0f",
                "Base rate (%)": ".1f",
                "Alerts": ".0f",
                "TP": ".0f",
                "FP": ".0f",
                "FN": ".0f",
                "Precision (%)": ".1f",
                "Recall (%)": ".1f",
                "F1": ".3f",
            },
        )
    )
    add("")
    add("![Alert confusion](figures/alert_confusion.png)")
    add("")
    comparator = pd.DataFrame(
        [
            {
                "Rule at 1.5×": MODEL_LABELS.get(best_name, best_name),
                "Precision (%)": primary["precision_pct"],
                "Recall (%)": primary["recall_pct"],
                "F1": primary["f1"],
            },
            {
                "Rule at 1.5×": "Naive persistence (cases at origin t)",
                "Precision (%)": naive_primary["precision_pct"],
                "Recall (%)": naive_primary["recall_pct"],
                "F1": naive_primary["f1"],
            },
        ]
    )
    add(md_table(comparator, fmt={"Precision (%)": ".1f", "Recall (%)": ".1f", "F1": ".3f"}))
    add("")
    add(
        f"At the pre-specified **1.5×** threshold, {primary['events']} of {primary['n']:,} "
        f"region-weeks are surge events (base rate **{primary['base_rate_pct']:.1f}%**). The model "
        f"fires **{primary['alerts']}** alerts, of which **{primary['tp']}** are true and "
        f"**{primary['fp']}** are false alarms; it misses **{primary['fn']}** events. Precision is "
        f"**{primary['precision_pct']:.1f}%**, recall **{primary['recall_pct']:.1f}%**, F1 "
        f"**{primary['f1']:.2f}**, a lift of **{primary['lift']:.1f}×** over the base rate. "
        f"Naive persistence at the same threshold fires **{naive_primary['alerts']}** alerts, of "
        f"which **{naive_primary['tp']}** are true, and misses **{naive_primary['fn']}** of "
        f"**{naive_primary['events']}** events (precision {naive_precision_text}, recall "
        f"{naive_recall_text}, F1 {naive_f1_text}). The model therefore buys a large recall gain "
        f"({primary['recall_pct']:.1f}% vs {naive_primary['recall_pct']:.1f}%) with a precision "
        f"loss ({primary['precision_pct']:.1f}% vs {naive_primary['precision_pct']:.1f}%)."
    )
    add("")
    add(
        f"Lowering the threshold to **1.25×** raises recall to "
        f"**{alert_rows.iloc[0]['recall_pct']:.1f}%** at precision "
        f"**{alert_rows.iloc[0]['precision_pct']:.1f}%** (F1 "
        f"**{alert_rows.iloc[0]['f1']:.2f}**), but fires {alert_rows.iloc[0]['alerts']} alerts. "
        f"Raising it to **2.0×** is much harder: only {alert_rows.iloc[-1]['events']} events "
        f"occur, recall is **{alert_rows.iloc[-1]['recall_pct']:.1f}%**, precision "
        f"**{alert_rows.iloc[-1]['precision_pct']:.1f}%**, and F1 "
        f"**{alert_rows.iloc[-1]['f1']:.2f}**. Extreme surges remain the weak point."
    )
    add("")
    add("**Confusion matrix at 1.5×** (rows = actual event, columns = predicted alert):")
    add("")
    add(md_table(conf))
    add("")
    add(
        "The matrix is also saved as "
        "[tables/alert_confusion_1.5x.csv](tables/alert_confusion_1.5x.csv). Per-region alert "
        "counts and recalls are in [tables/alert_by_region.csv](tables/alert_by_region.csv). "
        "Regions with no 1.5× events during the test window have undefined recall; they are "
        "reported rather than silently dropped."
    )
    add("")

    add("## 4. Weather relationship")
    add("")
    add(
        "For each region and each weather variable, Spearman correlations were computed between "
        "weekly cases at week *t* and the weather variable at *t − lag* for lags 0–12 weeks. "
        "Shifts are taken within continuous surveillance segments, so no pair crosses the "
        "2020–2021 gap. Region-level correlations are pooled with a Fisher-z transformation "
        "(equal weight per region). This is an **ecological association**, not an estimated "
        "causal effect."
    )
    add("")
    add(
        md_table(
            weather_best_display,
            fmt={
                "Pooled rho": "+.3f",
                "CI low (across regions)": "+.3f",
                "CI high (across regions)": "+.3f",
            },
        )
    )
    add("")
    add("![Weather cross-correlation](figures/weather_crosscorrelation.png)")
    add("")
    add(
        f"**Strongest pooled lags.** Rainfall peaks at lag **{int(rain_best['lag'])} weeks** "
        f"(rho {rain_best['pooled_rho']:+.3f}; {int(rain_best['regions_positive'])}/17 regions "
        f"positive), humidity at lag **{int(humid_best['lag'])} weeks** "
        f"({humid_best['pooled_rho']:+.3f}; {int(humid_best['regions_positive'])}/17 positive), "
        f"and temperature at lag **{int(temp_best['lag'])} weeks** "
        f"({temp_best['pooled_rho']:+.3f}; {int(temp_best['regions_positive'])}/17 positive). "
        f"The temperature curve is still rising at the 12-week edge of the search window, so its "
        f"true maximum may lie beyond the tested range; that is a limitation, not evidence that "
        f"12 weeks is biologically special."
    )
    add("")
    add(
        "The lag shapes are compatible with known dengue ecology — rainfall can create breeding "
        "habitat with a delay of several weeks, and humidity affects mosquito survival — but the "
        "variables are strongly seasonal and mutually correlated. The correlations therefore "
        "mostly establish **shared seasonality**, not independent predictive value."
    )
    add("")
    add(
        "**Region heterogeneity.** The table reports, for each region, the lag with the largest "
        "absolute correlation and its sign. Associations are strongest in CAR and several Luzon "
        "regions and weakest in BARMM. "
        f"{negative_rain_regions} of 17 regions have their strongest rainfall association at a "
        "long lag with a **negative** sign; those are best interpreted as seasonal aliasing (dry "
        "season cases paired with wet season rainfall 12 weeks earlier), not as a protective "
        "effect."
    )
    add("")
    add(
        md_table(
            weather_region_display,
            fmt={
                "Rain rho": "+.3f",
                "Temp rho": "+.3f",
                "Humidity rho": "+.3f",
            },
        )
    )
    add("")

    add("## 5. Seasonality")
    add("")
    add(
        f"Across 2016–2025 the average region-week has **{season['overall_mean']:.0f} cases**. "
        f"Cases peak in ISO week **{season['peak_week']}** (mean "
        f"{stats.loc[season['peak_week'], 'mean']:.0f}, median "
        f"{stats.loc[season['peak_week'], 'median']:.0f}) and reach their trough in week "
        f"**{season['trough_week']}** (mean "
        f"{stats.loc[season['trough_week'], 'mean']:.0f}). The five highest weeks are "
        f"{peak_str}; the five lowest are {trough_str}."
    )
    add("")
    add("![Seasonal pattern](figures/seasonal_pattern.png)")
    add("")
    add(
        md_table(
            season_display,
            fmt={
                "Mean cases": ".1f",
                "Median cases": ".1f",
                "Seasonal index": ".3f",
            },
        )
    )
    add("")
    add(
        f"**Horizon phase.** The latest observation is {ctx['weekly']['date'].max().date()} "
        f"(2025-W52); horizons 1–4 therefore target **{h_first['iso_year']} {horizon_weeks}**. "
        f"The seasonal index is {h_first['seasonal_index']:.2f} in W{int(h_first['iso_week'])} and "
        f"{h_last['seasonal_index']:.2f} in W{int(h_last['iso_week'])}, a change of "
        f"**{season['phase_change_pct']:+.1f}%** — a **{season['phase']}** phase. Week 4 is below "
        f"week 1 in **{season['share_region_years_w4_below_w1'] * 100:.0f}%** of the "
        f"{season['n_region_years']} region-years (median W4/W1 ratio "
        f"{season['median_w4_w1_ratio']:.2f}). The horizon is below the annual average level, so "
        f"the seasonal baseline argues against widespread explosive growth in early 2026 — but "
        f"seasonality explains levels, not outbreak turning points."
    )
    add("")
    add(
        "One reporting caution: mean cases in week 52 are lower than in week 1, and the week 51–52 "
        "dip is consistent with holiday reporting delays. The week 1–4 comparison is therefore "
        "more reliable than the week 52–1 step for judging the phase."
    )
    add("")

    add("## 6. Calibration")
    add("")
    add(
        f"Test predictions were ranked and split into ten equal-count deciles. Mean predicted and "
        f"mean actual cases track closely across the full range (D1 "
        f"{calibration['deciles'].iloc[0]['mean_pred']:.0f} → D10 "
        f"{calibration['deciles'].iloc[-1]['mean_pred']:.0f} predicted). The pooled calibration "
        f"slope is **{raw_cal['slope']:.3f}** with intercept **{raw_cal['intercept']:.2f}** and "
        f"R² **{raw_cal['r2']:.3f}**; the within-region slope is "
        f"**{within_cal['slope']:.3f}** (R² {within_cal['r2']:.3f})."
    )
    add("")
    add("![Calibration](figures/calibration.png)")
    add("")
    add(
        md_table(
            decile_display,
            fmt={
                "Mean predicted": ".1f",
                "Mean actual": ".1f",
                "Actual / predicted": ".3f",
                "Difference": "+.1f",
            },
        )
    )
    add("")
    add(
        md_table(
            cal_display,
            fmt={
                "Slope": ".3f",
                "Intercept": ".2f",
                "R²": ".3f",
                "Mean actual / mean predicted": ".3f",
            },
        )
    )
    add("")
    add(
        "The within-region ratio is undefined (shown as —) because centring makes both means "
        "zero; the within-region slope and R² are the meaningful statistics in that row."
    )
    add("")
    add(
        f"Calibration is good in the aggregate: the mean actual/predicted ratio is "
        f"**{raw_cal['actual_over_predicted']:.3f}**, so the model is neither systematically "
        f"high nor low. It is **not sharp**: residual SD is {diag['frame']['residual'].std():.1f} "
        f"cases, the 90th percentile absolute error is "
        f"{diag['frame']['abs_error'].quantile(0.90):.1f}, and errors are heteroscedastic. "
        f"Calibration answers 'are the predictions centered correctly?', not 'are they precise "
        f"enough to act on?'."
    )
    add("")

    add("## 7. Limitations")
    add("")
    add(
        "- **2020–2021 surveillance gap.** The publisher excluded 104 weeks. The model never sees "
        "the COVID disruption, and seasonality is estimated from eight years rather than ten. "
        "Lag features are segmented so no lag crosses the gap, but any long-run immunity or "
        "reporting-system change during 2020–2021 is unobserved."
    )
    add(
        "- **Weather persistence in forecasts.** The multi-week forecaster holds rainfall, "
        "temperature and humidity at their last observed values. Multi-week forecast error "
        "therefore includes unknown weather; this evaluation only covers one-week-ahead "
        "predictions, where the latest weather is known. It does not validate weeks 2–4."
    )
    add(
        "- **Surveillance reporting artifacts.** All rows carry `flag_dekadal_approx = 1` (weekly "
        "cases approximated from dekadal reports), and only a handful carry plausibility flags. "
        "Holiday weeks (especially 51–52) show reporting dips; late-year 2025 totals may be "
        "revised. These artifacts can masquerade as epidemiological turning points. Both the "
        "model features and the persistence baseline use the same finalised panel; real-time "
        "reporting delays are not simulated."
    )
    add(
        "- **Correlation is not causation.** Weather coefficients are ecological associations "
        "confounded by season, region and reporting. Thirteen lags × 17 regions create many "
        "comparisons, and autocorrelated weekly series make naive confidence intervals too "
        "narrow. No weather effect should be read causally from this analysis."
    )
    add(
        "- **Single retrospective test window.** 2024–2025 contains one very large epidemic year "
        "(2024) and a lower 2025. Performance may not transfer to a different outbreak "
        "composition, serotype mix, or reporting regime; the test window is only one draw."
    )
    add(
        "- **Selection uses one validation year.** Model choice is based on 2023 validation "
        "RMSE, not the test window, but 2023 is a single year and hyperparameter selection can "
        "still overfit it. The 2024–2025 test result is one draw from a changing epidemic "
        "process."
    )
    add(
        "- **Pooled model, heterogeneous regions.** One global model shares slopes across 17 "
        "regions, with region-specific intercepts only. Small regions have weak signal (in "
        "Region V, persistence wins) while large regions dominate pooled metrics."
    )
    add(
        "- **Alert thresholds are not cost-optimised.** Precision/recall are reported at three "
        "fixed multipliers; no intervention cost, false-alarm cost, or lead-time requirement is "
        "specified. The 'best' threshold is a policy choice, not a statistical one."
    )
    add(
        "- **No prospective validation.** Every number here is retrospective. A model that looks "
        "good on 2024–2025 can still fail when its forecast is made before the outcome exists."
    )
    add("")

    add("## 8. Recommended next steps")
    add("")
    add(
        "1. **Run a prospective pilot with DOH.** Issue weekly forecasts before outcomes are "
        "observed, pre-register the alert threshold, and score precision/recall and lead time "
        "over at least one full dengue season. This is the only way to convert retrospective "
        "skill into operational evidence."
    )
    add(
        "2. **Build region-specific or hierarchical models.** A negative-binomial mixed model or "
        "region-level gradient boosting with partial pooling would let small regions borrow "
        "strength while allowing large regions their own dynamics. Report per-region skill, not "
        "only pooled metrics."
    )
    add(
        "3. **Calibrate outbreak thresholds, not just case counts.** Choose alert thresholds per "
        "region and season using cost-weighted precision/recall (or an ROC/PR curve), and "
        "explicitly target the 2× surges that the current model misses. Consider a two-tier "
        "system: a sensitive watch alert plus a specific emergency alert."
    )
    add(
        "4. **Replace persisted weather with forecast weather.** Ingest numerical weather "
        "prediction rainfall/temperature/humidity for weeks 1–4 and validate whether weather "
        "improves multi-week skill beyond persistence. Until then, do not claim weather-driven "
        "forecast value at horizons 2–4."
    )
    add(
        "5. **Add epidemic-turning-point features.** The worst errors are sharp rises and falls. "
        "Lagged acceleration, changepoint indicators, neighbouring-region case trends, and "
        "spike-aware loss functions may help more than another year of the same features."
    )
    add(
        "6. **Quantify surveillance artifacts and nowcast reporting delays.** Estimate weekday/"
        "holiday reporting factors and revise recent weeks as data mature. A small nowcasting "
        "layer could remove a substantial share of the week 51–52 and year-end error."
    )
    add(
        "7. **Test season-adjusted weather effects.** Re-estimate the weather associations after "
        "removing region-specific ISO-week means, and extend lags beyond 12 weeks. This would "
        "separate shared seasonality from independent meteorological signal and clarify whether "
        "weather adds value on top of case history."
    )
    add("")

    add("## Reproducibility")
    add("")
    add("```bash")
    add("python3 -m src.evaluate")
    add("```")
    add("")
    add(
        f"The command reads `{config.TEST_PREDICTIONS_CSV.relative_to(config.ROOT)}`, "
        f"`{config.METRICS_JSON.relative_to(config.ROOT)}` and "
        f"`{config.REGIONAL_WEEKLY_CSV.relative_to(config.ROOT)}`, then writes the report, "
        f"7 figures and {ctx['n_tables']} CSV tables. It is deterministic and takes a few "
        f"seconds."
    )
    add("")
    add("### Data tables")
    add("")
    add(
        "Every number in the report has a CSV source: "
        "[model comparison](tables/model_comparison.csv), "
        "[per-region RMSE](tables/per_region_rmse.csv), "
        "[residual summary](tables/residual_summary.csv), "
        "[error by actual quintile](tables/error_by_actual_quintile.csv), "
        "[error by region size](tables/error_by_region_size.csv), "
        "[worst region-weeks](tables/worst_region_weeks.csv), "
        "[residual autocorrelation](tables/residual_autocorrelation.csv), "
        "[alert performance](tables/alert_performance.csv), "
        "[alert by region](tables/alert_by_region.csv), "
        "[alert confusion](tables/alert_confusion_1.5x.csv), "
        "[pooled weather correlations](tables/weather_correlations_pooled.csv), "
        "[weather best lag by region](tables/weather_best_lag_by_region.csv), "
        "[seasonality by week](tables/seasonality_by_week.csv), "
        "[seasonality horizon](tables/seasonality_horizon.csv), "
        "[calibration deciles](tables/calibration_deciles.csv), and "
        "[calibration summary](tables/calibration_summary.csv)."
    )
    add("")
    add("Artifact fingerprints (SHA-256, first 16 hex characters):")
    add("")
    for name, digest in ctx["fingerprints"].items():
        add(f"- `{name}`: `{digest[:16]}`")
    add("")
    add(
        "*Generated by `src/evaluate.py` with matplotlib Agg, dpi 160. "
        "Metric definitions match `src/train.py` (sMAPE denominator clipped at 1e-6).*"
    )
    add("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Writer / orchestration
# --------------------------------------------------------------------------
def write_tables(ctx: dict[str, Any]) -> int:
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tables = config.REPORT_DIR / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    comp = ctx["comparison"]
    per_region = ctx["per_region"]
    diag = ctx["diagnostics"]
    alert = ctx["alert"]
    weather = ctx["weather"]
    season = ctx["seasonality"]
    calibration = ctx["calibration"]

    outputs: list[tuple[str, pd.DataFrame]] = [
        ("model_comparison.csv", comp),
        ("per_region_rmse.csv", per_region),
        ("residual_summary.csv", diag["summary"]),
        ("error_by_actual_quintile.csv", diag["by_actual"]),
        ("error_by_region_size.csv", diag["by_size"]),
        ("worst_region_weeks.csv", diag["worst"]),
        ("residual_autocorrelation.csv", diag["autocorr"]),
        ("alert_performance.csv", alert["summary"]),
        ("alert_by_region.csv", alert["per_region"]),
        ("weather_correlations_pooled.csv", weather["pooled"]),
        ("weather_best_lag_by_region.csv", weather["by_region"]),
        ("seasonality_by_week.csv", season["stats"].reset_index()),
        ("seasonality_horizon.csv", season["horizon"]),
        ("calibration_deciles.csv", calibration["deciles"]),
        ("calibration_summary.csv", calibration["summary"]),
    ]
    for filename, frame in outputs:
        frame.to_csv(tables / filename, index=False)

    confusion = alert["confusion"].copy()
    confusion.to_csv(tables / "alert_confusion_1.5x.csv")
    return len(outputs) + 1


def consistency_problems(
    metrics: dict[str, Any],
    comp: pd.DataFrame,
    per_region: pd.DataFrame,
    preds: pd.DataFrame,
) -> list[str]:
    """Detect a stale metrics.json relative to the prediction file."""
    problems: list[str] = []
    if int(metrics.get("split", {}).get("test_rows", -1)) != len(preds):
        problems.append("metrics.json test_rows does not match test_predictions.csv")
    for name in MODEL_ORDER:
        recorded = metrics.get("models", {}).get(name)
        computed = comp[comp["model"] == name]
        if recorded is None or computed.empty:
            problems.append(f"missing metrics for {name}")
            continue
        row = computed.iloc[0]
        for key in ("mae", "rmse"):
            recorded_value = float(recorded.get(key, np.nan))
            if not np.isfinite(recorded_value) or abs(recorded_value - float(row[key])) > 0.02:
                problems.append(
                    f"{name} {key}: metrics.json={recorded.get(key)} "
                    f"vs predictions={row[key]:.4f}"
                )
    recorded_best = metrics.get("best_model")
    if recorded_best not in config.MODEL_NAMES:
        problems.append(f"best_model is not a known ML model: {recorded_best}")
    for name in config.MODEL_NAMES:
        for row in per_region.itertuples():
            recorded = (
                metrics.get("per_region", {}).get(name, {}).get(row.region, {})
            )
            if not recorded:
                continue
            recorded_rmse = float(recorded.get("rmse", np.nan))
            if not np.isfinite(recorded_rmse) or abs(
                recorded_rmse - float(getattr(row, f"rmse_{name}"))
            ) > 0.02:
                problems.append(
                    f"per-region RMSE mismatch for {name}/{row.region}"
                )
                break
    return problems


def compute_context(
    metrics: dict[str, Any],
    preds: pd.DataFrame,
    weekly: pd.DataFrame,
    fingerprints: dict[str, str],
) -> dict[str, Any]:
    comparison = build_model_comparison(preds)
    per_region = build_per_region(preds)
    best_model = metrics.get("best_model")
    if best_model not in config.MODEL_NAMES:
        best_model = comparison[comparison["model"].isin(config.MODEL_NAMES)].sort_values(
            "rmse"
        ).iloc[0]["model"]
    diagnostics = build_error_diagnostics(preds, best_model)
    alert_frame = build_alert_frame(preds, weekly)
    alert = build_alert_analysis(alert_frame, best_model)
    weather = build_weather_analysis(weekly)
    seasonality = build_seasonality(weekly)
    calibration = build_calibration(preds, best_model)
    return {
        "metrics": metrics,
        "preds": preds,
        "weekly": weekly,
        "fingerprints": fingerprints,
        "comparison": comparison,
        "per_region": per_region,
        "best_model": best_model,
        "diagnostics": diagnostics,
        "alert": alert,
        "weather": weather,
        "seasonality": seasonality,
        "calibration": calibration,
        "report_time": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"),
        "n_tables": 16,
    }


def evaluate_once() -> dict[str, Any]:
    metrics, preds, weekly, fingerprints = load_artifacts()
    ctx = compute_context(metrics, preds, weekly, fingerprints)
    problems = consistency_problems(metrics, ctx["comparison"], ctx["per_region"], preds)
    if problems:
        raise RuntimeError("; ".join(problems[:3]))
    return ctx


def main() -> None:
    started = time.perf_counter()
    attempts = 4
    ctx: dict[str, Any] | None = None
    for attempt in range(1, attempts + 1):
        try:
            candidate = evaluate_once()
        except Exception as exc:  # transient artifact mismatch -> replay
            if attempt == attempts:
                raise
            print(f"[evaluate] retry {attempt}/{attempts - 1}: {exc}")
            time.sleep(1.0)
            continue

        # Generate outputs only after the snapshot has been checked.
        figures = [
            fig_model_comparison(
                candidate["comparison"],
                f"{candidate['metrics']['split']['test_start']} to "
                f"{candidate['metrics']['split']['test_end']}",
            ),
            fig_per_region(candidate["per_region"], candidate["best_model"]),
            fig_residuals(
                candidate["diagnostics"],
                candidate["best_model"],
                f"{candidate['metrics']['split']['test_start']} to "
                f"{candidate['metrics']['split']['test_end']}",
            ),
            fig_seasonal(candidate["seasonality"]),
            fig_weather(candidate["weather"]),
            fig_calibration(
                candidate["calibration"],
                candidate["best_model"],
                f"{candidate['metrics']['split']['test_start']} to "
                f"{candidate['metrics']['split']['test_end']}",
            ),
            fig_alert(
                candidate["alert"],
                candidate["best_model"],
                f"{candidate['metrics']['split']['test_start']} to "
                f"{candidate['metrics']['split']['test_end']}",
            ),
        ]
        candidate["n_tables"] = write_tables(candidate)
        report = build_report(candidate)
        (config.REPORT_DIR / "evaluation.md").write_text(report, encoding="utf-8")

        if not artifacts_unchanged(candidate["fingerprints"]):
            if attempt == attempts:
                print("[evaluate] warning: artifacts changed during the final run")
                break
            print("[evaluate] artifacts changed while writing; replaying")
            time.sleep(1.0)
            continue
        ctx = candidate
        break

    if ctx is None:
        raise SystemExit("Evaluation could not obtain a stable artifact snapshot")

    comp = ctx["comparison"]
    best_name = ctx["best_model"]
    best = comp[comp["model"] == best_name].iloc[0]
    naive = comp[comp["model"] == NAIVE].iloc[0]
    primary = ctx["alert"]["primary"]
    wins = int((ctx["per_region"]["best_model"] == best_name).sum())
    wb = ctx["weather"]["best_by_variable"].set_index("variable")

    elapsed = time.perf_counter() - started
    print(
        f"[evaluate] best={MODEL_LABELS.get(best_name, best_name)}  "
        f"MAE={best['mae']:.2f}  RMSE={best['rmse']:.2f}  R2={best['r2']:.4f}  "
        f"sMAPE={best['smape']:.2f}%"
    )
    print(
        f"[evaluate] RMSE vs naive {best['rmse_improvement_vs_naive_pct']:+.1f}% "
        f"({naive['rmse']:.2f} -> {best['rmse']:.2f}); region wins {wins}/17"
    )
    print(
        f"[evaluate] alert @1.5x: precision={primary['precision_pct']:.1f}%  "
        f"recall={primary['recall_pct']:.1f}%  F1={primary['f1']:.3f}  "
        f"base_rate={primary['base_rate_pct']:.1f}%"
    )
    print(
        "[evaluate] strongest weather lags: "
        + "; ".join(
            f"{var} lag {int(wb.loc[var, 'lag'])}w rho={wb.loc[var, 'pooled_rho']:+.3f}"
            for var in MET_VARS
        )
    )
    print(
        f"[evaluate] wrote reports/evaluation.md, 7 figures, {ctx['n_tables']} tables "
        f"in {elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
