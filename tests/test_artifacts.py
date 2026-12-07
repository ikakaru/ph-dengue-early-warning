"""Contract tests for the trained-model and forecast artifacts (contracts.md)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config

REQUIRED_TOP_LEVEL = {
    "generated_at",
    "target",
    "dataset",
    "split",
    "feature_count",
    "best_model",
    "models",
    "per_region",
    "residual_quantiles",
    "naive_rmse_reduction_pct",
}
REQUIRED_DATASET = {"rows", "regions", "start", "end"}
REQUIRED_SPLIT = {"train_end", "test_start", "test_end", "train_rows", "test_rows"}
REQUIRED_MODEL_METRICS = {"mae", "rmse", "r2", "mape", "smape", "n_test"}
REQUIRED_MODELS = set(config.MODEL_NAMES) | {"naive_last_week"}

PREDICTION_COLUMNS = {
    "region",
    "year",
    "week",
    "date",
    "y_true",
    "y_pred_linear_regression",
    "y_pred_random_forest",
    "y_pred_gradient_boosting",
    "y_pred_naive_last_week",
}
FORECAST_COLUMNS = {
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
}


def _tier_by_score() -> dict[int, str]:
    mapping: dict[int, str] = {}
    for low, high, label in config.RISK_TIERS:
        for score in range(low, high + 1):
            mapping[score] = label
    return mapping


def test_metrics_required_keys(metrics: dict) -> None:
    assert REQUIRED_TOP_LEVEL <= metrics.keys(), REQUIRED_TOP_LEVEL - metrics.keys()
    assert REQUIRED_DATASET <= metrics["dataset"].keys()
    assert REQUIRED_SPLIT <= metrics["split"].keys()
    assert isinstance(metrics["generated_at"], str) and metrics["generated_at"]
    assert isinstance(metrics["target"], str) and metrics["target"]


def test_metrics_dataset_and_split_are_consistent(
    metrics: dict, features: pd.DataFrame, feature_columns: list[str]
) -> None:
    dataset = metrics["dataset"]
    split = metrics["split"]
    assert dataset["rows"] == len(features)
    assert dataset["regions"] == features["region"].nunique() == 17
    assert split["train_rows"] + split["test_rows"] == dataset["rows"]
    assert metrics["feature_count"] == len(feature_columns)
    # TEST_START is a calendar cutoff. The weekly data begins on Mondays, so
    # the observed holdout starts at the first available date on or after it.
    first_test_date = features.loc[
        features["date"] >= pd.Timestamp(config.TEST_START), "date"
    ].min()
    assert split["test_start"] == str(first_test_date.date())


def test_metrics_contains_all_four_models(metrics: dict) -> None:
    assert REQUIRED_MODELS <= set(metrics["models"])
    for name, entry in metrics["models"].items():
        assert REQUIRED_MODEL_METRICS <= set(entry), (name, REQUIRED_MODEL_METRICS - set(entry))
        assert entry["n_test"] == metrics["split"]["test_rows"]
        assert entry["rmse"] >= entry["mae"] >= 0
    for name in config.MODEL_NAMES:
        assert "train_seconds" in metrics["models"][name]

    assert metrics["best_model"] in config.MODEL_NAMES


def test_metrics_per_region_covers_seventeen_regions(metrics: dict) -> None:
    per_region = metrics["per_region"]
    for name in config.MODEL_NAMES:
        assert name in per_region
        assert set(per_region[name]) == set(config.REGION_ORDER)
        for region, entry in per_region[name].items():
            assert {"mae", "rmse", "r2"} <= set(entry), (name, region)
            assert entry["mae"] >= 0 and entry["rmse"] >= entry["mae"]


def test_metrics_residual_quantiles_and_baseline(metrics: dict) -> None:
    quantiles = metrics["residual_quantiles"]
    assert {"q10", "q90", "model"} <= set(quantiles)
    assert quantiles["q10"] <= quantiles["q90"]
    assert quantiles["model"] in metrics["models"]

    best_rmse = metrics["models"][metrics["best_model"]]["rmse"]
    naive_rmse = metrics["models"]["naive_last_week"]["rmse"]
    expected = (1 - best_rmse / naive_rmse) * 100
    assert metrics["naive_rmse_reduction_pct"] == pytest.approx(expected, abs=0.02)


def test_test_predictions_rows_match_split(
    metrics: dict, predictions: pd.DataFrame
) -> None:
    assert PREDICTION_COLUMNS <= set(predictions.columns)
    assert len(predictions) == metrics["split"]["test_rows"]
    assert predictions[list(PREDICTION_COLUMNS)].notna().all().all()
    assert not predictions.duplicated(["region", "date"]).any()

    dates = pd.to_datetime(predictions["date"])
    assert dates.min() >= pd.Timestamp(config.TEST_START)
    assert dates.max() <= pd.Timestamp(metrics["dataset"]["end"])
    assert (predictions["y_true"] >= 0).all()
    assert set(predictions["region"]) == set(config.REGION_ORDER)


def test_forecasts_shape_and_invariants(forecasts: pd.DataFrame) -> None:
    assert FORECAST_COLUMNS <= set(forecasts.columns)
    assert len(forecasts) == 68
    assert set(forecasts["region"]) == set(config.REGION_ORDER)
    assert set(forecasts["horizon"]) == set(config.HORIZONS)
    assert not forecasts.duplicated(["region", "horizon"]).any()
    assert (forecasts.groupby(["region", "horizon"]).size() == 1).all()

    assert forecasts[list(FORECAST_COLUMNS)].notna().all().all()
    assert (forecasts["lower"] >= 0).all()
    assert (forecasts["forecast_cases"] >= 0).all()
    assert (forecasts["upper"] >= 0).all()
    assert (forecasts["lower"] <= forecasts["forecast_cases"]).all()
    assert (forecasts["forecast_cases"] <= forecasts["upper"]).all()
    assert (forecasts["trailing_avg4"] >= 0).all()
    assert (forecasts["level_ratio"] >= 0).all()

    dates = pd.to_datetime(forecasts["forecast_date"])
    assert (dates.dt.dayofweek == 0).all(), "forecast_date must be a Monday"
    iso = dates.dt.isocalendar()
    assert (iso["year"].to_numpy() == forecasts["iso_year"].to_numpy()).all()
    assert (iso["week"].to_numpy() == forecasts["iso_week"].to_numpy()).all()


def test_forecasts_risk_levels_match_config(forecasts: pd.DataFrame) -> None:
    valid_levels = {label for _, _, label in config.RISK_TIERS}
    assert set(forecasts["risk_level"]) <= valid_levels
    assert forecasts["risk_score"].between(0, 4).all()
    mapping = _tier_by_score()
    expected = forecasts["risk_score"].map(mapping)
    assert (expected == forecasts["risk_level"]).all()


def test_feature_importance_sums_to_one(
    importance: pd.DataFrame, feature_columns: list[str]
) -> None:
    assert {"model", "feature", "importance"} <= set(importance.columns)
    assert set(config.MODEL_NAMES) <= set(importance["model"].unique())
    assert (importance["importance"] >= 0).all()
    assert not importance.duplicated(["model", "feature"]).any()

    for name in config.MODEL_NAMES:
        rows = importance[importance["model"] == name]
        assert set(rows["feature"]) == set(feature_columns), name
        assert rows["importance"].sum() == pytest.approx(1.0, abs=1e-6)
        assert np.isfinite(rows["importance"]).all()
