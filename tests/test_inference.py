"""Tests for live model inference (``src.inference``).

These exercise the deployed artifacts, not training: load once, run one region
through the real estimator, and check that the live path reproduces the saved
batch outlook and enforces its input contract.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config
from src.forecast import REQUIRED_COLUMNS
from src.inference import forecast_live, validate_uploaded_weekly


@pytest.fixture(scope="module")
def ncr_default() -> dict:
    return forecast_live("NCR")


@pytest.fixture(scope="module")
def saved_forecasts() -> pd.DataFrame:
    return pd.read_csv(config.FORECASTS_CSV)


def test_default_matches_saved_forecasts(ncr_default, saved_forecasts):
    live = ncr_default["frame"]
    saved = (
        saved_forecasts.loc[saved_forecasts["region"] == "NCR"]
        .sort_values("horizon")
        .reset_index(drop=True)
    )
    assert len(saved) == len(config.HORIZONS)
    assert live["horizon"].tolist() == sorted(config.HORIZONS)
    assert saved["horizon"].tolist() == sorted(config.HORIZONS)

    for column in ("forecast_cases", "lower", "upper"):
        diff = np.abs(live[column].to_numpy() - saved[column].to_numpy())
        # Saved outputs are rounded to one decimal. Tiny platform-level
        # differences can accumulate across recursive horizons 2--4.
        assert diff.max() <= 0.25, f"{column} drifted from forecasts.csv: {diff}"

    assert live["risk_level"].tolist() == saved["risk_level"].tolist()
    assert live["risk_score"].tolist() == saved["risk_score"].tolist()


def test_override_changes_forecast_and_keeps_invariants(ncr_default):
    live = forecast_live("NCR", overrides={"cases": 500})["frame"]
    baseline = ncr_default["frame"]

    assert len(live) == len(config.HORIZONS)
    assert live["horizon"].tolist() == sorted(config.HORIZONS)

    # One region in, one region out, even though the pooled model knows all 17.
    assert len(config.REGION_ORDER) == 17
    assert live["region"].nunique() == 1
    assert live["region"].iloc[0] == "NCR"

    # The what-if case count must actually move the forecast.
    assert np.abs(live["forecast_cases"].to_numpy() - baseline["forecast_cases"].to_numpy()).max() > 0.1

    assert (live[["forecast_cases", "lower", "upper"]] >= 0).all().all()
    assert (live["lower"] <= live["forecast_cases"] + 1e-9).all()
    assert (live["forecast_cases"] <= live["upper"] + 1e-9).all()
    assert live["risk_score"].between(0, 4).all()
    assert set(live["risk_level"]).issubset(
        {label for _, _, label in config.RISK_TIERS}
    )


@pytest.mark.parametrize("region", ["ATLANTIS", "", "Not a region"])
def test_unknown_region_raises_value_error(region):
    with pytest.raises(ValueError, match="region"):
        forecast_live(region)


@pytest.mark.parametrize("horizon", [0, 5, -1])
def test_bad_horizon_raises_value_error(horizon):
    with pytest.raises(ValueError, match="[Hh]orizon"):
        forecast_live("NCR", horizons=[horizon])


def test_non_integer_horizon_raises_value_error():
    with pytest.raises(ValueError, match="[Hh]orizon"):
        forecast_live("NCR", horizons=["1"])  # type: ignore[list-item]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("cases", -1),
        ("cases", 20_001),
        ("rainfall", 501),
        ("temperature", 41),
        ("humidity", 41),
        ("cases", float("nan")),
        ("cases", float("inf")),
    ],
)
def test_out_of_range_override_raises_value_error(key, value):
    with pytest.raises(ValueError):
        forecast_live("NCR", overrides={key: value})


def test_unknown_override_key_raises_value_error():
    with pytest.raises(ValueError, match="override"):
        forecast_live("NCR", overrides={"wind": 3.0})


def test_deterministic_across_calls():
    first = forecast_live("NCR")
    second = forecast_live("NCR")
    pd.testing.assert_frame_equal(first["frame"], second["frame"])
    assert first["origin"] == second["origin"]
    assert first["model_name"] == second["model_name"]


def _uploaded_ncr_week() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "region": "NCR",
                "year": 2025,
                "week": 2,
                "date": "2025-01-06",
                "cases": 100,
                "rainfall": 10.0,
                "temperature": 27.0,
                "humidity": 18.0,
                "flag_dekadal_approx": 1,
                "flag_plausibility": 0,
            }
        ]
    )


def test_uploaded_week_is_temporary_and_moves_demo_origin():
    uploaded = validate_uploaded_weekly(
        _uploaded_ncr_week(), "NCR", "2024-12-30"
    )
    result = forecast_live(
        "NCR", as_of="2024-12-30", uploaded_weekly=uploaded
    )
    assert result["origin"] == "2025-01-06"
    assert result["uploaded_rows"] == 1
    assert len(result["frame"]) == len(config.HORIZONS)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("date", "2025-01-07", "Monday"),
        ("cases", -1, "cases"),
        ("region", "ATLANTIS", "unknown region"),
        ("flag_plausibility", 2, "flag_plausibility"),
    ],
)
def test_uploaded_week_rejects_bad_values(column, value, message):
    uploaded = _uploaded_ncr_week()
    uploaded.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        validate_uploaded_weekly(uploaded, "NCR", "2024-12-30")


def test_result_shape_and_latency(ncr_default):
    result = ncr_default

    for key in ("frame", "model_name", "latency_ms", "origin", "overrides"):
        assert key in result

    assert isinstance(result["frame"], pd.DataFrame)
    assert isinstance(result["model_name"], str) and result["model_name"]
    assert np.isfinite(result["latency_ms"])
    assert result["latency_ms"] > 0
    assert pd.Timestamp(result["origin"]).date().isoformat() == result["origin"]
    assert result["overrides"] == {}

    frame = result["frame"]
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    assert not missing, f"missing contract columns: {missing}"
    assert len(frame) == len(config.HORIZONS)
    assert not frame[REQUIRED_COLUMNS].isna().any().any()
