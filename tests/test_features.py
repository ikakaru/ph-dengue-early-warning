"""Contract tests for data/processed/features.csv (contracts.md).

Recomputes the target and lag/rolling inputs directly from regional_weekly.csv,
so a broken shift or a lag leaking across the 2020-2021 hiatus fails loudly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config

EXPECTED_ROWS = 6_664
EXPECTED_FEATURES = 60


def _weekly_with_segments(weekly: pd.DataFrame) -> pd.DataFrame:
    """Re-derive the continuous segments from dates, independently of src/features.py."""
    cols = ["region", "date", "cases", *config.MET_COLS]
    frame = weekly[cols].sort_values(["region", "date"]).reset_index(drop=True).copy()
    gap_days = frame.groupby("region")["date"].diff().dt.days
    new_segment = gap_days.isna() | (gap_days > config.SEGMENT_GAP_DAYS)
    frame["segment"] = (
        new_segment.groupby(frame["region"]).cumsum().astype(int)
    )
    return frame


def test_features_shape(features: pd.DataFrame) -> None:
    assert len(features) == EXPECTED_ROWS
    assert features["region"].nunique() == 17
    assert not features.duplicated(["region", "date"]).any()
    assert (features.groupby("region")["segment"].nunique() == 2).all()


def test_feature_count_and_no_nan(
    features: pd.DataFrame, feature_columns: list[str]
) -> None:
    assert len(feature_columns) == EXPECTED_FEATURES
    missing = [col for col in feature_columns if col not in features.columns]
    assert not missing, f"feature_columns.json lists columns absent from features.csv: {missing}"
    null_counts = features[feature_columns].isna().sum()
    assert not null_counts.any(), null_counts[null_counts > 0].to_dict()
    assert features[config.TARGET_COL].notna().all()


def test_target_is_next_week_same_segment(
    features: pd.DataFrame, weekly: pd.DataFrame
) -> None:
    reference = _weekly_with_segments(weekly)

    rows = features[["region", "date", "segment", config.TARGET_COL]].copy()
    rows["next_date"] = rows["date"] + pd.Timedelta(weeks=1)

    next_week = reference.rename(
        columns={
            "date": "next_date",
            "cases": "next_cases",
            "segment": "next_segment",
        }
    )[["region", "next_date", "next_cases", "next_segment"]]

    merged = rows.merge(
        next_week, on=["region", "next_date"], how="left", validate="one_to_one"
    )
    assert merged["next_cases"].notna().all(), "target has no matching next-week observation"
    assert (
        merged["segment"] == merged["next_segment"]
    ).all(), "target crosses a segment boundary"
    np.testing.assert_allclose(
        merged[config.TARGET_COL].to_numpy(dtype=float),
        merged["next_cases"].to_numpy(dtype=float),
    )


@pytest.mark.parametrize("lag", config.CASE_LAGS)
def test_case_lags_use_same_segment(
    features: pd.DataFrame, weekly: pd.DataFrame, lag: int
) -> None:
    reference = _weekly_with_segments(weekly)
    source = reference.rename(
        columns={
            "date": "source_date",
            "cases": "source_cases",
            "segment": "source_segment",
        }
    )[["region", "source_date", "source_cases", "source_segment"]]

    rows = features[["region", "date", "segment", f"cases_lag{lag}"]].copy()
    rows["source_date"] = rows["date"] - pd.Timedelta(weeks=lag)
    merged = rows.merge(
        source, on=["region", "source_date"], how="left", validate="many_to_one"
    )

    column = f"cases_lag{lag}"
    assert merged["source_cases"].notna().all(), f"{column}: source week missing"
    assert (
        merged["segment"] == merged["source_segment"]
    ).all(), f"{column}: lag crosses the 2020-2021 gap"
    np.testing.assert_allclose(
        merged[column].to_numpy(dtype=float),
        merged["source_cases"].to_numpy(dtype=float),
    )


@pytest.mark.parametrize("column", config.MET_COLS)
@pytest.mark.parametrize("lag", config.MET_LAGS)
def test_weather_lags_use_same_segment(
    features: pd.DataFrame, weekly: pd.DataFrame, column: str, lag: int
) -> None:
    reference = _weekly_with_segments(weekly)
    source = reference.rename(
        columns={
            "date": "source_date",
            column: "source_value",
            "segment": "source_segment",
        }
    )[["region", "source_date", "source_value", "source_segment"]]

    feature = f"{column}_lag{lag}"
    rows = features[["region", "date", "segment", feature]].copy()
    rows["source_date"] = rows["date"] - pd.Timedelta(weeks=lag)
    merged = rows.merge(
        source, on=["region", "source_date"], how="left", validate="many_to_one"
    )

    assert merged["source_value"].notna().all(), f"{feature}: source week missing"
    assert (
        merged["segment"] == merged["source_segment"]
    ).all(), f"{feature}: lag crosses the 2020-2021 gap"
    np.testing.assert_allclose(
        merged[feature].to_numpy(dtype=float),
        merged["source_value"].to_numpy(dtype=float),
    )


@pytest.mark.parametrize("window", config.ROLL_WINDOWS)
def test_case_rolling_is_within_segment(
    features: pd.DataFrame, weekly: pd.DataFrame, window: int
) -> None:
    reference = _weekly_with_segments(weekly)
    source = reference.rename(
        columns={"date": "source_date", "cases": "source_cases", "segment": "source_segment"}
    )[["region", "source_date", "source_cases", "source_segment"]]

    column = f"cases_roll{window}"
    rows = features[["region", "date", "segment", column]].reset_index(drop=True).copy()
    expected = np.zeros(len(rows), dtype=float)

    # rolling(w) includes the origin week itself and the previous w-1 weeks.
    for offset in range(window):
        rows["source_date"] = rows["date"] - pd.Timedelta(weeks=offset)
        merged = rows.merge(
            source, on=["region", "source_date"], how="left", validate="many_to_one"
        )
        assert merged["source_cases"].notna().all(), f"{column}: source week missing"
        assert (
            merged["segment"] == merged["source_segment"]
        ).all(), f"{column}: rolling window crosses the 2020-2021 gap"
        expected += merged["source_cases"].to_numpy(dtype=float)

    np.testing.assert_allclose(
        rows[column].to_numpy(dtype=float), expected / window
    )
