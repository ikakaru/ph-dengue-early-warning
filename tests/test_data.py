"""Contract tests for data/processed/regional_weekly.csv (contracts.md)."""

from __future__ import annotations

import pandas as pd

from src import config

EXPECTED_ROWS = 7_072
EXPECTED_REGIONS = 17
EXPECTED_WEEKS_PER_REGION = 416
EXPECTED_START = pd.Timestamp("2016-01-04")
EXPECTED_END = pd.Timestamp("2025-12-22")
EXPECTED_YEARS = {2016, 2017, 2018, 2019, 2022, 2023, 2024, 2025}
KEY_COLUMNS = ["region", "year", "week", "date", "cases"]


def test_regional_weekly_shape(weekly: pd.DataFrame) -> None:
    assert len(weekly) == EXPECTED_ROWS
    assert weekly["region"].nunique() == EXPECTED_REGIONS
    assert set(weekly["region"]) == set(config.REGION_ORDER)
    weeks_per_region = weekly.groupby("region").size()
    assert set(weeks_per_region.index) == set(config.REGION_ORDER)
    assert (weeks_per_region == EXPECTED_WEEKS_PER_REGION).all(), weeks_per_region.to_dict()


def test_no_duplicate_region_week(weekly: pd.DataFrame) -> None:
    duplicates = weekly.duplicated(["region", "date"])
    assert not duplicates.any(), (
        f"{int(duplicates.sum())} duplicate (region, date) rows: "
        f"{weekly.loc[duplicates, ['region', 'date']].head().to_dict('records')}"
    )


def test_date_range_and_mondays(weekly: pd.DataFrame) -> None:
    assert weekly["date"].min() == EXPECTED_START
    assert weekly["date"].max() == EXPECTED_END
    assert (weekly["date"].dt.dayofweek == 0).all(), "date must be the ISO week Monday"


def test_year_coverage_skips_covid_gap(weekly: pd.DataFrame) -> None:
    assert set(weekly["year"].unique()) == EXPECTED_YEARS
    assert not weekly["year"].isin([2020, 2021]).any()
    assert weekly["week"].between(1, 53).all()


def test_no_nulls_in_key_columns(weekly: pd.DataFrame) -> None:
    nulls = weekly[KEY_COLUMNS].isna().sum()
    assert not nulls.any(), nulls[nulls > 0].to_dict()


def test_no_nulls_in_schema_columns(weekly: pd.DataFrame) -> None:
    # contracts.md: "7,072 rows, no nulls, date = ISO week Monday".
    nulls = weekly.isna().sum()
    assert not nulls.any(), nulls[nulls > 0].to_dict()


def test_cases_are_non_negative(weekly: pd.DataFrame) -> None:
    assert (weekly["cases"] >= 0).all()
    assert weekly["cases"].notna().all()
