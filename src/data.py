"""Dataset loading, cleaning and validation.

Source: Matavia et al., "Weekly Dengue Incidence Linked to Meteorological
Variables at City, Regional, and Multi-Setting Scales", Zenodo
(10.5281/zenodo.21978184), sheet ``Regional Data``.

The sheet holds 7,072 weekly observations: 17 Philippine administrative
regions x 416 ISO weeks (2016-2019 and 2022-2025, with the 2020-2021 COVID
hiatus excluded).
"""

from __future__ import annotations

import pandas as pd

from . import config


def iso_week_to_date(year: pd.Series, week: pd.Series) -> pd.Series:
    """Map ISO year + week number to the Monday that starts that week."""
    raw = (
        year.astype("Int64").astype(str)
        + "-W"
        + week.astype("Int64").astype(str).str.zfill(2)
        + "-1"
    )
    return pd.to_datetime(raw, format="%G-W%V-%u", errors="coerce")


def load_regional_weekly() -> pd.DataFrame:
    """Load the regional sheet, standardise names and attach dates."""
    df = pd.read_excel(config.RAW_XLSX, sheet_name="Regional Data")
    df = df.rename(columns=config.RAW_RENAME)

    keep = [
        "region", "year", "week", "date",
        "cases", "rainfall", "temperature", "humidity",
        "flag_dekadal_approx", "flag_plausibility",
    ]
    df["date"] = iso_week_to_date(df["year"], df["week"])
    df = df[keep].copy()

    df["region"] = df["region"].astype(str).str.strip()
    df = df.dropna(subset=["date"])
    df["year"] = df["year"].astype(int)
    df["week"] = df["week"].astype(int)
    df["cases"] = df["cases"].astype(float).clip(lower=0)

    for col in config.MET_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["region", "date"]).reset_index(drop=True)
    return df


def validate(df: pd.DataFrame) -> dict:
    """Cheap integrity checks; returns a summary dict for logs/reports."""
    dupes = int(df.duplicated(["region", "date"]).sum())
    unknown = sorted(set(df["region"]) - set(config.REGION_NAMES))
    summary = {
        "rows": int(len(df)),
        "regions": int(df["region"].nunique()),
        "start": str(df["date"].min().date()),
        "end": str(df["date"].max().date()),
        "weeks_per_region": df.groupby("region").size().to_dict(),
        "duplicate_region_weeks": dupes,
        "unknown_regions": unknown,
        "missing_cases": int(df["cases"].isna().sum()),
        "negative_cases": int((df["cases"] < 0).sum()),
        "flagged_plausibility": int(df.get("flag_plausibility", pd.Series(dtype=int)).sum()),
        "missing_meteorology": {c: int(df[c].isna().sum()) for c in config.MET_COLS},
    }
    if dupes or unknown or summary["missing_cases"] or summary["negative_cases"]:
        raise ValueError(f"Dataset failed validation: {summary}")
    return summary
