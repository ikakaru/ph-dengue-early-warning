"""Feature engineering for weekly dengue forecasting.

Design decisions
----------------
* Everything is grouped by (region, segment). A new segment starts whenever
  consecutive observations are more than ``config.SEGMENT_GAP_DAYS`` apart, so
  lag features never leak across the 2020-2021 surveillance gap.
* Features at origin week ``t`` use only information available by ``t``
  (cases lags, case rolling means, weather lags and rolling means, seasonality).
* The target is the case count one week after the origin, ``cases[t+1]``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def assign_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Tag continuous stretches of weekly observations per region."""
    df = df.sort_values(["region", "date"]).copy()
    gap = df.groupby("region")["date"].diff().dt.days
    new_segment = (gap.isna()) | (gap > config.SEGMENT_GAP_DAYS)
    df["segment"] = new_segment.groupby(df["region"]).cumsum().astype(int)
    return df


def _seasonality(df: pd.DataFrame) -> pd.DataFrame:
    angle = 2 * np.pi * df["week"] / 52.18
    df["week_sin"] = np.sin(angle)
    df["week_cos"] = np.cos(angle)
    df["week_sin2"] = np.sin(2 * angle)
    df["week_cos2"] = np.cos(2 * angle)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the full modelling frame: keys, features, target, metadata."""
    df = assign_segments(df)
    keys = ["region", "year", "week", "date", "segment"]

    grouped = df.groupby(["region", "segment"], sort=False)

    for lag in config.CASE_LAGS:
        df[f"cases_lag{lag}"] = grouped["cases"].shift(lag)
    for window in config.ROLL_WINDOWS:
        df[f"cases_roll{window}"] = grouped["cases"].transform(
            lambda s, w=window: s.rolling(w, min_periods=w).mean()
        )
    df["cases_std4"] = grouped["cases"].transform(
        lambda s: s.rolling(4, min_periods=4).std()
    )
    df["cases_max4"] = grouped["cases"].transform(
        lambda s: s.rolling(4, min_periods=4).max()
    )

    for col in config.MET_COLS:
        for lag in config.MET_LAGS:
            df[f"{col}_lag{lag}"] = grouped[col].shift(lag)
        for window in (config.ROLL_WINDOWS[0], config.ROLL_WINDOWS[-1]):
            df[f"{col}_roll{window}"] = grouped[col].transform(
                lambda s, w=window: s.rolling(w, min_periods=w).mean()
            )

    df = _seasonality(df)

    # One-hot regions: keeps a single pooled model across all 17 regions.
    region_dummies = pd.get_dummies(df["region"], prefix="region", dtype=int)
    df = pd.concat([df, region_dummies], axis=1)

    df[config.TARGET_COL] = grouped["cases"].shift(-1)

    feature_cols = [
        c for c in df.columns
        if c.startswith(("cases_", "rainfall_", "temperature_", "humidity_", "region_", "week_"))
        and c not in (config.TARGET_COL,)
    ]
    df.attrs["feature_columns"] = feature_cols
    return df


def modelling_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Feature frame with unusable rows (warm-up, segment tail) dropped."""
    feats = build_features(df)
    cols = feats.attrs["feature_columns"]
    out = feats.dropna(subset=cols + [config.TARGET_COL]).copy()
    out = out.sort_values(["date", "region"]).reset_index(drop=True)
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Feature column names from a built (not necessarily dropped) frame."""
    return list(df.attrs["feature_columns"])
