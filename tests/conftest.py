"""Shared fixtures for the dengue EWS test suite.

The tests read the processed/artifact files that the pipeline produces; they
never load the 36 MB workbook and never train a model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402  (import after sys.path bootstrap)


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        pytest.fail(
            f"missing artifact {path}; run `make data prepare train forecast` first"
        )
    return pd.read_csv(path, **kwargs)


@pytest.fixture(scope="session")
def weekly() -> pd.DataFrame:
    return _read_csv(config.REGIONAL_WEEKLY_CSV, parse_dates=[config.DATE_COL])


@pytest.fixture(scope="session")
def features() -> pd.DataFrame:
    return _read_csv(config.FEATURES_CSV, parse_dates=[config.DATE_COL])


@pytest.fixture(scope="session")
def feature_columns() -> list[str]:
    if not config.FEATURE_COLUMNS_JSON.exists():
        pytest.fail(
            f"missing artifact {config.FEATURE_COLUMNS_JSON}; "
            "run `make data prepare train forecast` first"
        )
    return json.loads(config.FEATURE_COLUMNS_JSON.read_text())


@pytest.fixture(scope="session")
def metrics() -> dict:
    if not config.METRICS_JSON.exists():
        pytest.fail(
            f"missing artifact {config.METRICS_JSON}; "
            "run `make data prepare train forecast` first"
        )
    return json.loads(config.METRICS_JSON.read_text())


@pytest.fixture(scope="session")
def predictions() -> pd.DataFrame:
    return _read_csv(config.TEST_PREDICTIONS_CSV)


@pytest.fixture(scope="session")
def forecasts() -> pd.DataFrame:
    return _read_csv(config.FORECASTS_CSV)


@pytest.fixture(scope="session")
def importance() -> pd.DataFrame:
    return _read_csv(config.FEATURE_IMPORTANCE_CSV)
