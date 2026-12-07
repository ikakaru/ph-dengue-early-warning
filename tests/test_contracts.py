"""Contract-level configuration tests (contracts.md)."""

from __future__ import annotations

from src import config


def test_region_order_has_seventeen_unique_regions() -> None:
    assert len(config.REGION_ORDER) == 17
    assert len(set(config.REGION_ORDER)) == 17


def test_region_order_matches_region_names() -> None:
    assert set(config.REGION_ORDER) == set(config.REGION_NAMES)
    for region in config.REGION_ORDER:
        assert config.REGION_NAMES[region].strip()


def test_model_names_are_the_three_learned_models() -> None:
    assert config.MODEL_NAMES == [
        "linear_regression",
        "random_forest",
        "gradient_boosting",
    ]
    assert set(config.MODEL_LABELS) == set(config.MODEL_NAMES) | {"naive_last_week"}


def test_forecast_horizons() -> None:
    assert config.HORIZONS == [1, 2, 3, 4]
    assert config.INTERVAL_QUANTILES == (0.1, 0.9)
