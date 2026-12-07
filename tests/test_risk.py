"""Unit tests for the early-warning risk tiers (src/forecast.py)."""

from __future__ import annotations

import pytest

from src import config
from src.forecast import risk_tier


@pytest.mark.parametrize(
    ("growth", "level_ratio", "expected_score", "expected_tier"),
    [
        # No signal.
        (-0.50, 0.00, 0, "Low"),
        (0.00, 0.00, 0, "Low"),
        # Just below both moderate thresholds.
        (config.GROWTH_MODERATE - 1e-9, config.LEVEL_MODERATE - 1e-9, 0, "Low"),
        # Growth only: moderate then high.
        (config.GROWTH_MODERATE, 0.00, 1, "Moderate"),
        (config.GROWTH_HIGH - 1e-9, 0.00, 1, "Moderate"),
        (config.GROWTH_HIGH, 0.00, 2, "High"),
        # Level only: moderate then high.
        (0.00, config.LEVEL_MODERATE, 1, "Moderate"),
        (0.00, config.LEVEL_HIGH - 1e-9, 1, "Moderate"),
        (0.00, config.LEVEL_HIGH, 2, "High"),
        # Moderate growth + moderate level = 2 -> High.
        (config.GROWTH_MODERATE, config.LEVEL_MODERATE, 2, "High"),
        # High growth + moderate level = 3 -> High.
        (config.GROWTH_HIGH, config.LEVEL_MODERATE, 3, "High"),
        # Moderate growth + high level = 3 -> High.
        (config.GROWTH_MODERATE, config.LEVEL_HIGH, 3, "High"),
        # Both high = 4 -> Very High.
        (config.GROWTH_HIGH, config.LEVEL_HIGH, 4, "Very High"),
        (0.90, 2.00, 4, "Very High"),
    ],
)
def test_risk_tier_boundaries(
    growth: float, level_ratio: float, expected_score: int, expected_tier: str
) -> None:
    assert risk_tier(growth, level_ratio) == (expected_score, expected_tier)


def test_risk_tiers_cover_the_full_score_range() -> None:
    covered = [
        score
        for low, high, _ in config.RISK_TIERS
        for score in range(low, high + 1)
    ]
    assert covered == [0, 1, 2, 3, 4]
    assert {label for _, _, label in config.RISK_TIERS} == {
        "Low",
        "Moderate",
        "High",
        "Very High",
    }
