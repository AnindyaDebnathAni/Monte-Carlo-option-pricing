"""Tests for market-data helpers (no network access required)."""

import numpy as np
import pytest

from utils.market_data import calculate_historical_volatility


def test_constant_prices_have_zero_volatility():
    prices = np.full(100, 50.0)
    assert calculate_historical_volatility(prices) == pytest.approx(0.0)


def test_known_annualized_volatility():
    rng = np.random.default_rng(0)
    daily_returns = rng.normal(0.0, 0.01, size=20_000)
    prices = 100.0 * np.exp(np.cumsum(daily_returns))

    volatility = calculate_historical_volatility(prices, periods_per_year=252)
    expected = 0.01 * np.sqrt(252)
    assert volatility == pytest.approx(expected, rel=0.03)


def test_requires_at_least_two_prices():
    with pytest.raises(ValueError):
        calculate_historical_volatility(np.array([100.0]))


def test_nan_prices_are_ignored():
    prices = np.array([100.0, np.nan, 101.0, 100.5, 102.0])
    volatility = calculate_historical_volatility(prices)
    assert np.isfinite(volatility)
