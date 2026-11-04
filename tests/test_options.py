"""Tests for the option payoff definitions."""

import numpy as np
import pytest

from models.option import (
    AsianCall,
    AsianPut,
    BarrierCall,
    BarrierPut,
    EuropeanCall,
    EuropeanPut,
)


def test_european_call_payoff():
    option = EuropeanCall(strike=100.0, maturity=1.0)
    np.testing.assert_allclose(option.payoff(np.array([90.0, 100.0, 110.0])), [0.0, 0.0, 10.0])


def test_european_put_payoff():
    option = EuropeanPut(strike=100.0, maturity=1.0)
    np.testing.assert_allclose(option.payoff(np.array([90.0, 100.0, 110.0])), [10.0, 0.0, 0.0])


def test_asian_average_excludes_initial_price_by_default():
    # Layout is (path, time); time 0 is the initial spot price.
    paths = np.array([
        [100.0, 100.0, 100.0],
        [100.0, 200.0, 100.0],
    ])
    option = AsianCall(strike=100.0, maturity=1.0)

    # First path average = 100 -> 0. Second = (200 + 100) / 2 = 150 -> 50.
    np.testing.assert_allclose(option.payoff(paths), [0.0, 50.0])


def test_asian_can_include_initial_price():
    paths = np.array([[100.0, 200.0, 100.0]])
    option = AsianCall(strike=100.0, maturity=1.0, include_initial=True)
    expected = (100.0 + 200.0 + 100.0) / 3.0 - 100.0
    np.testing.assert_allclose(option.payoff(paths), [expected])


def test_asian_put_payoff():
    paths = np.array([[100.0, 80.0, 60.0]])
    option = AsianPut(strike=100.0, maturity=1.0)
    np.testing.assert_allclose(option.payoff(paths), [30.0])


def test_barrier_call_knocks_out_when_barrier_touched():
    option = BarrierCall(strike=100.0, maturity=1.0, barrier=130.0)
    surviving = np.array([[100.0, 110.0, 120.0]])
    knocked_out = np.array([[100.0, 135.0, 110.0]])

    np.testing.assert_allclose(option.payoff(surviving), [20.0])
    np.testing.assert_allclose(option.payoff(knocked_out), [0.0])


def test_barrier_put_knocks_out_when_barrier_touched():
    option = BarrierPut(strike=100.0, maturity=1.0, barrier=70.0)
    surviving = np.array([[100.0, 80.0, 60.0]])  # final 60, but min is 60 < 70
    no_breach = np.array([[100.0, 90.0, 85.0]])

    np.testing.assert_allclose(option.payoff(surviving), [0.0])
    np.testing.assert_allclose(option.payoff(no_breach), [15.0])


def test_path_dependence_flags():
    assert EuropeanCall(100.0, 1.0).requires_full_path is False
    assert EuropeanPut(100.0, 1.0).requires_full_path is False
    assert AsianCall(100.0, 1.0).requires_full_path is True
    assert AsianPut(100.0, 1.0).requires_full_path is True
    assert BarrierCall(100.0, 1.0, 130.0).requires_full_path is True
    assert BarrierPut(100.0, 1.0, 70.0).requires_full_path is True


def test_invalid_contracts_raise():
    with pytest.raises(ValueError):
        EuropeanCall(strike=0.0, maturity=1.0)
    with pytest.raises(ValueError):
        EuropeanCall(strike=100.0, maturity=0.0)
    with pytest.raises(ValueError):
        BarrierCall(strike=100.0, maturity=1.0, barrier=0.0)
