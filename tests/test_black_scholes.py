"""Tests for the Black-Scholes analytical formulas."""

import math

import pytest

from utils.black_scholes import black_scholes_call, black_scholes_put


def test_known_atm_call_value():
    price = black_scholes_call(100.0, 100.0, 1.0, 0.05, 0.2)
    assert price == pytest.approx(10.4506, abs=1e-4)


def test_known_atm_put_value():
    price = black_scholes_put(100.0, 100.0, 1.0, 0.05, 0.2)
    assert price == pytest.approx(5.5735, abs=1e-4)


def test_put_call_parity():
    spot, strike, maturity, rate, vol = 100.0, 105.0, 0.5, 0.03, 0.25
    call = black_scholes_call(spot, strike, maturity, rate, vol)
    put = black_scholes_put(spot, strike, maturity, rate, vol)
    expected = spot - strike * math.exp(-rate * maturity)
    assert call - put == pytest.approx(expected, abs=1e-10)


def test_expired_options_return_intrinsic_value():
    assert black_scholes_call(110.0, 100.0, 0.0, 0.05, 0.2) == pytest.approx(10.0)
    assert black_scholes_put(90.0, 100.0, 0.0, 0.05, 0.2) == pytest.approx(10.0)
    assert black_scholes_call(90.0, 100.0, 0.0, 0.05, 0.2) == pytest.approx(0.0)


def test_negative_maturity_raises():
    with pytest.raises(ValueError):
        black_scholes_call(100.0, 100.0, -0.1, 0.05, 0.2)
    with pytest.raises(ValueError):
        black_scholes_put(100.0, 100.0, -0.1, 0.05, 0.2)


def test_dividend_yield_reduces_call_value():
    no_dividend = black_scholes_call(100.0, 100.0, 1.0, 0.05, 0.2)
    with_dividend = black_scholes_call(100.0, 100.0, 1.0, 0.05, 0.2, dividend_yield=0.03)
    assert with_dividend < no_dividend
