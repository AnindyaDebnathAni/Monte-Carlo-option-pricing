"""Tests for the Monte Carlo pricing engine."""

import numpy as np
import pytest

from models.option import AsianCall, BarrierCall, BarrierPut, EuropeanCall, EuropeanPut
from monte_carlo import NUMBA_AVAILABLE, MonteCarloPricer
from utils.black_scholes import black_scholes_call, black_scholes_put

SPOT = 100.0
RATE = 0.05
VOL = 0.2
MATURITY = 1.0


def make_pricer(seed: int = 42) -> MonteCarloPricer:
    return MonteCarloPricer(SPOT, RATE, VOL, seed=seed)


def test_european_call_matches_black_scholes():
    pricer = make_pricer()
    price, std_error, _ = pricer.price(
        EuropeanCall(SPOT, MATURITY), n_paths=200_000, n_steps=252
    )
    analytical = black_scholes_call(SPOT, SPOT, MATURITY, RATE, VOL)
    assert abs(price - analytical) < 4.0 * std_error


def test_european_put_matches_black_scholes():
    pricer = make_pricer()
    price, std_error, _ = pricer.price(
        EuropeanPut(SPOT, MATURITY), n_paths=200_000, n_steps=252
    )
    analytical = black_scholes_put(SPOT, SPOT, MATURITY, RATE, VOL)
    assert abs(price - analytical) < 4.0 * std_error


def test_seed_is_reproducible():
    option = EuropeanCall(SPOT, MATURITY)
    first = make_pricer(seed=7).price(option, n_paths=20_000, n_steps=252)
    second = make_pricer(seed=7).price(option, n_paths=20_000, n_steps=252)
    assert first[0] == second[0]
    assert first[1] == second[1]


def test_chunking_does_not_change_path_dependent_prices():
    option = AsianCall(SPOT, MATURITY)
    pricer = make_pricer()
    small_chunks = pricer.price(option, n_paths=20_000, n_steps=126, chunk_size=2_500)
    one_chunk = pricer.price(option, n_paths=20_000, n_steps=126, chunk_size=20_000)
    assert small_chunks[0] == pytest.approx(one_chunk[0], abs=1e-10)
    assert small_chunks[1] == pytest.approx(one_chunk[1], abs=1e-10)


def test_return_paths_shape():
    pricer = make_pricer()
    price, std_error, paths = pricer.price(
        EuropeanCall(SPOT, MATURITY),
        n_paths=1_000,
        n_steps=50,
        return_paths=True,
    )
    assert paths is not None
    assert paths.shape == (1_000, 51)
    assert np.all(paths[:, 0] == SPOT)
    assert np.isfinite(price)
    assert np.isfinite(std_error)


def test_antithetic_variates_reduce_standard_error():
    option = EuropeanCall(SPOT, MATURITY)
    pricer = make_pricer()
    _, plain_se, _ = pricer.price(option, n_paths=100_000, n_steps=252)
    _, anti_se, _ = pricer.price(
        option, n_paths=100_000, n_steps=252, antithetic=True
    )
    assert anti_se < plain_se


def test_antithetic_chunking_matches_full_run():
    option = BarrierCall(SPOT, MATURITY, barrier=130.0)
    pricer = make_pricer()
    chunked = pricer.price(
        option, n_paths=20_000, n_steps=126, antithetic=True, chunk_size=2_500
    )
    full = pricer.price(
        option, n_paths=20_000, n_steps=126, antithetic=True, chunk_size=20_000
    )
    assert chunked[0] == pytest.approx(full[0], abs=1e-10)
    assert chunked[1] == pytest.approx(full[1], abs=1e-10)


def test_barrier_put_is_nonzero_when_barrier_is_below_spot():
    option = BarrierPut(SPOT, 0.5, barrier=70.0)
    price, _, _ = make_pricer().price(option, n_paths=10_000, n_steps=126)
    assert price > 0.0


def test_barrier_put_is_zero_when_barrier_is_above_spot():
    option = BarrierPut(SPOT, 0.5, barrier=130.0)
    price, std_error, _ = make_pricer().price(option, n_paths=5_000, n_steps=126)
    assert price == 0.0
    assert std_error == 0.0


def test_confidence_interval_contains_price():
    result = make_pricer().price_detailed(
        EuropeanCall(SPOT, MATURITY), n_paths=50_000, n_steps=252
    )
    assert result.ci_low <= result.price <= result.ci_high
    assert result.relative_error > 0.0
    assert result.n_paths == 50_000


def test_greeks_have_expected_signs():
    greeks = make_pricer().greeks(
        EuropeanCall(SPOT, MATURITY), n_paths=50_000, n_steps=252
    )
    assert 0.4 < greeks["delta"] < 0.8
    assert greeks["gamma"] > 0.0
    assert greeks["vega"] > 0.0
    assert greeks["theta"] < 0.0
    assert greeks["rho"] > 0.0


def test_invalid_simulation_parameters_raise():
    pricer = make_pricer()
    with pytest.raises(ValueError):
        pricer.price(EuropeanCall(SPOT, MATURITY), n_paths=0)
    with pytest.raises(ValueError):
        pricer.price(EuropeanCall(SPOT, MATURITY), n_steps=0)


@pytest.mark.skipif(not NUMBA_AVAILABLE, reason="Numba is not installed")
def test_numba_matches_numpy_for_path_dependent_option():
    option = AsianCall(SPOT, MATURITY)
    pricer = make_pricer()
    numpy_result = pricer.price(
        option, n_paths=20_000, n_steps=126, use_numba=False, chunk_size=10_000
    )
    numba_result = pricer.price(
        option, n_paths=20_000, n_steps=126, use_numba=True, chunk_size=10_000
    )
    assert numba_result[0] == pytest.approx(numpy_result[0], abs=1e-9)
