"""
Black-Scholes analytical option pricing formulas.

This module provides closed-form solutions for European options
under the Black-Scholes model, used for comparison with Monte Carlo results.
"""

import numpy as np
from scipy.stats import norm


def black_scholes_call(
    spot: float,
    strike: float,
    time_to_maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0
) -> float:
    """
    Calculate Black-Scholes price for a European call option.
    
    Formula: C = S_0 * e^(-q*T) * N(d1) - K * e^(-r*T) * N(d2)
    where:
        d1 = (ln(S_0/K) + (r - q + σ²/2)*T) / (σ*√T)
        d2 = d1 - σ*√T
    
    Args:
        spot: Current spot price S_0
        strike: Strike price K
        time_to_maturity: Time to maturity T (in years)
        risk_free_rate: Risk-free interest rate r
        volatility: Volatility σ (annualized)
        dividend_yield: Dividend yield q (default: 0.0)
        
    Returns:
        Black-Scholes call option price
        
    Raises:
        ValueError: If any input parameter is invalid
    """
    if spot <= 0 or strike <= 0:
        raise ValueError("Spot and strike must be positive")
    if time_to_maturity < 0:
        raise ValueError("Time to maturity cannot be negative")

    # Expired option: return intrinsic value.
    if time_to_maturity == 0:
        return max(spot - strike, 0.0)

    if volatility <= 0:
        raise ValueError("Volatility must be positive")
    
    sqrt_t = np.sqrt(time_to_maturity)
    d1 = (np.log(spot / strike) + (risk_free_rate - dividend_yield + 0.5 * volatility ** 2) * time_to_maturity) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t
    
    call_price = (
        spot * np.exp(-dividend_yield * time_to_maturity) * norm.cdf(d1)
        - strike * np.exp(-risk_free_rate * time_to_maturity) * norm.cdf(d2)
    )
    
    return call_price


def black_scholes_put(
    spot: float,
    strike: float,
    time_to_maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0
) -> float:
    """
    Calculate Black-Scholes price for a European put option.
    
    Formula: P = K * e^(-r*T) * N(-d2) - S_0 * e^(-q*T) * N(-d1)
    where:
        d1 = (ln(S_0/K) + (r - q + σ²/2)*T) / (σ*√T)
        d2 = d1 - σ*√T
    
    Args:
        spot: Current spot price S_0
        strike: Strike price K
        time_to_maturity: Time to maturity T (in years)
        risk_free_rate: Risk-free interest rate r
        volatility: Volatility σ (annualized)
        dividend_yield: Dividend yield q (default: 0.0)
        
    Returns:
        Black-Scholes put option price
        
    Raises:
        ValueError: If any input parameter is invalid
    """
    if spot <= 0 or strike <= 0:
        raise ValueError("Spot and strike must be positive")
    if time_to_maturity < 0:
        raise ValueError("Time to maturity cannot be negative")

    # Expired option: return intrinsic value.
    if time_to_maturity == 0:
        return max(strike - spot, 0.0)

    if volatility <= 0:
        raise ValueError("Volatility must be positive")
    
    sqrt_t = np.sqrt(time_to_maturity)
    d1 = (np.log(spot / strike) + (risk_free_rate - dividend_yield + 0.5 * volatility ** 2) * time_to_maturity) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t
    
    put_price = (
        strike * np.exp(-risk_free_rate * time_to_maturity) * norm.cdf(-d2)
        - spot * np.exp(-dividend_yield * time_to_maturity) * norm.cdf(-d1)
    )
    
    return put_price

