"""
Utility functions for Monte Carlo option pricing.

This package contains helper functions for Black-Scholes pricing,
visualization, market data fetching, and other utilities.
"""

from .black_scholes import black_scholes_call, black_scholes_put
from .market_data import (
    calculate_historical_volatility,
    fetch_stock_data,
    get_multiple_stocks,
    get_stock_parameters,
)
from .plotting import plot_comparison, plot_convergence, plot_price_histogram, plot_price_paths

__all__ = [
    'black_scholes_call',
    'black_scholes_put',
    'plot_price_paths',
    'plot_price_histogram',
    'plot_convergence',
    'plot_comparison',
    'fetch_stock_data',
    'calculate_historical_volatility',
    'get_stock_parameters',
    'get_multiple_stocks',
]

