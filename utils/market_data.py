"""
Real-world market data fetching and analysis.

This module provides functions to fetch live stock prices and calculate
historical volatility from real market data using yfinance.
"""


import numpy as np
import pandas as pd


def fetch_stock_data(
    ticker: str,
    period: str = "1y"
) -> pd.DataFrame:
    """
    Fetch historical stock price data from Yahoo Finance.
    
    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'MSFT')
        period: Time period for historical data ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'max')
        
    Returns:
        DataFrame with OHLCV data
        
    Raises:
        ImportError: If yfinance is not installed
        Exception: If ticker data cannot be fetched
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("yfinance is required. Install with: pip install yfinance")
    
    try:
        data = yf.download(
            ticker,
            period=period,
            progress=False,
            auto_adjust=True,
            threads=False,
        )
        if data.empty:
            raise ValueError(f"No data found for ticker: {ticker}")

        # Newer yfinance versions can return a MultiIndex for a single
        # ticker; flatten it so downstream code sees simple column names.
        if isinstance(data.columns, pd.MultiIndex):
            try:
                data.columns = data.columns.get_level_values(0)
            except (IndexError, KeyError):
                data.columns = [
                    "_".join(str(part) for part in col if part)
                    for col in data.columns
                ]

        return data
    except Exception as e:
        raise Exception(f"Error fetching data for {ticker}: {str(e)}")


def calculate_historical_volatility(
    prices: np.ndarray,
    periods_per_year: int = 252,
    ddof: int = 1,
) -> float:
    """
    Calculate historical volatility (annualized standard deviation of returns).
    
    Args:
        prices: Array of historical prices
        periods_per_year: Trading periods per year (default: 252 for daily data)
        ddof: Delta degrees of freedom for the standard deviation (default: 1)
        
    Returns:
        Annualized volatility (sigma)
    """
    if len(prices) < 2:
        raise ValueError("At least 2 prices required to calculate volatility")
    
    # Remove NaN values
    prices = prices[~np.isnan(prices)]
    
    if len(prices) < 2:
        raise ValueError("Not enough valid prices to calculate volatility")
    
    # Calculate daily log returns
    log_returns = np.diff(np.log(prices))
    
    # Remove any inf or nan values that might result
    log_returns = log_returns[np.isfinite(log_returns)]
    
    if len(log_returns) == 0:
        raise ValueError("No valid returns calculated")
    
    # Calculate standard deviation and annualize
    daily_volatility = np.std(log_returns, ddof=ddof)
    annualized_volatility = daily_volatility * np.sqrt(periods_per_year)
    
    return annualized_volatility


def get_stock_parameters(
    ticker: str,
    period: str = "1y",
    risk_free_rate: float = 0.05,
    verbose: bool = True,
) -> dict:
    """
    Fetch real market data and calculate option pricing parameters.
    
    Args:
        ticker: Stock ticker symbol
        period: Historical period for volatility calculation
        risk_free_rate: Current risk-free interest rate
        verbose: If True, print a short market-data summary
        
    Returns:
        Dictionary with market parameters:
            - spot_price: Current stock price
            - volatility: Historical annualized volatility
            - risk_free_rate: Risk-free rate
            - ticker: Stock ticker
            - data: Historical price data
    """
    if verbose:
        print(f"Fetching data for {ticker}...")
    
    # Fetch historical data
    data = fetch_stock_data(ticker, period=period)
    
    # Get current spot price (last closing price). squeeze() keeps this
    # working whether yfinance returns a Series or a single-column frame.
    close = data['Close']
    spot_price = float(np.asarray(close, dtype=float).squeeze()[-1])
    
    # Calculate historical volatility from closing prices
    prices = np.asarray(close, dtype=float).squeeze()
    prices = np.atleast_1d(prices)
    volatility = calculate_historical_volatility(prices)
    
    # Get additional statistics
    latest_date = data.index[-1]
    price_range = (float(np.nanmin(prices)), float(np.nanmax(prices)))

    if 'Volume' in data.columns:
        volume = np.asarray(data['Volume'], dtype=float).squeeze()
        avg_daily_volume = float(np.nanmean(np.atleast_1d(volume)))
    else:
        avg_daily_volume = float('nan')
    
    if verbose:
        print(f"\nMarket Data for {ticker}:")
        print(f"  Date: {latest_date.strftime('%Y-%m-%d')}")
        print(f"  Current Price: ${spot_price:.2f}")
        print(f"  Historical Volatility (1y): {volatility*100:.2f}%")
        print(f"  Price Range (1y): ${price_range[0]:.2f} - ${price_range[1]:.2f}")
        if np.isfinite(avg_daily_volume):
            print(f"  Avg Daily Volume: {avg_daily_volume:,.0f}")
        print(f"  Risk-free Rate: {risk_free_rate*100:.2f}%")
    
    return {
        'spot_price': spot_price,
        'volatility': volatility,
        'risk_free_rate': risk_free_rate,
        'ticker': ticker,
        'data': data,
        'latest_date': latest_date,
        'price_range': price_range,
        'avg_daily_volume': avg_daily_volume
    }


def get_multiple_stocks(
    tickers: list,
    period: str = "1y",
    risk_free_rate: float = 0.05
) -> dict:
    """
    Fetch market data for multiple stocks.
    
    Args:
        tickers: List of stock ticker symbols
        period: Historical period for volatility calculation
        risk_free_rate: Current risk-free interest rate
        
    Returns:
        Dictionary with parameters for each stock
    """
    results = {}
    for ticker in tickers:
        try:
            results[ticker] = get_stock_parameters(ticker, period, risk_free_rate)
            print()
        except Exception as e:
            print(f"Error fetching {ticker}: {e}\n")
    
    return results
