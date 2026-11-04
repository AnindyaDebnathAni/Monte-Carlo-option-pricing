"""
Live Market Data Option Pricing Example

This script demonstrates Monte Carlo option pricing using real-world
stock market data fetched from Yahoo Finance.
"""

import warnings

import matplotlib
import numpy as np

matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

# Suppress only the noisy third-party warnings we do not control.
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)

from models.option import EuropeanCall, EuropeanPut
from monte_carlo import MonteCarloPricer
from utils.black_scholes import black_scholes_call, black_scholes_put
from utils.market_data import get_multiple_stocks, get_stock_parameters
from utils.plotting import plot_comparison


def price_real_stock_option(ticker: str, strike: float, days_to_expiry: float):
    """
    Price a real option on a real stock using live market data.
    
    Args:
        ticker: Stock ticker (e.g., 'AAPL', 'GOOGL', 'MSFT')
        strike: Option strike price
        days_to_expiry: Days until option expiration
    """
    print("\n" + "=" * 70)
    print(f"Real Market Data Option Pricing: {ticker}")
    print("=" * 70)
    
    try:
        # Fetch real market data
        market_params = get_stock_parameters(ticker, period="1y", risk_free_rate=0.05)
        
        S0 = market_params['spot_price']
        sigma = market_params['volatility']
        r = market_params['risk_free_rate']
        T = days_to_expiry / 365.0  # Convert days to years
        
        print("\nOption Parameters:")
        print(f"  Spot Price (Current): ${S0:.2f}")
        print(f"  Strike Price (K): ${strike:.2f}")
        print(f"  Days to Expiry: {days_to_expiry}")
        print(f"  Time to Maturity (T): {T:.4f} years")
        print(f"  Volatility (sig): {sigma*100:.2f}%")
        print(f"  Risk-free Rate (r): {r*100:.2f}%")
        
        # Create European Call option
        call_option = EuropeanCall(strike=strike, maturity=T)
        pricer = MonteCarloPricer(spot_price=S0, risk_free_rate=r, volatility=sigma, seed=42)
        
        # Price using Monte Carlo
        print("\nPricing European Call using Monte Carlo...")
        mc_call_price, mc_call_std, _ = pricer.price(
            option=call_option,
            n_paths=100000,
            n_steps=252,
            return_paths=False
        )
        
        # Price using Black-Scholes
        bs_call_price = black_scholes_call(S0, strike, T, r, sigma)
        
        print("\nEuropean Call Results:")
        print(f"  Monte Carlo Price: ${mc_call_price:.4f} ± ${mc_call_std:.4f}")
        print(f"  Black-Scholes Price: ${bs_call_price:.4f}")
        print(f"  Difference: ${abs(mc_call_price - bs_call_price):.4f} ({(abs(mc_call_price - bs_call_price)/bs_call_price)*100:.2f}%)")
        
        # Price European Put
        put_option = EuropeanPut(strike=strike, maturity=T)
        mc_put_price, mc_put_std, _ = pricer.price(
            option=put_option,
            n_paths=100000,
            n_steps=252,
            return_paths=False
        )
        
        bs_put_price = black_scholes_put(S0, strike, T, r, sigma)
        
        print("\nEuropean Put Results:")
        print(f"  Monte Carlo Price: ${mc_put_price:.4f} ± ${mc_put_std:.4f}")
        print(f"  Black-Scholes Price: ${bs_put_price:.4f}")
        print(f"  Difference: ${abs(mc_put_price - bs_put_price):.4f} ({(abs(mc_put_price - bs_put_price)/bs_put_price)*100:.2f}%)")
        
        # Put-Call Parity Check
        parity_lhs = mc_call_price - mc_put_price
        parity_rhs = S0 - strike * np.exp(-r * T)
        # Both options use the same seed, so the gap is driven by the
        # sampling error of the underlying, not by independent noise.
        parity_tolerance = max(0.01, 3.0 * max(mc_call_std, mc_put_std))
        print("\nPut-Call Parity Check:")
        print(f"  C - P = ${parity_lhs:.4f}")
        print(f"  S - K*e^(-r*T) = ${parity_rhs:.4f}")
        print(
            f"  Parity holds within 3 SE (${parity_tolerance:.4f}): "
            f"{abs(parity_lhs - parity_rhs) < parity_tolerance}"
        )
        
        # Generate comparison plot
        fig = plot_comparison(mc_call_price, bs_call_price, mc_call_std, 
                             option_type=f"{ticker} European Call")
        filename = f"{ticker.lower()}_call_comparison.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"\nSaved plot: {filename}")
        plt.close('all')
        
        return {
            'ticker': ticker,
            'spot_price': S0,
            'volatility': sigma,
            'call_price': mc_call_price,
            'put_price': mc_put_price,
            'bs_call': bs_call_price,
            'bs_put': bs_put_price
        }
        
    except Exception as e:
        print(f"Error: {e}")
        print("Note: Make sure you have yfinance installed: pip install yfinance")
        return None


def compare_multiple_stocks(tickers: list, strike_mult: float = 1.0, days: float = 30):
    """
    Compare option prices across multiple stocks.
    
    Args:
        tickers: List of stock tickers
        strike_mult: Strike as multiple of current price (default: 1.0 = ATM)
        days: Days to expiry
    """
    print("\n" + "=" * 70)
    print("MULTI-STOCK OPTION COMPARISON")
    print("=" * 70)
    
    try:
        market_data = get_multiple_stocks(tickers, period="1y")
        
        results = []
        for ticker in tickers:
            if ticker in market_data:
                params = market_data[ticker]
                strike = params['spot_price'] * strike_mult
                result = price_real_stock_option(ticker, strike, days)
                if result:
                    results.append(result)
        
        # Summary table
        if results:
            print("\n" + "=" * 70)
            print("SUMMARY TABLE")
            print("=" * 70)
            print(f"{'Ticker':<8} {'Spot':<10} {'Vol':<8} {'Call(MC)':<12} {'Call(BS)':<12} {'Put(MC)':<12}")
            print("-" * 70)
            for r in results:
                print(f"{r['ticker']:<8} ${r['spot_price']:<9.2f} {r['volatility']*100:<7.2f}% "
                      f"${r['call_price']:<11.4f} ${r['bs_call']:<11.4f} ${r['put_price']:<11.4f}")
        
        return results
        
    except Exception as e:
        print(f"Error: {e}")
        print("Note: Make sure you have yfinance installed: pip install yfinance")
        return None


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("LIVE MARKET DATA - MONTE CARLO OPTION PRICING")
    print("=" * 70)
    
    # Example 1: Single stock - Apple (AAPL)
    print("\n[EXAMPLE 1] Pricing options on Apple stock")
    aapl_result = price_real_stock_option(ticker='AAPL', strike=180, days_to_expiry=30)
    
    # Example 2: Single stock - Microsoft (MSFT)
    print("\n[EXAMPLE 2] Pricing options on Microsoft stock")
    msft_result = price_real_stock_option(ticker='MSFT', strike=450, days_to_expiry=60)
    
    # Example 3: Compare multiple stocks
    print("\n[EXAMPLE 3] Comparing multiple stocks")
    tickers = ['AAPL', 'GOOGL', 'MSFT', 'AMZN']
    comparison = compare_multiple_stocks(tickers, strike_mult=1.0, days=30)
    
    print("\n" + "=" * 70)
    print("LIVE MARKET ANALYSIS COMPLETE!")
    print("=" * 70 + "\n")
