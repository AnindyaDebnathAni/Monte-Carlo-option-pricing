"""
Main script demonstrating Monte Carlo option pricing.

This script provides example usage of the Monte Carlo pricing engine
for various option types, including comparisons with Black-Scholes
analytical solutions.
"""

import matplotlib.pyplot as plt
import numpy as np

from models.option import AsianCall, BarrierCall, EuropeanCall, EuropeanPut
from monte_carlo import NUMBA_AVAILABLE, MonteCarloPricer
from utils.black_scholes import black_scholes_call, black_scholes_put
from utils.plotting import plot_comparison, plot_convergence, plot_price_histogram, plot_price_paths


def example_european_call():
    """Example: Price a European call option."""
    print("=" * 70)
    print("Example 1: European Call Option")
    print("=" * 70)
    
    # Market parameters
    S0 = 100.0      # Initial spot price
    K = 100.0       # Strike price
    r = 0.05        # Risk-free rate (5%)
    sigma = 0.2     # Volatility (20%)
    T = 1.0         # Time to maturity (1 year)
    
    # Create option and pricer
    option = EuropeanCall(strike=K, maturity=T)
    pricer = MonteCarloPricer(spot_price=S0, risk_free_rate=r, volatility=sigma, seed=42)
    
    # Price using Monte Carlo
    print("\nMarket Parameters:")
    print(f"  Spot Price (S0): ${S0:.2f}")
    print(f"  Strike Price (K): ${K:.2f}")
    print(f"  Risk-free Rate (r): {r*100:.2f}%")
    print(f"  Volatility (σ): {sigma*100:.2f}%")
    print(f"  Time to Maturity (T): {T:.2f} years")
    
    print("\nRunning Monte Carlo simulation...")
    mc_price, mc_std, paths = pricer.price(
        option=option,
        n_paths=100000,
        n_steps=252,
        use_numba=False,
        return_paths=True
    )
    
    # Calculate Black-Scholes price
    bs_price = black_scholes_call(S0, K, T, r, sigma)
    
    print("\nResults:")
    print(f"  Monte Carlo Price: ${mc_price:.4f} ± ${mc_std:.4f}")
    print(f"  Black-Scholes Price: ${bs_price:.4f}")
    print(f"  Difference: ${abs(mc_price - bs_price):.4f} ({(abs(mc_price - bs_price)/bs_price)*100:.2f}%)")
    
    # Generate plots
    time_grid = np.linspace(0, T, paths.shape[1])
    
    fig1 = plot_price_paths(paths, time_grid, n_paths_to_plot=20, 
                            title="European Call - Simulated Price Paths")
    plt.savefig("european_call_paths.png", dpi=150, bbox_inches='tight')
    print("\nSaved plot: european_call_paths.png")
    
    fig2 = plot_price_histogram(paths[:, -1], option_type="European Call")
    plt.savefig("european_call_histogram.png", dpi=150, bbox_inches='tight')
    print("Saved plot: european_call_histogram.png")
    
    fig3 = plot_comparison(mc_price, bs_price, mc_std, option_type="European Call")
    plt.savefig("european_call_comparison.png", dpi=150, bbox_inches='tight')
    print("Saved plot: european_call_comparison.png")
    
    # Convergence analysis
    print("\nRunning convergence analysis...")
    n_sims, prices = pricer.price_convergence(option, max_paths=50000, n_points=15)
    fig4 = plot_convergence(n_sims, prices, analytical_price=bs_price,
                           title="European Call - Monte Carlo Convergence")
    plt.savefig("european_call_convergence.png", dpi=150, bbox_inches='tight')
    print("Saved plot: european_call_convergence.png")
    
    plt.close('all')
    print("\n" + "=" * 70 + "\n")


def example_european_put():
    """Example: Price a European put option."""
    print("=" * 70)
    print("Example 2: European Put Option")
    print("=" * 70)
    
    # Market parameters
    S0 = 100.0
    K = 105.0       # Out-of-the-money put
    r = 0.05
    sigma = 0.25
    T = 0.5         # 6 months
    
    option = EuropeanPut(strike=K, maturity=T)
    pricer = MonteCarloPricer(spot_price=S0, risk_free_rate=r, volatility=sigma, seed=42)
    
    print("\nMarket Parameters:")
    print(f"  Spot Price (S0): ${S0:.2f}")
    print(f"  Strike Price (K): ${K:.2f}")
    print(f"  Risk-free Rate (r): {r*100:.2f}%")
    print(f"  Volatility (σ): {sigma*100:.2f}%")
    print(f"  Time to Maturity (T): {T:.2f} years")
    
    mc_price, mc_std, paths = pricer.price(
        option=option,
        n_paths=100000,
        n_steps=126,  # Daily steps for 6 months
        return_paths=True
    )
    
    bs_price = black_scholes_put(S0, K, T, r, sigma)
    
    print("\nResults:")
    print(f"  Monte Carlo Price: ${mc_price:.4f} ± ${mc_std:.4f}")
    print(f"  Black-Scholes Price: ${bs_price:.4f}")
    print(f"  Difference: ${abs(mc_price - bs_price):.4f} ({(abs(mc_price - bs_price)/bs_price)*100:.2f}%)")
    
    time_grid = np.linspace(0, T, paths.shape[1])
    fig = plot_comparison(mc_price, bs_price, mc_std, option_type="European Put")
    plt.savefig("european_put_comparison.png", dpi=150, bbox_inches='tight')
    print("\nSaved plot: european_put_comparison.png")
    plt.close('all')
    print("\n" + "=" * 70 + "\n")


def example_asian_option():
    """Example: Price an Asian call option."""
    print("=" * 70)
    print("Example 3: Asian Call Option (Arithmetic Average)")
    print("=" * 70)
    
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    
    option = AsianCall(strike=K, maturity=T)
    pricer = MonteCarloPricer(spot_price=S0, risk_free_rate=r, volatility=sigma, seed=42)
    
    print("\nMarket Parameters:")
    print(f"  Spot Price (S0): ${S0:.2f}")
    print(f"  Strike Price (K): ${K:.2f}")
    print(f"  Risk-free Rate (r): {r*100:.2f}%")
    print(f"  Volatility (σ): {sigma*100:.2f}%")
    print(f"  Time to Maturity (T): {T:.2f} years")
    print("\nNote: Asian options have no closed-form solution.")
    
    mc_price, mc_std, paths = pricer.price(
        option=option,
        n_paths=100000,
        n_steps=252,
        return_paths=True
    )
    
    print("\nResults:")
    print(f"  Monte Carlo Price: ${mc_price:.4f} ± ${mc_std:.4f}")
    
    # Compare with European call for reference
    european_call = EuropeanCall(strike=K, maturity=T)
    euro_price, _, _ = pricer.price(option=european_call, n_paths=100000, n_steps=252)
    bs_euro = black_scholes_call(S0, K, T, r, sigma)
    
    print("\nFor comparison:")
    print(f"  European Call (MC): ${euro_price:.4f}")
    print(f"  European Call (BS): ${bs_euro:.4f}")
    print("  Asian Call is typically cheaper due to averaging effect.")
    
    time_grid = np.linspace(0, T, paths.shape[1])
    fig = plot_price_paths(paths, time_grid, n_paths_to_plot=15,
                          title="Asian Call - Simulated Price Paths")
    plt.savefig("asian_call_paths.png", dpi=150, bbox_inches='tight')
    print("\nSaved plot: asian_call_paths.png")
    plt.close('all')
    print("\n" + "=" * 70 + "\n")


def example_barrier_option():
    """Example: Price a barrier call option."""
    print("=" * 70)
    print("Example 4: Barrier Call Option (Up-and-Out)")
    print("=" * 70)
    
    S0 = 100.0
    K = 100.0
    B = 130.0       # Barrier level
    r = 0.05
    sigma = 0.2
    T = 1.0
    
    option = BarrierCall(strike=K, maturity=T, barrier=B)
    pricer = MonteCarloPricer(spot_price=S0, risk_free_rate=r, volatility=sigma, seed=42)
    
    print("\nMarket Parameters:")
    print(f"  Spot Price (S0): ${S0:.2f}")
    print(f"  Strike Price (K): ${K:.2f}")
    print(f"  Barrier Level (B): ${B:.2f}")
    print(f"  Risk-free Rate (r): {r*100:.2f}%")
    print(f"  Volatility (σ): {sigma*100:.2f}%")
    print(f"  Time to Maturity (T): {T:.2f} years")
    
    mc_price, mc_std, paths = pricer.price(
        option=option,
        n_paths=100000,
        n_steps=252,
        return_paths=True
    )
    
    print("\nResults:")
    print(f"  Monte Carlo Price: ${mc_price:.4f} ± ${mc_std:.4f}")
    
    # Compare with European call
    european_call = EuropeanCall(strike=K, maturity=T)
    euro_price, _, _ = pricer.price(option=european_call, n_paths=100000, n_steps=252)
    bs_euro = black_scholes_call(S0, K, T, r, sigma)
    
    print("\nFor comparison:")
    print(f"  European Call (BS): ${bs_euro:.4f}")
    print(f"  Barrier Call (Up-and-Out): ${mc_price:.4f}")
    print("  Barrier option is cheaper due to knock-out feature.")
    
    time_grid = np.linspace(0, T, paths.shape[1])
    fig = plot_price_paths(paths, time_grid, n_paths_to_plot=20,
                          title="Barrier Call - Simulated Price Paths")
    plt.axhline(B, color='r', linestyle='--', linewidth=2, label=f'Barrier: ${B:.2f}')
    plt.legend()
    plt.savefig("barrier_call_paths.png", dpi=150, bbox_inches='tight')
    print("\nSaved plot: barrier_call_paths.png")
    plt.close('all')
    print("\n" + "=" * 70 + "\n")


def example_numba_performance():
    """Example: Compare performance of NumPy vs Numba implementations."""
    print("=" * 70)
    print("Example 5: Performance Comparison (NumPy vs Numba)")
    print("=" * 70)
    
    if not NUMBA_AVAILABLE:
        print("\nNumba is not installed - skipping this example.")
        print("Install it with: pip install numba")
        print("\n" + "=" * 70 + "\n")
        return
    
    import time
    
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    
    # A path-dependent option is used so Numba actually builds the paths
    # (European options take the terminal-price fast path).
    option = AsianCall(strike=K, maturity=T)
    pricer = MonteCarloPricer(spot_price=S0, risk_free_rate=r, volatility=sigma, seed=42)
    
    n_paths = 500000
    n_steps = 252
    
    # Warm up the JIT compiler so compilation time is not measured.
    pricer.generate_paths(n_paths=1000, n_steps=10, maturity=T, use_numba=True)
    
    print(f"\nTesting with {n_paths:,} paths and {n_steps} steps...")
    
    # NumPy version
    start = time.perf_counter()
    price_numpy, _, _ = pricer.price(option=option, n_paths=n_paths, n_steps=n_steps, use_numba=False)
    time_numpy = time.perf_counter() - start
    
    # Numba version
    start = time.perf_counter()
    price_numba, _, _ = pricer.price(option=option, n_paths=n_paths, n_steps=n_steps, use_numba=True)
    time_numba = time.perf_counter() - start
    
    print("\nResults:")
    print(f"  NumPy Price: ${price_numpy:.4f} (Time: {time_numpy:.3f}s)")
    print(f"  Numba Price: ${price_numba:.4f} (Time: {time_numba:.3f}s)")
    if time_numba > 0:
        print(f"  Speedup: {time_numpy/time_numba:.2f}x")
    print(f"  Price Difference: ${abs(price_numpy - price_numba):.6f}")
    
    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Monte Carlo Option Pricing - Examples")
    print("=" * 70 + "\n")
    
    # Run examples
    example_european_call()
    example_european_put()
    example_asian_option()
    example_barrier_option()
    example_numba_performance()
    
    print("All examples completed!")
    print("Check the generated PNG files for visualizations.\n")

