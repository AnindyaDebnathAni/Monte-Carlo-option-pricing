"""
Visualization utilities for Monte Carlo option pricing results.

This module provides functions to plot price paths, histograms,
convergence analysis, and comparisons with analytical solutions.
"""

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


def plot_price_paths(
    price_paths: np.ndarray,
    time_grid: np.ndarray,
    n_paths_to_plot: int = 10,
    title: str = "Simulated Price Paths",
    figsize: Tuple[int, int] = (10, 6),
    seed: Optional[int] = None,
) -> plt.Figure:
    """
    Plot a sample of simulated price paths.
    
    Args:
        price_paths: Array of price paths (shape: (n_paths, n_steps))
        time_grid: Time points for the x-axis
        n_paths_to_plot: Number of paths to display (default: 10)
        title: Plot title
        figsize: Figure size (width, height)
        seed: Optional seed for reproducible path sampling
        
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    n_paths = price_paths.shape[0]
    n_to_plot = min(n_paths_to_plot, n_paths)
    
    # Plot a reproducible random sample of paths
    rng = np.random.default_rng(seed)
    indices = rng.choice(n_paths, size=n_to_plot, replace=False)
    
    for idx in indices:
        ax.plot(time_grid, price_paths[idx, :], alpha=0.6, linewidth=0.8)
    
    ax.set_xlabel("Time (years)", fontsize=12)
    ax.set_ylabel("Asset Price", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_price_histogram(
    final_prices: np.ndarray,
    option_type: str = "Option",
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """
    Plot histogram of final asset prices.
    
    Args:
        final_prices: Array of final prices from all simulations
        option_type: Type of option (for title)
        figsize: Figure size (width, height)
        
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.hist(final_prices, bins=50, density=True, alpha=0.7, edgecolor='black')
    ax.axvline(np.mean(final_prices), color='red', linestyle='--', 
               linewidth=2, label=f'Mean: ${np.mean(final_prices):.2f}')
    ax.axvline(np.median(final_prices), color='green', linestyle='--', 
               linewidth=2, label=f'Median: ${np.median(final_prices):.2f}')
    
    ax.set_xlabel("Final Asset Price", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(f"Distribution of Final Prices - {option_type}", fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_convergence(
    n_simulations: np.ndarray,
    mc_prices: np.ndarray,
    analytical_price: Optional[float] = None,
    title: str = "Monte Carlo Convergence",
    figsize: Tuple[int, int] = (12, 6)
) -> plt.Figure:
    """
    Plot Monte Carlo price convergence as a function of number of simulations.
    
    Args:
        n_simulations: Array of number of simulations used
        mc_prices: Array of Monte Carlo prices for each simulation count
        analytical_price: Analytical price for comparison (optional)
        title: Plot title
        figsize: Figure size (width, height)
        
    Returns:
        matplotlib Figure object
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # Plot 1: Price convergence
    ax1.plot(n_simulations, mc_prices, 'b-', linewidth=2, label='Monte Carlo Price')
    if analytical_price is not None:
        ax1.axhline(analytical_price, color='r', linestyle='--', 
                   linewidth=2, label=f'Analytical: ${analytical_price:.4f}')
    ax1.set_xlabel("Number of Simulations", fontsize=12)
    ax1.set_ylabel("Option Price", fontsize=12)
    ax1.set_title("Price Convergence", fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Error convergence (if analytical price available)
    if analytical_price is not None:
        errors = np.abs(mc_prices - analytical_price)
        ax2.loglog(n_simulations, errors, 'g-', linewidth=2, label='Absolute Error')
        # Reference line: 1/sqrt(N)
        ref_line = errors[0] * np.sqrt(n_simulations[0] / n_simulations)
        ax2.loglog(n_simulations, ref_line, 'r--', linewidth=1, 
                  alpha=0.7, label='1/√N reference')
        ax2.set_xlabel("Number of Simulations", fontsize=12)
        ax2.set_ylabel("Absolute Error", fontsize=12)
        ax2.set_title("Error Convergence", fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
    else:
        ax2.axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


def plot_comparison(
    mc_price: float,
    analytical_price: float,
    mc_std: float,
    option_type: str = "Option",
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """
    Create a bar chart comparing Monte Carlo and analytical prices.
    
    Args:
        mc_price: Monte Carlo option price
        analytical_price: Analytical option price
        mc_std: Standard deviation of Monte Carlo estimate
        option_type: Type of option (for title)
        figsize: Figure size (width, height)
        
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    methods = ['Monte Carlo', 'Analytical (BS)']
    prices = [mc_price, analytical_price]
    errors = [mc_std, 0]
    
    x_pos = np.arange(len(methods))
    bars = ax.bar(x_pos, prices, yerr=errors, capsize=10, 
                  alpha=0.7, color=['steelblue', 'coral'], edgecolor='black')
    
    # Add value labels on bars
    for i, (price, error) in enumerate(zip(prices, errors)):
        ax.text(i, price + error + 0.01 * max(prices), 
               f'${price:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel("Option Price", fontsize=12)
    ax.set_title(f"Price Comparison - {option_type}", fontsize=14, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(methods)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add difference text (guard against a zero analytical price)
    diff = abs(mc_price - analytical_price)
    if analytical_price != 0:
        label = f'Difference: ${diff:.4f} ({(diff / abs(analytical_price)) * 100:.2f}%)'
    else:
        label = f'Difference: ${diff:.4f}'
    ax.text(0.5, 0.95, label,
           transform=ax.transAxes, ha='center', va='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
           fontsize=11)
    
    plt.tight_layout()
    return fig

