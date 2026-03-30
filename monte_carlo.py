"""
Monte Carlo option pricing engine.

This module implements the Monte Carlo simulation method for pricing
various option types using Geometric Brownian Motion (GBM) under the
risk-neutral measure.
"""

from typing import Optional, Tuple
import numpy as np
from numba import jit

from models.option import Option


class MonteCarloPricer:
    """
    Monte Carlo pricer for options using Geometric Brownian Motion.
    
    Simulates asset price paths under the risk-neutral measure:
        dS = r*S*dt + σ*S*dW
    
    where:
        r: risk-free rate
        σ: volatility
        dW: Wiener process increment
    """
    
    def __init__(
        self,
        spot_price: float,
        risk_free_rate: float,
        volatility: float,
        seed: Optional[int] = None
    ):
        """
        Initialize the Monte Carlo pricer.
        
        Args:
            spot_price: Initial spot price S_0
            risk_free_rate: Risk-free interest rate r
            volatility: Volatility σ (annualized)
            seed: Random seed for reproducibility (optional)
            
        Raises:
            ValueError: If any parameter is invalid
        """
        if spot_price <= 0:
            raise ValueError("Spot price must be positive")
        if volatility <= 0:
            raise ValueError("Volatility must be positive")
        
        self.spot_price = spot_price
        self.risk_free_rate = risk_free_rate
        self.volatility = volatility
        self.seed = seed
        
        if seed is not None:
            np.random.seed(seed)
    
    def generate_paths(
        self,
        n_paths: int,
        n_steps: int,
        maturity: float,
        use_numba: bool = False
    ) -> np.ndarray:
        """
        Generate asset price paths using Geometric Brownian Motion.
        
        Uses Euler discretization:
            S_{t+Δt} = S_t * exp((r - σ²/2)*Δt + σ*√Δt*Z)
        
        where Z ~ N(0,1) is a standard normal random variable.
        
        Args:
            n_paths: Number of simulation paths
            n_steps: Number of time steps
            maturity: Time to maturity T (in years)
            use_numba: If True, use Numba-accelerated version (default: False)
            
        Returns:
            Array of price paths (shape: (n_paths, n_steps+1))
            First column contains initial spot price
        """
        if use_numba:
            return self._generate_paths_numba(
                self.spot_price,
                self.risk_free_rate,
                self.volatility,
                n_paths,
                n_steps,
                maturity
            )
        else:
            return self._generate_paths_numpy(
                self.spot_price,
                self.risk_free_rate,
                self.volatility,
                n_paths,
                n_steps,
                maturity
            )
    
    def _generate_paths_numpy(
        self,
        spot: float,
        rate: float,
        vol: float,
        n_paths: int,
        n_steps: int,
        maturity: float
    ) -> np.ndarray:
        """Vectorized NumPy implementation of path generation."""
        dt = maturity / n_steps
        drift = (rate - 0.5 * vol ** 2) * dt
        diffusion = vol * np.sqrt(dt)
        
        # Generate random increments
        random_shocks = np.random.standard_normal((n_paths, n_steps))
        
        # Compute log returns
        log_returns = drift + diffusion * random_shocks
        
        # Compute cumulative returns
        cumulative_returns = np.cumsum(log_returns, axis=1)
        
        # Initialize paths with spot price
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = spot
        
        # Apply exponential to get prices
        paths[:, 1:] = spot * np.exp(cumulative_returns)
        
        return paths
    
    @staticmethod
    @jit(nopython=True)
    def _generate_paths_numba(
        spot: float,
        rate: float,
        vol: float,
        n_paths: int,
        n_steps: int,
        maturity: float
    ) -> np.ndarray:
        """
        Numba-accelerated path generation.
        
        This version is significantly faster for large numbers of paths
        but requires numba to be installed.
        """
        dt = maturity / n_steps
        drift = (rate - 0.5 * vol * vol) * dt
        diffusion = vol * np.sqrt(dt)
        
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = spot
        
        for i in range(n_paths):
            for j in range(n_steps):
                z = np.random.standard_normal()
                paths[i, j + 1] = paths[i, j] * np.exp(drift + diffusion * z)
        
        return paths
    
    def price(
        self,
        option: Option,
        n_paths: int = 100000,
        n_steps: int = 252,
        use_numba: bool = False,
        return_paths: bool = False
    ) -> Tuple[float, float, Optional[np.ndarray]]:
        """
        Price an option using Monte Carlo simulation.
        
        The option price is calculated as the discounted expected payoff:
            Price = e^(-r*T) * E[Payoff(S_T)]
        
        Args:
            option: Option contract to price
            n_paths: Number of simulation paths (default: 100000)
            n_steps: Number of time steps (default: 252, daily steps)
            use_numba: If True, use Numba-accelerated path generation (default: False)
            return_paths: If True, return the generated paths (default: False)
            
        Returns:
            Tuple of (option_price, standard_error, paths)
            - option_price: Estimated option price
            - standard_error: Standard error of the estimate
            - paths: Price paths array if return_paths=True, else None
        """
        # Generate price paths
        paths = self.generate_paths(
            n_paths=n_paths,
            n_steps=n_steps,
            maturity=option.maturity,
            use_numba=use_numba
        )
        
        # Calculate payoffs
        # For European options, we only need final prices
        # For path-dependent options, we need the full path
        from models.option import AsianCall, AsianPut, BarrierCall, BarrierPut
        
        if isinstance(option, (AsianCall, AsianPut, BarrierCall, BarrierPut)):
            # Path-dependent options need full path
            payoffs = option.payoff(paths)
        else:
            # European options only need final prices
            final_prices = paths[:, -1]
            payoffs = option.payoff(final_prices)
        
        # Discount to present value
        discount_factor = np.exp(-self.risk_free_rate * option.maturity)
        discounted_payoffs = discount_factor * payoffs
        
        # Calculate statistics
        option_price = np.mean(discounted_payoffs)
        standard_error = np.std(discounted_payoffs) / np.sqrt(n_paths)
        
        if return_paths:
            return option_price, standard_error, paths
        else:
            return option_price, standard_error, None
    
    def price_convergence(
        self,
        option: Option,
        n_steps: int = 252,
        max_paths: int = 100000,
        n_points: int = 20,
        use_numba: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate option price for increasing numbers of simulations.
        
        Useful for convergence analysis and plotting.
        
        Args:
            option: Option contract to price
            n_steps: Number of time steps
            max_paths: Maximum number of paths to simulate
            n_points: Number of points in convergence analysis
            use_numba: If True, use Numba-accelerated path generation
            
        Returns:
            Tuple of (n_simulations_array, prices_array)
        """
        n_simulations = np.logspace(2, np.log10(max_paths), n_points).astype(int)
        prices = np.zeros(len(n_simulations))
        
        for i, n_paths in enumerate(n_simulations):
            price, _, _ = self.price(
                option=option,
                n_paths=n_paths,
                n_steps=n_steps,
                use_numba=use_numba,
                return_paths=False
            )
            prices[i] = price
        
        return n_simulations, prices

