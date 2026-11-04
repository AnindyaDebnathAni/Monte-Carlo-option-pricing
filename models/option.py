"""
Option contract definitions and payoff functions.

This module provides base and derived classes for various option types
used in Monte Carlo pricing simulations.
"""

from abc import ABC, abstractmethod
from typing import Union

import numpy as np


class Option(ABC):
    """
    Abstract base class for option contracts.
    
    All option types must implement the payoff method which calculates
    the option's payoff given the underlying asset price(s).
    
    Attributes:
        strike (float): Strike price of the option
        maturity (float): Time to maturity in years
    """

    #: True when the payoff needs the whole price path (Asian, barrier, ...).
    #: The Monte Carlo engine uses this instead of hard-coding option types.
    requires_full_path: bool = False

    def __init__(self, strike: float, maturity: float):
        """
        Initialize an option contract.
        
        Args:
            strike: Strike price K
            maturity: Time to maturity T (in years)
            
        Raises:
            ValueError: If strike or maturity is non-positive
        """
        if strike <= 0:
            raise ValueError("Strike price must be positive")
        if maturity <= 0:
            raise ValueError("Maturity must be positive")
            
        self.strike = strike
        self.maturity = maturity
    
    @abstractmethod
    def payoff(self, spot_price: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Calculate the option payoff.
        
        Args:
            spot_price: Final spot price(s) of the underlying asset
            
        Returns:
            Payoff value(s) of the option
        """
        pass
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(K={self.strike}, T={self.maturity})"


class EuropeanCall(Option):
    """
    European Call option.
    
    Payoff: max(S_T - K, 0)
    """
    
    def payoff(self, spot_price: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Calculate European call option payoff.
        
        Args:
            spot_price: Final spot price(s) S_T
            
        Returns:
            max(S_T - K, 0)
        """
        return np.maximum(spot_price - self.strike, 0.0)


class EuropeanPut(Option):
    """
    European Put option.
    
    Payoff: max(K - S_T, 0)
    """
    
    def payoff(self, spot_price: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Calculate European put option payoff.
        
        Args:
            spot_price: Final spot price(s) S_T
            
        Returns:
            max(K - S_T, 0)
        """
        return np.maximum(self.strike - spot_price, 0.0)


class _AsianOption(Option):
    """Shared averaging logic for arithmetic-average Asian options."""

    requires_full_path = True

    def __init__(
        self,
        strike: float,
        maturity: float,
        include_initial: bool = False,
    ):
        """
        Initialize an arithmetic-average Asian option.

        Args:
            strike: Strike price K
            maturity: Time to maturity T
            include_initial: If True, include S_0 in the average. The usual
                market convention averages only the observation dates, so
                this defaults to False.
        """
        super().__init__(strike, maturity)
        self.include_initial = include_initial

    def average_price(self, spot_prices: np.ndarray) -> Union[float, np.ndarray]:
        """Compute the arithmetic average over the observation dates."""
        if spot_prices.ndim == 1:
            observations = (
                spot_prices
                if self.include_initial or spot_prices.size <= 1
                else spot_prices[1:]
            )
            return np.mean(observations)

        observations = (
            spot_prices
            if self.include_initial or spot_prices.shape[1] <= 1
            else spot_prices[:, 1:]
        )
        return np.mean(observations, axis=1)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(K={self.strike}, T={self.maturity}, "
            f"include_initial={self.include_initial})"
        )


class AsianCall(_AsianOption):
    """
    Asian Call option (arithmetic average).
    
    Payoff: max(A_T - K, 0) where A_T is the arithmetic average price
    """
    
    def payoff(self, spot_prices: np.ndarray) -> Union[float, np.ndarray]:
        """
        Calculate Asian call option payoff.
        
        Args:
            spot_prices: Array of spot prices along the path (shape: (n_paths, n_steps) or (n_steps,))
            
        Returns:
            max(A_T - K, 0) where A_T is the arithmetic average
        """
        return np.maximum(self.average_price(spot_prices) - self.strike, 0.0)


class AsianPut(_AsianOption):
    """
    Asian Put option (arithmetic average).
    
    Payoff: max(K - A_T, 0) where A_T is the arithmetic average price
    """
    
    def payoff(self, spot_prices: np.ndarray) -> Union[float, np.ndarray]:
        """
        Calculate Asian put option payoff.
        
        Args:
            spot_prices: Array of spot prices along the path (shape: (n_paths, n_steps) or (n_steps,))
            
        Returns:
            max(K - A_T, 0) where A_T is the arithmetic average
        """
        return np.maximum(self.strike - self.average_price(spot_prices), 0.0)


class BarrierCall(Option):
    """
    Barrier Call option (up-and-out).
    
    Payoff: max(S_T - K, 0) if max(S_t) < B, else 0
    """

    requires_full_path = True

    def __init__(self, strike: float, maturity: float, barrier: float):
        """
        Initialize barrier call option.
        
        Args:
            strike: Strike price K
            maturity: Time to maturity T
            barrier: Barrier level B
        """
        super().__init__(strike, maturity)
        if barrier <= 0:
            raise ValueError("Barrier must be positive")
        self.barrier = barrier
    
    def payoff(self, spot_prices: np.ndarray) -> Union[float, np.ndarray]:
        """
        Calculate barrier call option payoff.
        
        Args:
            spot_prices: Array of spot prices along the path (shape: (n_paths, n_steps) or (n_steps,))
            
        Returns:
            max(S_T - K, 0) if barrier not breached, else 0
        """
        if spot_prices.ndim == 1:
            max_price = np.max(spot_prices)
            final_price = spot_prices[-1]
            if max_price >= self.barrier:
                return 0.0
            return np.maximum(final_price - self.strike, 0.0)
        else:
            max_prices = np.max(spot_prices, axis=1)
            final_prices = spot_prices[:, -1]
            payoffs = np.maximum(final_prices - self.strike, 0.0)
            payoffs[max_prices >= self.barrier] = 0.0
            return payoffs
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(K={self.strike}, T={self.maturity}, B={self.barrier})"


class BarrierPut(Option):
    """
    Barrier Put option (down-and-out).
    
    Payoff: max(K - S_T, 0) if min(S_t) > B, else 0
    """

    requires_full_path = True

    def __init__(self, strike: float, maturity: float, barrier: float):
        """
        Initialize barrier put option.
        
        Args:
            strike: Strike price K
            maturity: Time to maturity T
            barrier: Barrier level B
        """
        super().__init__(strike, maturity)
        if barrier <= 0:
            raise ValueError("Barrier must be positive")
        self.barrier = barrier
    
    def payoff(self, spot_prices: np.ndarray) -> Union[float, np.ndarray]:
        """
        Calculate barrier put option payoff.
        
        Args:
            spot_prices: Array of spot prices along the path (shape: (n_paths, n_steps) or (n_steps,))
            
        Returns:
            max(K - S_T, 0) if barrier not breached, else 0
        """
        if spot_prices.ndim == 1:
            min_price = np.min(spot_prices)
            final_price = spot_prices[-1]
            if min_price <= self.barrier:
                return 0.0
            return np.maximum(self.strike - final_price, 0.0)
        else:
            min_prices = np.min(spot_prices, axis=1)
            final_prices = spot_prices[:, -1]
            payoffs = np.maximum(self.strike - final_prices, 0.0)
            payoffs[min_prices <= self.barrier] = 0.0
            return payoffs
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(K={self.strike}, T={self.maturity}, B={self.barrier})"

