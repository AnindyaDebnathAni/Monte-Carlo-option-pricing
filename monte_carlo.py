"""
Monte Carlo option pricing engine.

This module implements the Monte Carlo simulation method for pricing
various option types using Geometric Brownian Motion (GBM) under the
risk-neutral measure.

Key features
------------
* Reproducible simulations via ``numpy.random.Generator`` (the ``seed``
  argument is honoured for every call).
* Chunked simulation when the full path array is not requested, so large
  path counts do not require gigabytes of memory.
* Optional Numba acceleration (the package imports fine without Numba).
* Optional antithetic variates for variance reduction.
* Confidence intervals and a bump-and-reprice Greeks helper.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

try:  # Numba is optional: the NumPy implementation must always work.
    from numba import jit as _numba_jit

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when numba is absent
    _numba_jit = None
    NUMBA_AVAILABLE = False

from models.option import Option

if NUMBA_AVAILABLE:

    @_numba_jit(nopython=True, cache=True)  # type: ignore[misc]
    def _paths_from_shocks_numba(
        spot: float,
        drift: float,
        diffusion: float,
        shocks: np.ndarray,
    ) -> np.ndarray:
        """Build GBM paths from pre-generated shocks using a Numba loop."""
        n_paths, n_steps = shocks.shape
        paths = np.empty((n_paths, n_steps + 1), dtype=np.float64)
        paths[:, 0] = spot
        for i in range(n_paths):
            price = spot
            for j in range(n_steps):
                price = price * np.exp(drift + diffusion * shocks[i, j])
                paths[i, j + 1] = price
        return paths

else:  # pragma: no cover - only used without numba
    _paths_from_shocks_numba = None


@dataclass(frozen=True)
class PricingResult:
    """Detailed result of a Monte Carlo pricing run."""

    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n_paths: int
    n_steps: int

    @property
    def relative_error(self) -> float:
        """Standard error as a fraction of the price (0 when price is 0)."""
        if self.price == 0:
            return 0.0
        return self.std_error / abs(self.price)


class MonteCarloPricer:
    """
    Monte Carlo pricer for options using Geometric Brownian Motion.

    Simulates asset price paths under the risk-neutral measure:
        dS = (r - q) * S * dt + sigma * S * dW

    where:
        r: risk-free rate
        q: dividend yield
        sigma: volatility
        dW: Wiener process increment
    """

    def __init__(
        self,
        spot_price: float,
        risk_free_rate: float,
        volatility: float,
        seed: Optional[int] = None,
        dividend_yield: float = 0.0,
    ):
        """
        Initialize the Monte Carlo pricer.

        Args:
            spot_price: Initial spot price S_0
            risk_free_rate: Risk-free interest rate r
            volatility: Volatility sigma (annualized)
            seed: Random seed for reproducibility (optional)
            dividend_yield: Continuous dividend yield q (default: 0.0)

        Raises:
            ValueError: If any parameter is invalid
        """
        if spot_price <= 0:
            raise ValueError("Spot price must be positive")
        if volatility <= 0:
            raise ValueError("Volatility must be positive")
        if dividend_yield < 0:
            raise ValueError("Dividend yield cannot be negative")

        self.spot_price = float(spot_price)
        self.risk_free_rate = float(risk_free_rate)
        self.volatility = float(volatility)
        self.seed = seed
        self.dividend_yield = float(dividend_yield)

    # ------------------------------------------------------------------
    # Path generation
    # ------------------------------------------------------------------
    def generate_paths(
        self,
        n_paths: int,
        n_steps: int,
        maturity: float,
        use_numba: bool = False,
        antithetic: bool = False,
    ) -> np.ndarray:
        """
        Generate asset price paths using Geometric Brownian Motion.

        Uses the exact log-Euler scheme:
            S_{t+dt} = S_t * exp((r - q - sigma^2/2)*dt + sigma*sqrt(dt)*Z)

        Args:
            n_paths: Number of simulation paths
            n_steps: Number of time steps
            maturity: Time to maturity T (in years)
            use_numba: If True, use the Numba-accelerated path builder
            antithetic: If True, use antithetic variates

        Returns:
            Array of price paths (shape: (n_paths, n_steps+1)).
            The first column contains the initial spot price.
        """
        self._validate_simulation(n_paths, n_steps, maturity)

        rng = np.random.default_rng(self.seed)
        shocks = self._draw_shocks(rng, n_paths, n_steps, antithetic)
        return self._paths_from_shocks(shocks, maturity, use_numba)

    def _draw_shocks(
        self,
        rng: np.random.Generator,
        n_paths: int,
        n_steps: int,
        antithetic: bool,
    ) -> np.ndarray:
        """Draw standard normal shocks, optionally with antithetic pairs."""
        if not antithetic:
            return rng.standard_normal((n_paths, n_steps))

        n_base = (n_paths + 1) // 2
        base = rng.standard_normal((n_base, n_steps))
        shocks = np.concatenate([base, -base], axis=0)
        return shocks[:n_paths]

    def _draw_terminal_shocks(
        self,
        rng: np.random.Generator,
        n_paths: int,
        antithetic: bool,
    ) -> np.ndarray:
        """Draw standard normal shocks for terminal-price-only simulation."""
        if not antithetic:
            return rng.standard_normal(n_paths)

        n_base = (n_paths + 1) // 2
        base = rng.standard_normal(n_base)
        shocks = np.concatenate([base, -base])
        return shocks[:n_paths]

    def _paths_from_shocks(
        self,
        shocks: np.ndarray,
        maturity: float,
        use_numba: bool,
    ) -> np.ndarray:
        """Convert standard normal shocks into GBM price paths."""
        n_paths, n_steps = shocks.shape
        dt = maturity / n_steps
        drift = (
            self.risk_free_rate - self.dividend_yield - 0.5 * self.volatility ** 2
        ) * dt
        diffusion = self.volatility * np.sqrt(dt)

        if use_numba:
            if not NUMBA_AVAILABLE:
                warnings.warn(
                    "Numba is not installed; falling back to the NumPy implementation.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                try:
                    return _paths_from_shocks_numba(  # type: ignore[misc]
                        self.spot_price, drift, diffusion, shocks
                    )
                except Exception as exc:  # pragma: no cover - defensive
                    warnings.warn(
                        f"Numba path generation failed ({exc}); using NumPy.",
                        RuntimeWarning,
                        stacklevel=2,
                    )

        log_returns = drift + diffusion * shocks
        cumulative = np.cumsum(log_returns, axis=1)

        paths = np.empty((n_paths, n_steps + 1), dtype=np.float64)
        paths[:, 0] = self.spot_price
        paths[:, 1:] = self.spot_price * np.exp(cumulative)
        return paths

    def _terminal_prices(
        self,
        shocks: np.ndarray,
        maturity: float,
    ) -> np.ndarray:
        """Compute terminal prices directly (no intermediate path array)."""
        drift = (
            self.risk_free_rate - self.dividend_yield - 0.5 * self.volatility ** 2
        ) * maturity
        diffusion = self.volatility * np.sqrt(maturity)
        return self.spot_price * np.exp(drift + diffusion * shocks)

    # ------------------------------------------------------------------
    # Pricing
    # ------------------------------------------------------------------
    @staticmethod
    def _requires_full_path(option: Option) -> bool:
        """Whether an option needs the full price path for its payoff."""
        return bool(getattr(option, "requires_full_path", False))

    @staticmethod
    def _payoffs(option: Option, paths: np.ndarray) -> np.ndarray:
        """Evaluate an option payoff from a full path array."""
        if getattr(option, "requires_full_path", False):
            return np.asarray(option.payoff(paths), dtype=np.float64)
        return np.asarray(option.payoff(paths[:, -1]), dtype=np.float64)

    @staticmethod
    def _auto_chunk_size(
        n_paths: int,
        n_steps: int,
        path_dependent: bool,
        max_bytes: int = 128 * 1024 * 1024,
    ) -> int:
        """Pick a chunk size that keeps peak memory around ``max_bytes``."""
        if not path_dependent:
            return min(n_paths, 500_000)

        bytes_per_path = (n_steps + 1) * 8
        chunk = max(1, max_bytes // max(bytes_per_path, 1))
        return max(1, min(n_paths, chunk))

    def price(
        self,
        option: Option,
        n_paths: int = 100000,
        n_steps: int = 252,
        use_numba: bool = False,
        return_paths: bool = False,
        antithetic: bool = False,
        chunk_size: Optional[int] = None,
    ) -> Tuple[float, float, Optional[np.ndarray]]:
        """
        Price an option using Monte Carlo simulation.

        The option price is calculated as the discounted expected payoff:
            Price = e^(-r*T) * E[Payoff(S_T)]

        Args:
            option: Option contract to price
            n_paths: Number of simulation paths (default: 100000)
            n_steps: Number of time steps (default: 252, daily steps)
            use_numba: If True, use Numba-accelerated path generation
            return_paths: If True, return the generated paths
            antithetic: If True, use antithetic variates
            chunk_size: Paths simulated per batch when paths are not returned.
                ``None`` selects a memory-aware default.

        Returns:
            Tuple of (option_price, standard_error, paths)
            - option_price: Estimated option price
            - standard_error: Standard error of the estimate
            - paths: Price paths array if return_paths=True, else None
        """
        self._validate_simulation(n_paths, n_steps, option.maturity)

        discount_factor = np.exp(-self.risk_free_rate * option.maturity)

        # When the caller wants the paths, keep the original full-array
        # behaviour so plotting code receives (n_paths, n_steps+1).
        if return_paths:
            paths = self.generate_paths(
                n_paths=n_paths,
                n_steps=n_steps,
                maturity=option.maturity,
                use_numba=use_numba,
                antithetic=antithetic,
            )
            payoffs = self._payoffs(option, paths)
            mean_payoff, std_error = self._summarize(payoffs, antithetic)
            return (
                float(discount_factor * mean_payoff),
                float(discount_factor * std_error),
                paths,
            )

        path_dependent = self._requires_full_path(option)
        if chunk_size is None:
            chunk_size = self._auto_chunk_size(n_paths, n_steps, path_dependent)
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        rng = np.random.default_rng(self.seed)

        if antithetic:
            mean_payoff, std_error = self._chunked_antithetic_stats(
                rng=rng,
                option=option,
                n_paths=n_paths,
                n_steps=n_steps,
                use_numba=use_numba,
                path_dependent=path_dependent,
                chunk_size=chunk_size,
            )
        else:
            total = 0.0
            total_sq = 0.0
            count = 0
            remaining = n_paths

            while remaining > 0:
                n_chunk = min(chunk_size, remaining)
                shocks = self._shocks_for_chunk(
                    rng, n_chunk, n_steps, path_dependent
                )
                payoffs = self._payoffs_from_shocks(
                    option, shocks, path_dependent, use_numba
                )
                total += float(np.sum(payoffs))
                total_sq += float(np.dot(payoffs, payoffs))
                count += n_chunk
                remaining -= n_chunk

            mean_payoff = total / count
            if count > 1:
                variance = (
                    total_sq - count * mean_payoff * mean_payoff
                ) / (count - 1)
                std_error = float(np.sqrt(max(variance, 0.0) / count))
            else:
                std_error = float("nan")

        price = float(discount_factor * mean_payoff)
        return price, discount_factor * std_error, None

    # ------------------------------------------------------------------
    # Payoff / statistics helpers
    # ------------------------------------------------------------------
    def _shocks_for_chunk(
        self,
        rng: np.random.Generator,
        n_paths: int,
        n_steps: int,
        path_dependent: bool,
    ) -> np.ndarray:
        """Draw raw (non-antithetic) shocks for one batch."""
        if path_dependent:
            return rng.standard_normal((n_paths, n_steps))
        return rng.standard_normal(n_paths)

    def _payoffs_from_shocks(
        self,
        option: Option,
        shocks: np.ndarray,
        path_dependent: bool,
        use_numba: bool,
    ) -> np.ndarray:
        """Evaluate option payoffs from a batch of shocks."""
        if path_dependent:
            paths = self._paths_from_shocks(shocks, option.maturity, use_numba)
            return np.asarray(option.payoff(paths), dtype=np.float64)

        terminal = self._terminal_prices(shocks, option.maturity)
        return np.asarray(option.payoff(terminal), dtype=np.float64)

    @staticmethod
    def _summarize(
        payoffs: np.ndarray,
        antithetic: bool,
    ) -> Tuple[float, float]:
        """Return (mean, standard_error) for a full payoff array."""
        n = payoffs.size
        mean = float(np.mean(payoffs))
        if n <= 1:
            return mean, float("nan")

        if not antithetic:
            return mean, float(np.std(payoffs, ddof=1) / np.sqrt(n))

        # Laying out shocks as [base, -base] means path i is paired
        # with path i + k, where k = ceil(n / 2).
        k = (n + 1) // 2
        n_pairs = n - k
        var_mean = 0.0
        has_variance = False

        if n_pairs > 1:
            pair_means = 0.5 * (payoffs[:n_pairs] + payoffs[k:k + n_pairs])
            var_mean += (
                4.0 * n_pairs * np.var(pair_means, ddof=1)
            ) / (n * n)
            has_variance = True

        if k > n_pairs:
            unpaired = payoffs[n_pairs:k]
            if unpaired.size > 1:
                var_mean += (
                    unpaired.size
                    * np.var(unpaired, ddof=1)
                ) / (n * n)
                has_variance = True

        if not has_variance:
            return mean, float("nan")
        return mean, float(np.sqrt(max(var_mean, 0.0)))

    def _chunked_antithetic_stats(
        self,
        rng: np.random.Generator,
        option: Option,
        n_paths: int,
        n_steps: int,
        use_numba: bool,
        path_dependent: bool,
        chunk_size: int,
    ) -> Tuple[float, float]:
        """Accumulate price and pair-aware standard error in chunks."""
        n_pairs_total = n_paths // 2
        n_extra_total = n_paths % 2
        chunk_pairs = max(1, chunk_size // 2)

        pair_sum = 0.0
        pair_sq = 0.0
        pair_count = 0
        extra_sum = 0.0
        extra_sq = 0.0
        extra_count = 0

        remaining = n_pairs_total
        while remaining > 0:
            n_batch = min(chunk_pairs, remaining)
            shocks = self._shocks_for_chunk(
                rng, n_batch, n_steps, path_dependent
            )
            base = self._payoffs_from_shocks(
                option, shocks, path_dependent, use_numba
            )
            anti = self._payoffs_from_shocks(
                option, -shocks, path_dependent, use_numba
            )
            pair_means = 0.5 * (base + anti)

            pair_sum += float(np.sum(pair_means))
            pair_sq += float(np.dot(pair_means, pair_means))
            pair_count += n_batch
            remaining -= n_batch

        if n_extra_total:
            shocks = self._shocks_for_chunk(
                rng, 1, n_steps, path_dependent
            )
            extra = self._payoffs_from_shocks(
                option, shocks, path_dependent, use_numba
            )
            extra_sum += float(np.sum(extra))
            extra_sq += float(np.dot(extra, extra))
            extra_count += 1

        total_sum = 2.0 * pair_sum + extra_sum
        mean_payoff = total_sum / n_paths

        var_mean = 0.0
        if pair_count > 1:
            mean_pair = pair_sum / pair_count
            var_pair = max(
                (pair_sq - pair_count * mean_pair * mean_pair)
                / (pair_count - 1),
                0.0,
            )
            var_mean += 4.0 * pair_count * var_pair / (n_paths * n_paths)

        if extra_count > 1:
            mean_extra = extra_sum / extra_count
            var_extra = max(
                (extra_sq - extra_count * mean_extra * mean_extra)
                / (extra_count - 1),
                0.0,
            )
            var_mean += extra_count * var_extra / (n_paths * n_paths)

        if pair_count > 1 or extra_count > 1:
            std_error = float(np.sqrt(var_mean))
        else:
            std_error = float("nan")
        return float(mean_payoff), std_error

    def price_detailed(
        self,
        option: Option,
        n_paths: int = 100000,
        n_steps: int = 252,
        use_numba: bool = False,
        antithetic: bool = False,
        chunk_size: Optional[int] = None,
        confidence_level: float = 0.95,
    ) -> PricingResult:
        """Price an option and return a confidence interval as well."""
        from scipy.stats import norm as _norm

        price, std_error, _ = self.price(
            option=option,
            n_paths=n_paths,
            n_steps=n_steps,
            use_numba=use_numba,
            return_paths=False,
            antithetic=antithetic,
            chunk_size=chunk_size,
        )
        z = float(_norm.ppf(0.5 + confidence_level / 2.0))
        return PricingResult(
            price=price,
            std_error=std_error,
            ci_low=price - z * std_error,
            ci_high=price + z * std_error,
            n_paths=n_paths,
            n_steps=n_steps,
        )

    def price_convergence(
        self,
        option: Option,
        n_steps: int = 252,
        max_paths: int = 100000,
        n_points: int = 20,
        use_numba: bool = False,
        antithetic: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate option price for increasing numbers of simulations.

        Every evaluation reuses the same seed, so the samples are nested
        (common random numbers) and the curve shows genuine convergence
        rather than independent estimation noise.

        Args:
            option: Option contract to price
            n_steps: Number of time steps
            max_paths: Maximum number of paths to simulate
            n_points: Number of points in convergence analysis
            use_numba: If True, use Numba-accelerated path generation
            antithetic: If True, use antithetic variates

        Returns:
            Tuple of (n_simulations_array, prices_array)
        """
        if max_paths < 10:
            raise ValueError("max_paths must be at least 10")
        if n_points < 2:
            raise ValueError("n_points must be at least 2")

        raw = np.logspace(
            np.log10(10), np.log10(max_paths), n_points
        ).astype(int)
        n_simulations = np.unique(raw)
        prices = np.zeros(len(n_simulations), dtype=np.float64)

        for i, n_paths in enumerate(n_simulations):
            price, _, _ = self.price(
                option=option,
                n_paths=int(n_paths),
                n_steps=n_steps,
                use_numba=use_numba,
                return_paths=False,
                antithetic=antithetic,
            )
            prices[i] = price

        return n_simulations, prices

    # ------------------------------------------------------------------
    # Greeks (bump and reprice with common random numbers)
    # ------------------------------------------------------------------
    def greeks(
        self,
        option: Option,
        n_paths: int = 50000,
        n_steps: int = 252,
        use_numba: bool = False,
        antithetic: bool = False,
        spot_bump: Optional[float] = None,
        vol_bump: float = 0.01,
        rate_bump: float = 0.01,
        time_bump: float = 1.0 / 365.0,
    ) -> Dict[str, Optional[float]]:
        """
        Estimate option Greeks with finite differences.

        The same ``seed`` is used for every repricing, which makes the bumps
        common-random-number estimates and greatly reduces noise.

        Returns:
            Dictionary with ``delta``, ``gamma``, ``vega``, ``theta`` and
            ``rho``. ``vega`` and ``rho`` are per 1 percentage point;
            ``theta`` is per calendar day.
        """
        self._validate_simulation(n_paths, n_steps, option.maturity)

        h = spot_bump if spot_bump is not None else max(
            self.spot_price * 1e-4, 1e-4
        )

        def price_with(
            spot: Optional[float] = None,
            vol: Optional[float] = None,
            rate: Optional[float] = None,
            maturity: Optional[float] = None,
        ) -> float:
            spot = self.spot_price if spot is None else spot
            vol = self.volatility if vol is None else vol
            rate = self.risk_free_rate if rate is None else rate

            repriced_option = option
            if maturity is not None:
                repriced_option = copy.deepcopy(option)
                repriced_option.maturity = maturity

            pricer = MonteCarloPricer(
                spot_price=spot,
                risk_free_rate=rate,
                volatility=vol,
                seed=self.seed,
                dividend_yield=self.dividend_yield,
            )
            price, _, _ = pricer.price(
                option=repriced_option,
                n_paths=n_paths,
                n_steps=n_steps,
                use_numba=use_numba,
                return_paths=False,
                antithetic=antithetic,
            )
            return price

        base = price_with()
        up = price_with(spot=self.spot_price + h)
        down = price_with(spot=max(self.spot_price - h, 1e-8))

        delta = (up - down) / (2 * h)
        gamma = (up - 2 * base + down) / (h * h)

        vega = None
        if self.volatility > vol_bump:
            vol_up = price_with(vol=self.volatility + vol_bump)
            vol_down = price_with(vol=self.volatility - vol_bump)
            vega = (vol_up - vol_down) / 2.0

        rho = None
        if self.risk_free_rate - rate_bump > -0.99:
            rate_up = price_with(rate=self.risk_free_rate + rate_bump)
            rate_down = price_with(rate=self.risk_free_rate - rate_bump)
            rho = (rate_up - rate_down) / 2.0

        theta = None
        if option.maturity > time_bump:
            shorter = price_with(maturity=option.maturity - time_bump)
            theta = (shorter - base) / time_bump / 365.0

        return {
            "delta": float(delta),
            "gamma": float(gamma),
            "vega": None if vega is None else float(vega),
            "theta": None if theta is None else float(theta),
            "rho": None if rho is None else float(rho),
        }

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_simulation(
        n_paths: int,
        n_steps: int,
        maturity: float,
    ) -> None:
        if n_paths <= 0:
            raise ValueError("n_paths must be positive")
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if maturity <= 0:
            raise ValueError("Maturity must be positive")
