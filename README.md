# Monte Carlo Option Pricing Project

A Python implementation of Monte Carlo simulation for pricing financial
options, with **real-time market data**, an **interactive Streamlit UI**, a
**Jupyter walkthrough**, and analytical Black-Scholes benchmarks.

## Features

- **European options** — calls and puts, compared against Black-Scholes
- **Asian options** — arithmetic-average calls and puts (no closed form)
- **Barrier options** — up-and-out calls and down-and-out puts
- **Reproducible simulations** — every run is controlled by a seed
- **Continuous dividend yield** — supported in the engine, UI, and Black-Scholes
- **Chunked simulation** — large path counts without allocating gigabytes
- **Antithetic variates** — optional variance reduction
- **Confidence intervals** — 95% CI and relative standard error
- **Greeks** — delta, gamma, vega, theta, rho via bump-and-reprice
- **NumPy + optional Numba** — the package works fine without Numba
- **Live market data** — Yahoo Finance lookups, cached in the UI
- **Interactive web UI** — Streamlit dashboard, theming, CSV result export
- **Tests and CI** — pytest suite and GitHub Actions workflow

> **Barrier caveat:** barriers are monitored at the simulation time steps
> (discrete monitoring). With few steps the price is slightly biased. Asian
> averages use the observation dates and exclude `S_0` by default; pass
> `include_initial=True` for the alternative convention.

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
# or, for an editable install with test tooling:
pip install -e ".[dev]"
# optional JIT acceleration:
pip install -e ".[speed]"
```

### 2. Run the web UI

**Windows:** double-click `run_ui.bat` or run `launch_ui.ps1`.

**macOS / Linux:**

```bash
./run_ui.sh
```

**Or manually:**

```bash
python -m streamlit run app.py
```

The UI opens at `http://localhost:8501`.

### 3. Run the scripts

```bash
python main.py                # examples with hypothetical data
python live_market_pricing.py # live Yahoo Finance data
jupyter notebook analysis.ipynb
```

### 4. Run the tests

```bash
pip install -e ".[dev]"
pytest
```

## Project Structure

```
.
├── app.py                  # Streamlit web UI
├── main.py                 # Example usage with demo data
├── live_market_pricing.py  # Real-time market pricing
├── monte_carlo.py          # Core Monte Carlo pricing engine
├── models/
│   ├── __init__.py
│   └── option.py           # Option contract definitions and payoffs
├── utils/
│   ├── __init__.py
│   ├── black_scholes.py    # Black-Scholes analytical formulas
│   ├── market_data.py      # Yahoo Finance data fetching
│   └── plotting.py         # Visualization utilities
├── tests/                  # pytest suite
├── analysis.ipynb          # Jupyter walkthrough
├── pyproject.toml          # Packaging, pytest and ruff configuration
├── requirements.txt        # Runtime dependencies
├── .streamlit/config.toml  # Base font and colour defaults
├── run_ui.bat              # Windows launcher
├── run_ui.sh               # Linux/macOS launcher
├── launch_ui.ps1           # PowerShell launcher
└── README.md
```

## Usage

### Python API

```python
from models.option import EuropeanCall
from monte_carlo import MonteCarloPricer
from utils.black_scholes import black_scholes_call

S0, K, r, sigma, T = 100.0, 100.0, 0.05, 0.2, 1.0

option = EuropeanCall(strike=K, maturity=T)
pricer = MonteCarloPricer(
    spot_price=S0,
    risk_free_rate=r,
    volatility=sigma,
    seed=42,
)

price, std_error, _ = pricer.price(option, n_paths=100_000, n_steps=252)
print(f"Monte Carlo: ${price:.4f} ± ${std_error:.4f}")
print(f"Black-Scholes: ${black_scholes_call(S0, K, T, r, sigma):.4f}")

# Detailed result with a confidence interval
result = pricer.price_detailed(option, n_paths=100_000, n_steps=252)
print(result)

# Greeks (bump-and-reprice with common random numbers)
print(pricer.greeks(option, n_paths=50_000, n_steps=252))
```

Useful options on `price`:

| Argument | Meaning |
|---|---|
| `n_paths`, `n_steps` | Number of paths and time steps |
| `use_numba` | Use the optional Numba path builder |
| `return_paths` | Return the full `(n_paths, n_steps+1)` array (memory heavy) |
| `antithetic` | Antithetic variates for variance reduction |
| `chunk_size` | Paths per batch when paths are not returned |

### Web UI

1. Choose **Live Market Data** or **Manual Input**.
2. Select the option type and parameters.
3. Adjust paths, steps, seed, and antithetic sampling.
4. Inspect price, 95% CI, standard error, paths, distribution, and convergence.
5. Optionally compute Greeks and download the result as CSV.

The dashboard ships with four themes — **Butterscotch**, **Light**,
**Dark (Professional)** and **Dark (Pitch Black)** — selectable from the
sidebar. The interface uses a sans-serif type scale (IBM Plex Sans, with a
system fallback) and flat, solid accent colours throughout.

## Mathematical Model

The project uses **Geometric Brownian Motion** under the risk-neutral measure,
with a continuous dividend yield `q`:

$$dS = (r - q) S \, dt + \sigma S \, dW$$

Discretized with the exact log-Euler scheme:

$$S_{t+\Delta t} = S_t \exp\left((r - q - \tfrac{\sigma^2}{2})\Delta t + \sigma \sqrt{\Delta t}\, Z\right)$$

The Monte Carlo price is the discounted mean payoff:

$$\text{Price} = e^{-rT} \, \mathbb{E}[\text{Payoff}]$$

and the standard error of the estimate is `sample_std / sqrt(n_paths)`.

## Option Types

### European

- **Call**: `max(S_T - K, 0)`
- **Put**: `max(K - S_T, 0)`
- Closed-form Black-Scholes benchmark available.

### Asian (arithmetic average)

- **Call**: `max(A_T - K, 0)`
- **Put**: `max(K - A_T, 0)`
- `A_T` is the average over observation dates (`S_0` excluded by default).

### Barrier

- **Up-and-out call**: payoff only if `max(S_t) < B`
- **Down-and-out put**: payoff only if `min(S_t) > B`
- Barriers are checked at each simulation step (discrete monitoring).

## Performance Notes

- The default NumPy implementation is fully vectorized and fast. Numba is
  optional and can be faster for path-dependent payoffs (it accelerates path
  construction, not the payoff arithmetic). Numba is listed in
  `requirements.txt` for convenience, but the engine imports and runs without
  it.
- Without `return_paths`, the engine simulates in chunks and accumulates the
  payoff statistics, so memory stays bounded.
- European options use a terminal-price fast path and never allocate the full
  path matrix.
- When `return_paths=True`, the full matrix is returned; `500,000 × 253`
  float64 values require roughly 1 GB.

## Testing

```bash
pytest
```

The suite covers Black-Scholes values and put-call parity, option payoffs,
reproducibility, chunked vs. full simulations, antithetic variance reduction,
barrier edge cases, confidence intervals, Greeks, and volatility estimation.

## Real-Time Market Data

Live data comes from **Yahoo Finance**:

- Current adjusted close
- Historical volatility (default: 1 year, `ddof=1`)
- Price range and average volume

Any valid ticker can be used. In the Streamlit app the data is cached for one
hour to avoid repeated downloads. The risk-free rate is user-supplied
(default 5%); it is not fetched automatically.

## Limitations

- GBM assumes constant volatility and no jumps.
- Barrier monitoring is discrete, not continuous.
- American / early-exercise options are not implemented.
- The risk-free rate is manual; there is no yield-curve bootstrap.
- Greek estimates are finite-difference approximations and can be noisy for
  path-dependent options.

## License

MIT — see [LICENSE](LICENSE).

## Author

Monte Carlo Option Pricing Project — Anindya Debnath Ani
