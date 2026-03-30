# Monte Carlo Option Pricing Project

A comprehensive Python implementation of Monte Carlo simulation for pricing various types of financial options with **real-time market data** and an **interactive web UI**.

## Features

- **European Options**: Call and Put options with Black-Scholes comparison
- **Asian Options**: Arithmetic average options (Call and Put)
- **Barrier Options**: Up-and-out Call and Down-and-out Put options
- **Vectorized Implementation**: Fast NumPy-based simulations
- **Numba Acceleration**: Optional JIT-compiled version for maximum performance
- **Real-Time Market Data**: Live stock prices from Yahoo Finance
- **Interactive Web UI**: Streamlit dashboard for easy option pricing
- **Comprehensive Visualization**: Price paths, histograms, convergence analysis
- **Professional Code Structure**: Clean, modular design with type hints

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Web UI (Easiest Way!)

**On Windows:**
- Double-click `run_ui.bat` in the project folder

**On Mac/Linux:**
```bash
./run_ui.sh
```

**Or manually:**
```bash
python -m streamlit run app.py
```

The UI will open automatically at `http://localhost:8501`

### 3. Run Scripts

**Live Market Data Pricing:**
```bash
python live_market_pricing.py
```

**Examples with Hypothetical Data:**
```bash
python main.py
```

**Jupyter Notebook Analysis:**
```bash
jupyter notebook analysis.ipynb
```

## Project Structure

```
.
├── app.py                  # Interactive Streamlit web UI
├── main.py                 # Example usage with demo data
├── live_market_pricing.py  # Real-time market pricing
├── monte_carlo.py          # Core Monte Carlo pricing engine
├── models/
│   ├── __init__.py
│   └── option.py           # Option contract definitions
├── utils/
│   ├── __init__.py
│   ├── black_scholes.py    # Black-Scholes analytical formulas
│   ├── market_data.py      # Yahoo Finance data fetching
│   └── plotting.py         # Visualization utilities
├── analysis.ipynb          # Comprehensive Jupyter notebook
├── requirements.txt        # Python dependencies
├── run_ui.bat             # Windows batch launcher
├── run_ui.sh              # Linux/Mac shell launcher
├── launch_ui.ps1          # PowerShell launcher
└── README.md              # This file
```

## Usage Examples

### Web UI (Recommended)

1. Run: `python -m streamlit run app.py`
2. Select stock ticker (AAPL, MSFT, GOOGL, etc.)
3. Adjust option parameters (strike, expiry, etc.)
4. View pricing results and visualizations

### Python Script

```python
from models.option import EuropeanCall
from monte_carlo import MonteCarloPricer
from utils.black_scholes import black_scholes_call

# Market parameters
S0 = 100.0      # Spot price
K = 100.0       # Strike price
r = 0.05        # Risk-free rate
sigma = 0.2     # Volatility
T = 1.0         # Time to maturity

# Create option and pricer
option = EuropeanCall(strike=K, maturity=T)
pricer = MonteCarloPricer(spot_price=S0, risk_free_rate=r, volatility=sigma)

# Price the option
price, std_error, _ = pricer.price(option, n_paths=100000, n_steps=252)
print(f"Option Price: ${price:.4f} ± ${std_error:.4f}")

# Compare with Black-Scholes
bs_price = black_scholes_call(S0, K, T, r, sigma)
print(f"Black-Scholes Price: ${bs_price:.4f}")
```

## Installation & Setup

### Requirements
- Python 3.8+
- Dependencies: numpy, matplotlib, scipy, numba, pandas, streamlit, yfinance

### Install All Dependencies

```bash
pip install -r requirements.txt
```

## Mathematical Model

The project uses **Geometric Brownian Motion (GBM)** under the risk-neutral measure:

$$dS = r \cdot S \cdot dt + \sigma \cdot S \cdot dW$$

Discretized using Euler scheme:

$$S_{t+\Delta t} = S_t \cdot \exp\left((r - \frac{\sigma^2}{2})\Delta t + \sigma \sqrt{\Delta t} \cdot Z\right)$$

## Option Types

### European Options
- **Call**: Payoff = max(S_T - K, 0)
- **Put**: Payoff = max(K - S_T, 0)

### Asian Options
- **Call**: Payoff = max(A_T - K, 0) where A_T is arithmetic average
- **Put**: Payoff = max(K - A_T, 0)

### Barrier Options
- **Up-and-Out Call**: Payoff = max(S_T - K, 0) if max(S_t) < B, else 0
- **Down-and-Out Put**: Payoff = max(K - S_T, 0) if min(S_t) > B, else 0

## Performance

The implementation includes two versions:
- **NumPy**: Vectorized implementation (fast, readable)
- **Numba**: JIT-compiled version (2-5x faster for large simulations)

Toggle Numba in the UI or use `use_numba=True` parameter.

## Real-Time Market Data

The project fetches live data from **Yahoo Finance**:
- Current stock prices
- Historical volatility (1 year)
- Daily trading volume
- Price ranges

Supported tickers: AAPL, MSFT, GOOGL, AMZN, TSLA, META, NVDA, and any valid stock symbol

## Web UI Features

- 📊 **Real-time data fetching** from Yahoo Finance
- 🎯 **Interactive parameter controls** for all option types
- 📈 **Live price visualizations** (paths, distributions, convergence)
- ⚡ **Numba acceleration toggle** for performance
- 🔄 **Convergence analysis** with error plots
- 💾 **Instant results** with Monte Carlo vs Black-Scholes comparison

## License

This project is provided for educational purposes.

## Author

Monte Carlo Option Pricing Project - 2025

