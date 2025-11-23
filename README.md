# Avellaneda-Stoikov Market Making Model

A Python implementation of the Avellaneda-Stoikov optimal market making strategy with enhanced features including mean reversion, inventory risk management, transaction costs, and market impact.

## Overview

This project implements the classical market making model proposed by Avellaneda and Stoikov (2008), which determines optimal bid-ask spreads for a market maker who provides liquidity to the market. The model balances the trade-off between profit (from the bid-ask spread) and inventory risk (from holding positions).

## Features

- **Core Avellaneda-Stoikov Model**: Implementation of the optimal spread and reservation price calculations
- **Price Dynamics**: 
  - Standard Brownian motion
  - Ornstein-Uhlenbeck process with mean reversion
- **Risk Management**:
  - Inventory position limits
  - Dynamic spread adjustment based on inventory
  - Volatility adjustments
- **Realistic Trading Features**:
  - Transaction costs
  - Market impact modeling
  - Poisson arrival of market orders
- **Performance Analytics**:
  - P&L tracking
  - Sharpe ratio calculation
  - Maximum drawdown
  - Trade statistics
- **Visualization**: Comprehensive plotting of prices, inventory, P&L, spreads, and cash balance

## Installation

### Requirements

```bash
pip install numpy scipy matplotlib pandas
```

### Dependencies

- `numpy` - Numerical computations
- `scipy` - Statistical distributions
- `matplotlib` - Plotting and visualization
- `pandas` - Data handling and metrics

## Usage

### Basic Example

```python
from Avellada_Stoikov import simulate_trading, plot_results, print_performance

S_0 = 100               # Initial price
N = 1000                # Number of time steps
T = 1                   # Time horizon (days)
sigma = 0.2             # Volatility
gamma = 0.1             # Risk aversion parameter
k = 1.5                 # Shape parameter for order flow
lambda_ask = 1.0        # Base intensity for market sell orders
lambda_bid = 1.0        # Base intensity for market buy orders

S, q, cash, pnl, bid, ask, spread, trades, performance = simulate_trading(
    S_0, N, T, sigma, gamma, k, lambda_ask, lambda_bid
)

# Visualize results
fig = plot_results(S, q, cash, pnl, bid, ask, spread)
print_performance(performance)
```

### Advanced Example with All Features

```python
# Enhanced parameters
q_max = 10              # Maximum inventory position
trans_cost = 0.01       # Transaction cost per share
market_impact = 0.1     # Market impact factor
mean_reversion = 0.05   # Mean reversion factor (0 = no mean reversion)
long_term_mean = S_0    # Long-term mean price
market_vol_adjustment = 0.2  # Volatility adjustment factor

S, q, cash, pnl, bid, ask, spread, trades, performance = simulate_trading(
    S_0, N, T, sigma, gamma, k, lambda_ask, lambda_bid,
    q_max, trans_cost, market_impact, mean_reversion, long_term_mean,
    market_vol_adjustment
)
```

## Parameters

### Core Parameters

- **`S_0`**: Initial asset price
- **`N`**: Number of time steps in the simulation
- **`T`**: Time horizon (in days or appropriate time unit)
- **`sigma`**: Volatility of the asset price
- **`gamma`**: Risk aversion parameter (higher = more risk averse)
- **`k`**: Shape parameter controlling the sensitivity of order flow to spread
- **`lambda_ask`**: Base intensity for market sell orders (hitting our bid)
- **`lambda_bid`**: Base intensity for market buy orders (hitting our ask)

### Advanced Parameters

- **`q_max`**: Maximum allowed inventory position (None = no limit)
- **`trans_cost`**: Transaction cost per share
- **`market_impact`**: Market impact factor (affects price after trades)
- **`mean_reversion`**: Mean reversion coefficient for Ornstein-Uhlenbeck process (0 = standard Brownian motion)
- **`long_term_mean`**: Long-term mean price for mean reversion model
- **`market_vol_adjustment`**: Factor to adjust spreads based on market volatility

## Model Components

### 1. Price Dynamics

The asset price can follow either:
- **Brownian Motion**: `dS = σ dW_t`
- **Ornstein-Uhlenbeck Process**: `dS = κ(θ - S)dt + σ dW_t`
  - Where `κ` is the mean reversion speed and `θ` is the long-term mean

### 2. Optimal Spread

The optimal half-spread is calculated as:
```
δ* = (1/γ) * ln(1 + γ/k) + (γ * σ² * (T-t)) / 2
```

With adjustments for:
- Inventory risk
- Market volatility

### 3. Reservation Price

The reservation price (indifference price) is:
```
r = S - q * γ * σ² * (T-t)
```

With additional inventory risk adjustments when `q_max` is specified.

### 4. Trading Intensity

Market orders arrive according to Poisson processes:
- Bid side: `λ_bid * exp(-k * δ_bid)`
- Ask side: `λ_ask * exp(-k * δ_ask)`

## Output

The simulation returns:

- **`S`**: Array of mid prices over time
- **`q`**: Array of inventory positions
- **`cash`**: Array of cash balance
- **`pnl`**: Array of profit and loss
- **`bid`**: Array of bid prices quoted
- **`ask`**: Array of ask prices quoted
- **`spread`**: Array of bid-ask spreads
- **`trades`**: List of trade events with timestamps
- **`performance`**: DataFrame with performance metrics

### Performance Metrics

- **Final P&L**: Total profit and loss at end of simulation
- **Return**: Percentage return on initial capital
- **Sharpe Ratio**: Risk-adjusted return measure
- **Maximum Drawdown**: Largest peak-to-trough decline
- **Maximum/Average Inventory**: Inventory position statistics
- **Number of Trades**: Total trades executed
- **Average Trade Size**: Mean trade size
- **Average Spread**: Mean bid-ask spread
- **Quote Presence**: Percentage of time both bid and ask are quoted

## Theory

The Avellaneda-Stoikov model solves the optimal market making problem by:

1. **Maximizing Expected Utility**: The market maker maximizes expected exponential utility of terminal wealth
2. **Inventory Risk**: Penalizes holding large inventory positions
3. **Optimal Control**: Derives optimal bid-ask quotes as a function of:
   - Current inventory
   - Time to horizon
   - Volatility
   - Risk aversion

The model is particularly useful for:
- High-frequency trading
- Market making strategies
- Liquidity provision
- Algorithmic trading research

## Visualization

The `plot_results()` function generates a comprehensive dashboard showing:
1. Price evolution with bid/ask quotes
2. Inventory position over time
3. Profit and loss trajectory
4. Bid-ask spread dynamics
5. Cash balance evolution

## Example Output

```
===== PERFORMANCE METRICS =====
Final P&L: 2.45
Return: 2.45%
Sharpe Ratio: 1.23
Maximum Drawdown: 1.50
Maximum Absolute Inventory: 8.00
Average Absolute Inventory: 3.20
Number of Trades: 45
Average Trade Size: 1.10
Average Spread: 0.0523
Quote Presence: 95.00%
===============================
```

## References

- Avellaneda, M., & Stoikov, S. (2008). High-frequency trading in a limit order market. *Quantitative Finance*.

## License

This project is provided as-is for educational and research purposes.

