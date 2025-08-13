### Code Architecture Overview
The project is a Python package (`risklab`) with clear modules and a CLI for reproducible workflows.

- `risklab/data.py`: data ingestion and simulation
- `risklab/risk_metrics.py`: returns, volatility, Sharpe/Sortino, utilities
- `risklab/var.py`: VaR/CVaR implementations and rolling VaR
- `risklab/backtest.py`: Kupiec POF VaR backtesting
- `risklab/allocation.py`: min-variance and risk-parity portfolio weights
- `risklab/stress.py`: simple additive shock engine
- `risklab/cli.py`: Typer CLI that orchestrates end-to-end pipelines

### Data Shapes and Types
- Prices: `pd.DataFrame` indexed by date, columns are tickers (floats)
- Returns: `pd.DataFrame` aligned to prices (daily differences), NaNs at start dropped
- Portfolio returns: `pd.Series` indexed by date
- Weights: `pd.Series` indexed by ticker, sum to 1

### CLI Commands (high-level)
- `fetch-prices T1 T2 ... --start YYYY-MM-DD [--end YYYY-MM-DD] --out FILE.csv`
- `simulate-prices T1 T2 ... [--days N] [--seed S] --out FILE.csv`
- `metrics --prices FILE.csv --out FILE.csv` (also writes `_returns.csv`)
- `var --prices FILE.csv [--method historical|gaussian] [--level 0.99] [--window 250] --out FILE.csv`
- `backtest-var --prices FILE.csv [--method historical|gaussian] [--level 0.99] [--window 250] --result FILE.json`
- `allocate --prices FILE.csv [--method minvar|riskparity] --out FILE.csv`
- `stress --prices FILE.csv TICKER:DELTA ... --out FILE.csv`

### Key APIs
- `data.fetch_yahoo_prices(tickers, start, end=None) -> PriceDataResult`
  - Returns `prices: DataFrame` and `meta`
- `data.simulate_geometric_brownian_motion_prices(tickers, num_days, seed=None, mu_annual=0.08, sigma_annual=0.20, start_price=100) -> PriceDataResult`
- `data.load_prices_csv(path) -> PriceDataResult`
- `risk_metrics.compute_simple_returns(prices) -> DataFrame`
- `risk_metrics.compute_log_returns(prices) -> DataFrame`
- `risk_metrics.compute_portfolio_returns(asset_returns, weights) -> Series`
- `var.var_historical(returns, level=0.99) -> float`
- `var.cvar_historical(returns, level=0.99) -> float`
- `var.var_gaussian(returns, level=0.99) -> float`
- `var.cvar_gaussian(returns, level=0.99) -> float`
- `var.rolling_var(returns: Series, window: int, level=0.99, method='historical'|'gaussian') -> Series`
- `backtest.backtest_var_kupiec(returns: Series, var_series: Series, alpha: float) -> VarBacktestResult`
- `allocation.allocate_min_variance(returns: DataFrame, weight_bounds=(0.0,1.0)) -> Series`
- `allocation.allocate_risk_parity(returns: DataFrame, weight_bounds=(0.0,1.0)) -> Series`
- `stress.apply_shocks(returns: DataFrame, shocks: Dict[str, float]) -> DataFrame`

### Control Flow Examples
1) VaR Backtest Pipeline
- Load prices → compute returns → build an equal-weight portfolio → compute rolling VaR → align returns and VaR → run Kupiec test → write JSON results

2) Allocation Pipeline
- Load prices → returns → choose method (`minvar` or `riskparity`) → optimize weights → write CSV

### Design Choices
- Simplicity and clarity over hyper-optimizations
- Historical and Gaussian VaR cover the two common paradigms; Monte Carlo kept simple
- Optimization via SciPy with equality constraint and bounds for realism
- CLI-first: encourages reproducibility and automation

### Extensibility
- Add a new VaR model (e.g., Cornish-Fisher or EVT):
  1. Implement `var_cornish_fisher(returns: Series, level: float) -> float` in `risklab/var.py`
  2. Extend `rolling_var(..., method=...)` to branch to it
  3. Allow `--method cornish` in `cli.py`

```python
# risklab/var.py (example skeleton)
from scipy.stats import skew, kurtosis, norm

def var_cornish_fisher(returns: pd.Series, level: float = 0.99) -> float:
	mu = float(returns.mean())
	sigma = float(returns.std(ddof=1))
	z = norm.ppf(1.0 - level)
	sk = float(skew(returns, bias=False))
	kt = float(kurtosis(returns, fisher=True, bias=False))
	z_cf = z + (1/6)*(z**2 - 1)*sk + (1/24)*(z**3 - 3*z)*kt - (1/36)*(2*z**3 - 5*z)*(sk**2)
	return -(mu + z_cf * sigma)
```

- Plug in custom weights:
  - Read a CSV into `weights = pd.read_csv('weights.csv', index_col=0).iloc[:,0]`
  - `port = compute_portfolio_returns(returns, weights)` → use `port` in VaR/backtest

### Performance and Stability
- Use rolling windows to limit memory and reflect regime shifts
- Handle NaNs by dropping all-NaN rows/columns when loading data
- Numerical optimization uses reasonable initial guesses (equal weights)

### Testing Ideas
- Deterministic GBM simulation with a fixed seed enables predictable outputs
- Unit tests for:
  - Historical vs parametric VaR monotonicity when scaling returns
  - Kupiec test behavior on synthetic exception rates
  - Allocation constraints: weights sum to 1, within bounds

### File I/O Conventions
- Inputs and outputs are CSV/JSON for easy interoperability
- CLI ensures parent directories exist before writing 