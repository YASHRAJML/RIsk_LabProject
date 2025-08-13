# RiskLab: Portfolio Risk Analytics Toolkit

A concise yet rigorous portfolio risk analytics project to showcase financial risk management skills to recruiters and hiring managers. It provides end-to-end workflows: data ingestion, risk metrics, Value-at-Risk (VaR) and Expected Shortfall (CVaR), backtesting (Kupiec POF), portfolio allocation (min-variance and risk parity), stress testing, and a CLI for reproducible runs.

## Highlights
- End-to-end: fetch/simulate prices → compute returns → risk metrics → VaR/CVaR → backtest → allocate → stress.
- Clear code structure (`risklab/`), strong naming, typed functions, and docstrings.
- CLI with reproducible commands and no notebook dependency.
- Sensible defaults and offline mode (simulate data if no internet).

## Tech Stack
- Python 3.10+
- pandas, numpy, scipy, yfinance, typer, matplotlib, seaborn

## Project Structure
```
.
├─ risklab/
│  ├─ __init__.py
│  ├─ cli.py
│  ├─ data.py
│  ├─ risk_metrics.py
│  ├─ var.py
│  ├─ backtest.py
│  ├─ allocation.py
│  └─ stress.py
├─ examples/
│  └─ portfolio.csv
├─ risklab/requirements.txt
└─ docs/README.md
```

## Installation
1) Create and activate a virtual environment
- Windows (PowerShell):
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
- macOS/Linux:
```
python3 -m venv .venv
source .venv/bin/activate
```

2) Install dependencies
```
pip install -r risklab/requirements.txt
```

## Quickstart
- Fetch prices (Yahoo) and compute daily risk metrics
```
python -m risklab.cli fetch-prices --tickers AAPL MSFT SPY --start 2020-01-01 --end 2024-12-31 --out data/prices.csv
python -m risklab.cli metrics --prices data/prices.csv --out data/metrics.csv
```

- Historical and parametric VaR
```
python -m risklab.cli var --prices data/prices.csv --level 0.99 --method historical --out data/var_hist.csv
python -m risklab.cli var --prices data/prices.csv --level 0.99 --method gaussian --out data/var_param.csv
```

- Backtest VaR with Kupiec POF test
```
python -m risklab.cli backtest-var --prices data/prices.csv --level 0.99 --method historical --result data/var_bt.json
```

- Portfolio allocation (min-variance or risk-parity)
```
python -m risklab.cli allocate --prices data/prices.csv --method minvar --out data/weights_minvar.csv
python -m risklab.cli allocate --prices data/prices.csv --method riskparity --out data/weights_rp.csv
```

- Stress testing with simple shocks (bps or pct)
```
python -m risklab.cli stress --prices data/prices.csv --shocks AAPL:-0.05 MSFT:-0.03 --out data/stress.csv
```

- Offline mode: simulate prices if you lack internet
```
python -m risklab.cli simulate-prices --tickers AAPL MSFT SPY --days 750 --seed 42 --out data/sim_prices.csv
```

## Recruiter Talking Points
- Implemented historical, parametric, and Monte Carlo VaR with expected shortfall; validated using Kupiec POF backtesting.
- Built risk parity and minimum variance allocation with robust numerical optimization (SciPy).
- Designed a clean CLI for reproducibility and automation; can be scheduled or containerized.
- Covered edge cases: missing data, uneven calendars, and offline data simulation.

## Notes
- Yahoo data via `yfinance` may be rate-limited. Use `simulate-prices` as a fallback.
- All outputs are standard CSV/JSON for downstream use. 

## Comprehensive Documentation
- Concepts and Methods (finance focus): `docs/Concepts_and_Methods.md`
- Architecture and API (coding focus): `docs/Architecture_and_API.md` 