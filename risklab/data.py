from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


@dataclass
class PriceDataResult:
	prices: pd.DataFrame
	meta: Dict[str, str]


def _validate_tickers(tickers: Iterable[str]) -> List[str]:
	validated: List[str] = [t.strip().upper() for t in tickers if t and str(t).strip()]
	if len(validated) == 0:
		raise ValueError("No valid tickers provided")
	return validated


def fetch_yahoo_prices(
	tickers: Iterable[str],
	start: str,
	end: Optional[str] = None,
) -> PriceDataResult:
	"""Fetch adjusted close prices from Yahoo using yfinance.

	Parameters
	----------
	tickers: Iterable[str]
		List of tickers.
	start: str
		Start date in YYYY-MM-DD.
	end: Optional[str]
		End date in YYYY-MM-DD. Defaults to today if None.
	"""
	validated = _validate_tickers(tickers)
	try:
		import yfinance as yf
	except Exception as exc:  # pragma: no cover - only when yfinance is missing
		raise ImportError("yfinance is required to fetch Yahoo data. Install it or use simulate-prices.") from exc

	end_date = end or datetime.today().strftime("%Y-%m-%d")
	history = yf.download(
		validated,
		start=start,
		end=end_date,
		auto_adjust=True,
		progress=False,
	)
	if isinstance(history.columns, pd.MultiIndex):
		prices = history["Close"].copy()
	else:
		prices = history.rename(columns={"Close": validated[0]})[[validated[0]]]

	prices = prices.dropna(how="all").sort_index()
	return PriceDataResult(prices=prices, meta={"source": "yahoo", "start": start, "end": end_date})


def load_prices_csv(path: str) -> PriceDataResult:
	"""Load prices from CSV with first column as date index and columns as tickers."""
	prices = pd.read_csv(path, index_col=0, parse_dates=True)
	prices = prices.sort_index().dropna(how="all")
	return PriceDataResult(prices=prices, meta={"source": "csv", "path": path})


def simulate_geometric_brownian_motion_prices(
	tickers: Iterable[str],
	num_days: int,
	seed: Optional[int] = None,
	mu_annual: float = 0.08,
	sigma_annual: float = 0.20,
	start_price: float = 100.0,
) -> PriceDataResult:
	"""Simulate daily prices using a simple GBM model with shared mu/sigma.

	This is a pragmatic offline fallback and does not aim to be econometrically rich.
	"""
	validated = _validate_tickers(tickers)
	if num_days <= 1:
		raise ValueError("num_days must be > 1")

	random_state = np.random.RandomState(seed)
	dt = 1.0 / 252.0
	mu_daily = mu_annual
	sigma_daily = sigma_annual

	mu_eff = (1.0 + mu_daily) ** dt - 1.0
	sigma_eff = sigma_daily * np.sqrt(dt)

	dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=num_days)
	prices_data: Dict[str, np.ndarray] = {}
	for ticker in validated:
		shocks = random_state.normal(loc=mu_eff, scale=sigma_eff, size=num_days)
		series = np.empty(num_days, dtype=float)
		series[0] = start_price
		for i in range(1, num_days):
			series[i] = series[i - 1] * (1.0 + shocks[i])
		prices_data[ticker] = series

	prices = pd.DataFrame(prices_data, index=dates)
	return PriceDataResult(prices=prices, meta={"source": "simulated", "days": str(num_days)}) 