from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


def compute_simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
	"""Compute simple returns from price levels.

	Returns
	-------
	pd.DataFrame
		Daily simple returns per asset
	"""
	returns = prices.pct_change().dropna(how="all")
	return returns


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
	log_prices = np.log(prices)
	returns = log_prices.diff().dropna(how="all")
	return returns


def annualize_volatility(returns: pd.Series | pd.DataFrame, periods_per_year: int = 252) -> float | pd.Series:
	if isinstance(returns, pd.DataFrame):
		return returns.std(ddof=1) * np.sqrt(periods_per_year)
	return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, risk_free_rate_annual: float = 0.0, periods_per_year: int = 252) -> float:
	rf_daily = (1.0 + risk_free_rate_annual) ** (1.0 / periods_per_year) - 1.0
	excess = returns - rf_daily
	std = returns.std(ddof=1)
	if std == 0.0 or np.isnan(std):
		return float("nan")
	return float(excess.mean() / std * np.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, risk_free_rate_annual: float = 0.0, periods_per_year: int = 252) -> float:
	rf_daily = (1.0 + risk_free_rate_annual) ** (1.0 / periods_per_year) - 1.0
	excess = returns - rf_daily
	downside = excess[excess < 0.0]
	downside_std = downside.std(ddof=1)
	if downside_std == 0.0 or np.isnan(downside_std):
		return float("nan")
	return float(excess.mean() / downside_std * np.sqrt(periods_per_year))


def max_drawdown(nav: pd.Series) -> float:
	peak = nav.cummax()
	drawdown = nav / peak - 1.0
	return float(drawdown.min())


def compute_portfolio_returns(asset_returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
	weights = weights.reindex(asset_returns.columns).fillna(0.0)
	port = asset_returns.mul(weights, axis=1).sum(axis=1)
	return port


def ewma_volatility(returns: pd.Series, lam: float = 0.94) -> pd.Series:
	if not 0.0 < lam < 1.0:
		raise ValueError("lam must be in (0,1)")
	var = []
	prev_var = returns.var(ddof=1)
	for r in returns:
		prev_var = lam * prev_var + (1 - lam) * (r ** 2)
		var.append(prev_var)
	return pd.Series(np.sqrt(var), index=returns.index) 