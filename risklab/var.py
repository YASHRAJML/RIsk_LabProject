from __future__ import annotations

from typing import Literal, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm


def _validate_level(level: float) -> None:
	if not 0.8 <= level < 1.0:
		raise ValueError("level must be in [0.8, 1.0)")


def var_historical(returns: pd.Series, level: float = 0.99) -> float:
	_validate_level(level)
	quantile = np.nanpercentile(returns.values, (1 - level) * 100.0)
	return -float(quantile)


def cvar_historical(returns: pd.Series, level: float = 0.99) -> float:
	_validate_level(level)
	threshold = np.nanpercentile(returns.values, (1 - level) * 100.0)
	tail = returns[returns <= threshold]
	if len(tail) == 0:
		return 0.0
	return -float(tail.mean())


def var_gaussian(returns: pd.Series, level: float = 0.99) -> float:
	_validate_level(level)
	mu = float(np.nanmean(returns.values))
	sigma = float(np.nanstd(returns.values, ddof=1))
	z = norm.ppf(1.0 - level)
	return -(mu + z * sigma)


def cvar_gaussian(returns: pd.Series, level: float = 0.99) -> float:
	_validate_level(level)
	mu = float(np.nanmean(returns.values))
	sigma = float(np.nanstd(returns.values, ddof=1))
	z = norm.ppf(1.0 - level)
	cvar = -(mu - sigma * norm.pdf(z) / (1.0 - level))
	return cvar


def var_monte_carlo(
	returns: pd.Series,
	level: float = 0.99,
	num_sims: int = 10000,
) -> float:
	_validate_level(level)
	mu = float(np.nanmean(returns.values))
	sigma = float(np.nanstd(returns.values, ddof=1))
	if sigma <= 0.0:
		return 0.0
	sims = np.random.normal(loc=mu, scale=sigma, size=num_sims)
	q = np.nanpercentile(sims, (1 - level) * 100.0)
	return -float(q)


def rolling_var(
	returns: pd.Series,
	window: int,
	level: float = 0.99,
	method: Literal["historical", "gaussian"] = "historical",
) -> pd.Series:
	_validate_level(level)
	if window <= 10:
		raise ValueError("window must be > 10")

	vals = []
	idx = []
	for i in range(window, len(returns) + 1):
		window_series = returns.iloc[i - window : i]
		if method == "historical":
			var = var_historical(window_series, level)
		else:
			var = var_gaussian(window_series, level)
		vals.append(var)
		idx.append(returns.index[i - 1])
	return pd.Series(vals, index=idx, name=f"VaR_{method}_{int(level*100)}") 