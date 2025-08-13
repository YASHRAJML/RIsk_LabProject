from __future__ import annotations

from typing import Dict, Literal, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _to_cov(returns: pd.DataFrame) -> np.ndarray:
	cov = returns.cov().values
	return cov


def allocate_min_variance(returns: pd.DataFrame, weight_bounds: tuple[float, float] = (0.0, 1.0)) -> pd.Series:
	n_assets = returns.shape[1]
	cov = _to_cov(returns)

	def portfolio_variance(weights: np.ndarray) -> float:
		return float(weights @ cov @ weights)

	bounds = [weight_bounds for _ in range(n_assets)]
	constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
	w0 = np.ones(n_assets) / n_assets
	res = minimize(portfolio_variance, w0, bounds=bounds, constraints=constraints)
	weights = res.x
	return pd.Series(weights, index=returns.columns, name="min_variance_weights")


def allocate_risk_parity(returns: pd.DataFrame, weight_bounds: tuple[float, float] = (0.0, 1.0)) -> pd.Series:
	n_assets = returns.shape[1]
	cov = _to_cov(returns)

	def risk_contribution(weights: np.ndarray) -> np.ndarray:
		total_var = weights @ cov @ weights
		mrc = cov @ weights
		contrib = weights * mrc / total_var
		return contrib

	target = np.ones(n_assets) / n_assets

	def objective(weights: np.ndarray) -> float:
		contrib = risk_contribution(weights)
		return float(np.sum((contrib - target) ** 2))

	bounds = [weight_bounds for _ in range(n_assets)]
	constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
	w0 = np.ones(n_assets) / n_assets
	res = minimize(objective, w0, bounds=bounds, constraints=constraints)
	weights = res.x
	return pd.Series(weights, index=returns.columns, name="risk_parity_weights") 