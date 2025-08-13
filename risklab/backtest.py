from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal

import numpy as np
import pandas as pd
from scipy.stats import chi2


@dataclass
class VarBacktestResult:
	alpha: float
	num_observations: int
	num_exceptions: int
	exception_rate: float
	kupiec_lr: float
	kupiec_pvalue: float


def backtest_var_kupiec(
	returns: pd.Series,
	var_series: pd.Series,
	alpha: float,
) -> VarBacktestResult:
	"""Kupiec POF test for VaR backtesting.

	Parameters
	----------
	returns: pd.Series
		Realized PnL/returns aligned to var_series index.
	var_series: pd.Series
		Positive VaR numbers (loss threshold).
	alpha: float
		Confidence level, e.g., 0.99.
	"""
	returns = returns.loc[var_series.index]
	exceptions = (returns < -var_series).astype(int)
	n = int(exceptions.shape[0])
	x = int(exceptions.sum())
	pi_hat = x / n if n > 0 else 0.0
	pi0 = 1.0 - alpha

	# Avoid domain issues
	if x == 0 or x == n:
		lr_pof = 0.0 if x == int(pi0 * n) else float("inf")
		pval = 1.0 if np.isfinite(lr_pof) and lr_pof == 0.0 else 0.0
		return VarBacktestResult(alpha=alpha, num_observations=n, num_exceptions=x, exception_rate=pi_hat, kupiec_lr=lr_pof, kupiec_pvalue=pval)

	logL_unrestricted = x * np.log(pi_hat) + (n - x) * np.log(1.0 - pi_hat)
	logL_restricted = x * np.log(pi0) + (n - x) * np.log(1.0 - pi0)
	lr_pof = -2.0 * (logL_restricted - logL_unrestricted)
	pval = 1.0 - chi2.cdf(lr_pof, df=1)

	return VarBacktestResult(
		alpha=alpha,
		num_observations=n,
		num_exceptions=x,
		exception_rate=pi_hat,
		kupiec_lr=lr_pof,
		kupiec_pvalue=pval,
	) 