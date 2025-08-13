from __future__ import annotations

from typing import Dict

import pandas as pd


def apply_shocks(returns: pd.DataFrame, shocks: Dict[str, float]) -> pd.DataFrame:
	"""Apply simple additive shocks to asset returns.

	Example: shocks = {"AAPL": -0.05} applies a -5% shock to AAPL returns.
	"""
	shocks_series = pd.Series(shocks)
	shocks_series.index = shocks_series.index.str.upper()
	aligned = shocks_series.reindex(returns.columns).fillna(0.0)
	stressed = returns.add(aligned, axis=1)
	return stressed 