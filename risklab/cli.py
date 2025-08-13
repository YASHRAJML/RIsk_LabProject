from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import typer

from . import __version__
from .allocation import allocate_min_variance, allocate_risk_parity
from .backtest import VarBacktestResult, backtest_var_kupiec
from .data import (
	PriceDataResult,
	fetch_yahoo_prices,
	load_prices_csv,
	simulate_geometric_brownian_motion_prices,
)
from .risk_metrics import compute_simple_returns
from .var import cvar_historical, cvar_gaussian, rolling_var, var_gaussian, var_historical


app = typer.Typer(help=f"RiskLab CLI v{__version__}: portfolio risk analytics toolkit")


def _ensure_parent(path: Path) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)


@app.command()
def fetch_prices(
	tickers: List[str] = typer.Argument(..., help="Tickers, e.g., AAPL MSFT SPY"),
	start: str = typer.Option(..., help="Start date YYYY-MM-DD"),
	end: Optional[str] = typer.Option(None, help="End date YYYY-MM-DD"),
	out: Path = typer.Option(Path("data/prices.csv"), help="Output CSV path"),
):
	"""Fetch adjusted close prices from Yahoo and save to CSV."""
	res: PriceDataResult = fetch_yahoo_prices(tickers=tickers, start=start, end=end)
	_ensure_parent(out)
	res.prices.to_csv(out, index=True)
	typer.echo(f"Saved prices to {out}")


@app.command()
def simulate_prices(
	tickers: List[str] = typer.Argument(..., help="Tickers, e.g., AAPL MSFT SPY"),
	days: int = typer.Option(750, help="Number of business days to simulate"),
	seed: Optional[int] = typer.Option(42, help="Random seed"),
	mu_annual: float = typer.Option(0.08, help="Annualized drift for GBM"),
	sigma_annual: float = typer.Option(0.20, help="Annualized volatility for GBM"),
	start_price: float = typer.Option(100.0, help="Starting price"),
	out: Path = typer.Option(Path("data/sim_prices.csv"), help="Output CSV path"),
):
	"""Simulate prices using a simple GBM model and save to CSV."""
	res = simulate_geometric_brownian_motion_prices(
		tickers=tickers,
		num_days=days,
		seed=seed,
		mu_annual=mu_annual,
		sigma_annual=sigma_annual,
		start_price=start_price,
	)
	_ensure_parent(out)
	res.prices.to_csv(out, index=True)
	typer.echo(f"Saved simulated prices to {out}")


@app.command()
def metrics(
	prices: Path = typer.Option(..., exists=True, help="Input prices CSV"),
	out: Path = typer.Option(Path("data/metrics.csv"), help="Output CSV path"),
):
	"""Compute daily returns and summary risk metrics per asset."""
	res = load_prices_csv(str(prices))
	rets = compute_simple_returns(res.prices)

	summary = []
	for col in rets.columns:
		col_rets = rets[col].dropna()
		if col_rets.empty:
			continue
		ann_vol = float(col_rets.std(ddof=1) * np.sqrt(252))
		summary.append({"asset": col, "ann_vol": ann_vol, "mean": float(col_rets.mean()), "n": int(col_rets.shape[0])})

	df_summary = pd.DataFrame(summary)
	_ensure_parent(out)
	rets.to_csv(out.with_name(out.stem + "_returns.csv"))
	df_summary.to_csv(out, index=False)
	typer.echo(f"Saved returns to {out.with_name(out.stem + '_returns.csv')} and metrics to {out}")


@app.command()
def var(
	prices: Path = typer.Option(..., exists=True, help="Input prices CSV"),
	level: float = typer.Option(0.99, help="Confidence level (e.g., 0.99)"),
	method: str = typer.Option("historical", help="historical|gaussian"),
	window: int = typer.Option(250, help="Rolling window for VaR"),
	out: Path = typer.Option(Path("data/var.csv"), help="Output CSV path"),
):
	"""Compute rolling VaR series and save to CSV."""
	res = load_prices_csv(str(prices))
	rets = compute_simple_returns(res.prices)
	port = rets.mean(axis=1)  # equally weighted proxy; or load custom weights
	method_l = method.lower()
	if method_l not in {"historical", "gaussian"}:
		raise typer.BadParameter("method must be historical or gaussian")
	series = rolling_var(port, window=window, level=level, method=method_l)  # type: ignore[arg-type]
	_ensure_parent(out)
	series.to_frame(name="VaR").to_csv(out)
	typer.echo(f"Saved VaR series to {out}")


@app.command("backtest-var")
def backtest_var(
	prices: Path = typer.Option(..., exists=True, help="Input prices CSV"),
	level: float = typer.Option(0.99, help="Confidence level (e.g., 0.99)"),
	method: str = typer.Option("historical", help="historical|gaussian"),
	window: int = typer.Option(250, help="Rolling window for VaR"),
	result: Path = typer.Option(Path("data/var_backtest.json"), help="Output JSON path"),
):
	"""Backtest rolling VaR with Kupiec POF test."""
	res = load_prices_csv(str(prices))
	rets = compute_simple_returns(res.prices)
	port = rets.mean(axis=1)
	method_l = method.lower()
	series = rolling_var(port, window=window, level=level, method=method_l)  # type: ignore[arg-type]
	aligned = port.loc[series.index]
	bt = backtest_var_kupiec(aligned, series, alpha=level)
	payload = {
		"alpha": bt.alpha,
		"n": bt.num_observations,
		"exceptions": bt.num_exceptions,
		"exception_rate": bt.exception_rate,
		"kupiec_lr": bt.kupiec_lr,
		"kupiec_pvalue": bt.kupiec_pvalue,
	}
	_ensure_parent(result)
	result.write_text(json.dumps(payload, indent=2))
	typer.echo(f"Saved backtest result to {result}")


@app.command()
def allocate(
	prices: Path = typer.Option(..., exists=True, help="Input prices CSV"),
	method: str = typer.Option("minvar", help="minvar|riskparity"),
	out: Path = typer.Option(Path("data/weights.csv"), help="Output CSV path"),
):
	"""Compute portfolio weights by chosen method."""
	res = load_prices_csv(str(prices))
	rets = compute_simple_returns(res.prices)
	meth = method.lower()
	if meth == "minvar":
		weights = allocate_min_variance(rets)
	elif meth == "riskparity":
		weights = allocate_risk_parity(rets)
	else:
		raise typer.BadParameter("method must be minvar or riskparity")
	_ensure_parent(out)
	weights.to_csv(out, header=["weight"])
	typer.echo(f"Saved weights to {out}")


@app.command()
def stress(
	prices: Path = typer.Option(..., exists=True, help="Input prices CSV"),
	shocks: List[str] = typer.Argument(..., help="Ticker:delta pairs, e.g., AAPL:-0.05 MSFT:-0.03"),
	out: Path = typer.Option(Path("data/stress.csv"), help="Output CSV path"),
):
	"""Apply simple shocks to returns and save stressed returns."""
	from .stress import apply_shocks

	res = load_prices_csv(str(prices))
	rets = compute_simple_returns(res.prices)
	pairs = {}
	for s in shocks:
		if ":" not in s:
			raise typer.BadParameter(f"Invalid shock: {s}. Use TICKER:DELTA")
		t, d = s.split(":", 1)
		pairs[t.upper()] = float(d)
	stressed = apply_shocks(rets, pairs)
	_ensure_parent(out)
	stressed.to_csv(out)
	typer.echo(f"Saved stressed returns to {out}")


if __name__ == "__main__":
	app() 