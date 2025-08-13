### Purpose and Scope
This document explains how the toolkit measures and manages portfolio risk in both finance and statistical terms. It covers return construction, risk metrics, Value-at-Risk (VaR) and Expected Shortfall (ES/CVaR) methodologies, rolling estimation, backtesting with the Kupiec POF test, portfolio allocation (minimum variance and risk parity), and stress testing.

### Data and Returns
- Prices are ingested from Yahoo Finance or simulated via geometric Brownian motion (GBM).
- Two return definitions are relevant:
  - Simple returns: \( r_t = \frac{P_t}{P_{t-1}} - 1 \)
  - Log returns: \( g_t = \n P_t - \n P_{t-1} \)
- The project uses simple returns for VaR/backtesting to align with PnL percentages.
- Annualization conventions:
  - Volatility: \( \sigma_{ann} = \sigma_{daily} \sqrt{252} \)
  - Risk-free conversion daily: \( r_{f,\text{daily}} = (1+r_{f,ann})^{1/252} - 1 \)

### Risk Metrics
- Volatility (standard deviation) of daily returns (univariate or per asset)
- Sharpe ratio: mean excess return over standard deviation, annualized
- Sortino ratio: replaces standard deviation with downside deviation
- Max Drawdown: \( \min_t \frac{NAV_t}{\max_{s\le t} NAV_s} - 1 \)

### Portfolio Returns Construction
- Equal-weight proxy: mean of asset returns across columns
- Custom weights: use `risklab.risk_metrics.compute_portfolio_returns(returns, weights)` where `weights` aligns to columns and sums to 1

### Value-at-Risk (VaR) and Expected Shortfall (ES)
- VaR at confidence level \(\alpha\) is the (1-\(\alpha\)) left-tail quantile of PnL (negative returns). Finance convention reports VaR as a positive loss threshold.
  - Formal: smallest \(v\) such that \(\mathbb{P}(L > v) \le 1-\alpha\)
- ES (CVaR) is the expected loss conditional on exceeding VaR.

Methods implemented:
- Historical VaR/ES
  - VaR: empirical quantile of the return series at probability \(1-\alpha\)
  - ES: mean of returns \(\le\) that quantile
- Gaussian (Parametric) VaR/ES
  - Assume returns ~ \(\mathcal{N}(\mu, \sigma^2)\)
  - VaR: \( \text{VaR}_{\alpha} = - (\mu + z_{1-\alpha}\,\sigma) \) where \(z_{1-\alpha} = \Phi^{-1}(1-\alpha) < 0\)
  - ES: \( \text{ES}_{\alpha} = -\Big(\mu - \sigma \tfrac{\phi(z)}{1-\alpha}\Big) \) with \( z = z_{1-\alpha} \)
- Monte Carlo VaR (simple)
  - Fit \(\mu, \sigma\) to returns and simulate normal draws to approximate the tail quantile

### Rolling Estimation
- Risk is non-stationary. We compute rolling VaR over a window \(W\) (e.g., 250 business days):
  - For each day \(t\ge W\), compute VaR on returns \(r_{t-W+1:t}\)
  - Produces a VaR time series aligned to the end of each window

### Backtesting VaR (Kupiec POF)
- Compare realized returns to the forecast VaR. An exception occurs when \( r_t < -\text{VaR}_t \).
- Under a correct model, exception rate \(\pi\) should be \(1-\alpha\).
- Kupiec POF likelihood ratio:
  - Let \(n\) be observations, \(x\) exceptions, \(\hat{\pi}=x/n\), \(\pi_0=1-\alpha\)
  - \( \text{LR}_{POF} = -2 \ln \Bigg( \frac{(1-\pi_0)^{n-x}\,\pi_0^{x}}{(1-\hat{\pi})^{n-x}\,\hat{\pi}^{x}} \Bigg) \sim \chi^2_1 \)
- Interpretation:
  - High p-value: exception frequency consistent with \(\pi_0\)
  - Low p-value: reject the model (too many or too few breaches)

### Portfolio Allocation
- Minimum Variance Portfolio (long-only, sum to 1):
  - Problem: \(\min_{w} \; w^\top \Sigma w\) s.t. \(\mathbf{1}^\top w = 1\), \(w_{min} \le w \le w_{max}\)
  - Solved via numerical optimization
- Risk Parity (Equal Risk Contribution):
  - Total variance: \(\sigma_p^2 = w^\top \Sigma w\)
  - Marginal risk contribution: \( (\Sigma w)_i \)
  - Component risk contribution: \( RC_i = \frac{w_i (\Sigma w)_i}{\sigma_p^2} \)
  - Objective: minimize \(\sum_i (RC_i - 1/N)^2\) subject to sum-to-one and bounds

### Stress Testing
- Apply additive shocks to asset returns: for asset i, \( r_{t,i}^{stressed} = r_{t,i} + \Delta_i \)
- Use to examine sensitivity of portfolio PnL or VaR to specified asset shocks
- Note: This is a simple linear impact model; for large shocks, compounding and non-linearities matter

### Practical Considerations and Limitations
- Window length trade-off: longer windows stabilize estimates but may lag regime changes
- Distributional assumptions: Gaussian VaR underestimates fat tails; historical VaR is data-limited
- Non-stationarity: parameters drift; rolling and EWMA vol are simple remedies
- Backtesting only checks frequency, not clustering or independence of exceptions
- Constraints (long-only bounds) influence allocation and risk concentration

### What Recruiters Should Notice
- Multiple VaR methodologies with rigorous backtesting
- Convex optimization for allocation and non-convex (risk parity) handled robustly
- Clear separation of concerns and CLI-driven reproducibility 