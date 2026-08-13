# Backtesting & Execution Model

## Pricing the strategy

A single function (`_oos_strategy_returns`) prices the strategy for every
consumer — backtest, DSR, bootstrap, report — so no two numbers in the output
can be computed differently.

```
signal_t   = position rule applied to P(up)_t vs per-fold threshold
sized_t    = signal_t × min(σ_target/σ_realized,t , 1.5)      (vol targeting)
position_t = sized_{t-1}                                       (execution lag)
net_t      = position_t × fwd_return_t − turnover_t × cost
```

## Execution lag

Features require the day-t closing print ⇒ a fill at that close does not
exist. Default lag = 1 close. The report shows lag-0 vs lag-1 side by side:
the difference is the signal's **alpha decay**, and a strategy that only
works at lag 0 is fiction. (A real desk could approximate lag ~0 with a
15:55 signal estimate and an MOC order; that refinement requires intraday
data this project does not assume.)

## Transaction costs

- Per-side cost in bps on **turnover** = |Δposition|, including the initial
  entry (a long↔short flip costs 2× one side).
- Default 1 bp/side — roughly fair for SPY spread at institutional size.
- **Sensitivity sweep 0–10 bps** in every run and report. For marginal daily
  strategies the cost assumption is the result: the sweep's slope is the
  capacity story.
- Not modeled (disclosed): market impact, short borrow, overnight financing,
  slippage variance. See Limitations.md.

## Position sizing

Volatility targeting to a 10% annual budget using trailing 20-day realized
vol (known at signal time, hence causal), capped at 1.5× leverage. Direction
(threshold rule) and size (vol overlay) are deliberately separated concerns.

## Metric definitions

| Metric | Definition | Why it is reported |
|---|---|---|
| Sharpe (ann.) | √252 · mean/std of net daily returns | Standard risk-adjusted return |
| Sharpe SE | Lo (2002) skew/kurt-adjusted standard error | A Sharpe without an SE is not evidence |
| PSR | P(true SR > 0), Bailey & LdP (2012) | Finite-sample, non-normal inference |
| DSR | PSR vs expected max of N unskilled trials | Prices best-of-N model selection |
| Bootstrap CI | Circular block bootstrap, 20-day blocks | Distribution-free check on the above |
| Sortino | Downside-deviation Sharpe | Asymmetric payoff sensitivity |
| Calmar | Ann. return / max drawdown | Return per unit of peak-to-trough pain |
| Max drawdown | min(equity/cummax − 1) on exp(Σ log returns) | Capital-preservation view |
| Hit rate | sign agreement on **executed** positions | Excludes flat warm-up rows |
| Turnover | mean |Δposition| | Cost and capacity driver |
| Skew / excess kurtosis | Of net daily returns | Threshold rules manufacture tail risk a Sharpe hides |

## Benchmark

Buy-and-hold of the same instrument over the identical OOS window — the
zero-skill, zero-cost alternative every directional strategy must beat after
costs to justify existing.
