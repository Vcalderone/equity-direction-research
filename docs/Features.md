# Feature Reference

Every feature is **causal** (uses only information available at the close of
day t), **stationary by construction** (returns, ratios, distances — never
raw levels), and covered by the test suite's causality property test:
feature values at t must be invariant to deleting all data after t.

Why stationarity matters: tree models cannot extrapolate beyond training
support. A raw price or SMA level drifts monotonically over a decade, so a
level feature degenerates into a proxy for calendar time — a spurious signal
that guarantees the model behaves undefined out-of-sample. Distance and ratio
forms are bounded and mean-reverting while carrying the same information.

## Price / momentum / volatility (9)

| Feature | Definition | Financial intuition |
|---|---|---|
| `log_return` | ln(Pₜ/Pₜ₋₁) | Yesterday's move; raw material of short-horizon reversal/momentum |
| `volatility_20d` | std of log returns, 20d window | Realized risk level; conditions every other signal |
| `px_to_sma10` | Pₜ/SMA₁₀ − 1 | Short-horizon overextension (stationary distance, not level) |
| `px_to_sma50` | Pₜ/SMA₅₀ − 1 | Medium-horizon trend displacement |
| `sma_ratio` | SMA₁₀/SMA₅₀ | Trend direction: fast average above/below slow |
| `rsi_14` | Wilder RSI (EWM α=1/14) | Bounded momentum oscillator; overbought/oversold |
| `hl_range` | (Hₜ−Lₜ)/Pₜ | Intraday dispersion; range-based vol proxy |
| `cum_return_5d` | Σ log returns, 5d | Weekly momentum/reversal horizon |
| `vol_regime` | vol₂₀d / trailing 1y median | Regime flag: momentum and reversal behave differently in calm vs stressed markets |

## Session structure (4)

| Feature | Definition | Financial intuition |
|---|---|---|
| `overnight_gap` | ln(Oₜ/Cₜ₋₁) | News-driven session: earnings, macro prints, global markets |
| `intraday_ret` | ln(Cₜ/Oₜ) | Flow-driven session: institutional execution, hedging |
| `volume_ratio` | ln(Vₜ / 20d avg V) | Abnormal participation; precedes continuation/reversal asymmetries |
| `dow` | day of week (0–4) | Calendar conditioning; trees ignore it if useless |

The overnight/intraday decomposition follows Lou, Polk & Skouras (2019), who
document persistent, economically distinct return components in the two
sessions.

## Macro / options-market (5)

| Feature | Definition | Financial intuition |
|---|---|---|
| `vix_level` | VIX close | Market-implied 30-day vol; the fear gauge |
| `vix_change` | Δln(VIX) | Shifts in expected volatility |
| `vix_term` | VIX3M/VIX | Implied-vol term structure: >1 contango (calm), <1 backwardation (acute stress). Genuinely forward-looking |
| `tnx_change` | Δ(10y yield) | Rates regime shifts |
| `credit_ratio` | ln(HYG/LQD) | High-yield vs investment-grade — risk-appetite proxy; falling = risk-off |

**Robustness machinery:** macro series are reindexed to the target's trading
calendar with a *bounded* forward-fill (max 5 days — an unbounded ffill would
feed the model a frozen value from a dead series forever), and each series
must cover ≥ 80% of the target's history or it is dropped with a warning
(VIX3M begins ~2017; letting it through `dropna` would silently delete years
of every other feature). An analogous ≥ 50% coverage gate protects the price
features.

## The target

`target_t = 1{close_{t+1} > close_t}`, with the realized next-day log return
kept in a separate column for the backtest — classification metrics and
economic evaluation never contaminate each other. Known limitations of this
target (no magnitude, no dead zone, single horizon) are discussed in
Limitations.md; reformulation is the top item on the research roadmap.
