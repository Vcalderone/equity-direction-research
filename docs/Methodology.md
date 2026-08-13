# Statistical Methodology

This document explains the mathematical and financial reasoning behind each
methodological component: what it computes, why it exists, what it assumes,
and where it comes from in the literature.

## 1. The research question and why it is hard

The target is `P(close_{t+1} > close_t)` for a liquid instrument. Under even
weak-form market efficiency, this is close to the hardest prediction problem
in finance: any easily computable signal in public daily data is arbitraged
toward zero. The honest prior is AUC ≈ 0.50 and zero net Sharpe. The
pipeline is therefore built as a **measuring instrument sensitive enough to
detect a small real edge and honest enough not to hallucinate one.**

## 2. Walk-forward validation with embargo

**What:** `TimeSeriesSplit(n_splits=8, gap=5)` — the model trains on an
expanding window and predicts the next block, with a 5-day gap purging the
train/test boundary. Folds whose training window is under 750 days are
skipped (early `TimeSeriesSplit` folds train on ~1/9 of the sample and
contribute mostly noise).

**Why the gap:** the label at time t references t+1, so the last training
label overlaps the first test day's information; rolling features amplify the
overlap. The gap removes the contaminated boundary region (López de Prado
2018, ch. 7 — "purging").

**Assumption:** signal stationarity across the expanding window. This is a
known weakness (see Limitations.md) — an expanding window learns a decade
average and adapts slowly to regime change.

## 3. The selection-bias problem and its three-layer defense

Evaluating N models on the same out-of-sample folds and reporting the best
one is a *multiple testing* procedure: the winner's metrics are biased upward
even if every model is pure noise (Bailey, Borwein, López de Prado & Zhu
2014). Three independent corrections:

1. **Fold-dispersion ranking.** Models are ranked by cross-fold *mean* AUC
   with the cross-fold std reported beside it — a high mean with a small std
   is preferred over a higher mean owed to one lucky fold.
2. **Deflated Sharpe Ratio.** The best model's Sharpe is evaluated not
   against zero but against `E[max SR of N unskilled trials]`:

   `SR₀ = √V · [(1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e))]`

   where V is the cross-trial variance of daily Sharpes and γ is the
   Euler–Mascheroni constant (Bailey & López de Prado 2014). DSR ≥ 0.95 is
   the conventional bar.
3. **Selection-free holdout.** The final 15% of history is quarantined from
   every modelling decision. The selected model is fitted once on the
   research window (minus an embargo) and evaluated once. This estimate is
   free of selection bias by construction and overrides the comparison table.

## 4. Sharpe ratio inference

A point Sharpe is not evidence. The estimator's finite-sample standard error
with non-normal returns (Lo 2002; Mertens 2002):

`Var(SR̂) = (1 − γ₃·SR + (γ₄−1)/4·SR²) / (n−1)`

where γ₃ is skewness and γ₄ raw kurtosis. On ~1,000 daily observations the
annualized SE is ≈ 0.5 — larger than most claimed daily-strategy edges. The
**Probabilistic Sharpe Ratio** converts this into `P(true SR > 0)`:

`PSR = Φ((SR̂ − SR₀) / √Var(SR̂))`  (Bailey & López de Prado 2012)

**Block-bootstrap CI.** As a distribution-free complement, a circular block
bootstrap (Politis & Romano 1994; block = 20 days, 1,000 draws) resamples
*blocks* of consecutive days, preserving the volatility clustering an iid
bootstrap would destroy — iid resampling materially understates the Sharpe's
sampling variance under GARCH-like returns.

## 5. Probability calibration

Models are wrapped in `CalibratedClassifierCV` (Platt sigmoid) with an
internal `TimeSeriesSplit` — the default shuffled K-fold would leak future
information into the calibrator. Calibration matters because the trading
rule thresholds *probabilities*: a threshold of 0.53 is only meaningful if
P(up) = 0.53 means 53%. The Brier score in the comparison table verifies the
calibration actually helps (an uninformative but calibrated forecaster on a
~53/47 base rate scores ≈ 0.249).

## 6. Decision-threshold optimization, leakage-free

The threshold that converts probability to position is tuned per fold by
maximizing cost-aware Sharpe over a deliberately narrow grid (0.40–0.60) —
**on out-of-sample probabilities** from an internal 70/30 time split of the
training window. Tuning on in-sample `predict_proba` (the naive approach)
optimizes against an overconfident probability distribution that does not
resemble test-time output. The candidate positions are evaluated under the
same execution lag as the backtest, so the tuned quantity is the strategy
actually traded.

## 7. Execution realism

Every feature requires the day-t closing print, so a fill *at* that close
does not exist. The backtest applies a 1-day execution lag: the position
decided at close t is established at close t+1. The lag-0 number is reported
alongside as the (untradable) undecayed signal — the gap between them is the
signal's alpha decay. Costs are charged per side on turnover, including
initial position entry, with a 0–10 bps sensitivity sweep because for
marginal daily strategies the cost assumption *is* the result.

## 8. Volatility targeting

Positions are scaled by `σ_target / σ_realized` (capped at 1.5×), using the
trailing 20-day realized vol known at signal time. Constant-vol sizing
improves risk-adjusted returns and cuts drawdowns for daily directional
strategies (Moreira & Muir 2017; Harvey et al. 2018) and separates the
direction decision (threshold) from the sizing decision (overlay).

## 9. The linear control

A regularized logistic regression runs alongside the tree ensembles. It is
the null hypothesis for nonlinearity: if trees cannot beat the linear model
(and the linear model cannot beat AUC 0.50), the honest conclusion is that
the feature set carries no exploitable signal — not that a bigger model is
needed. Empirically, on SPY the linear control *wins*, which is exactly the
diagnostic working.

## 10. Feature attribution

Impurity-based importances are biased toward continuous features and split
credit arbitrarily among correlated ones (Strobl et al. 2007) — and this
feature set contains correlated SMA and volatility families by construction.
The pipeline instead reports **permutation importance on the holdout**:
shuffle one feature, measure the AUC drop, repeat 10×. Bars within one
standard deviation of zero are indistinguishable from noise.

## References

See README.md for the full citation list.
