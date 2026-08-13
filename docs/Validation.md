# Validation & Leakage Control

In quantitative research code, **bugs do not crash — they improve your
metrics**. A leaked feature or misaligned label silently manufactures alpha
and is only discovered when real money underperforms the backtest. This
document enumerates every leakage channel and how each is closed.

## Leakage taxonomy and defenses

| # | Channel | Failure mode | Defense |
|---|---|---|---|
| 1 | Feature look-ahead | Feature at t uses data after t | All features built from shifts/rolling windows over the past; **causality unit test**: features must be invariant to deleting the future |
| 2 | Label misalignment | Target at t derived from data ≤ t | `target_t = 1{P_{t+1} > P_t}` via `shift(-1)`; alignment unit-tested; final unlabelable row dropped |
| 3 | Train/test boundary bleed | Rolling windows + shifted labels straddle the split | 5-day embargo gap in `TimeSeriesSplit` (label horizon is 1 day; 5 is conservative) |
| 4 | Calibration leakage | Calibrator's internal CV shuffles time | Internal `TimeSeriesSplit` instead of the default K-fold |
| 5 | Threshold leakage | Decision threshold tuned on data the model was fit on | Tuned on OOS probabilities from an internal 70/30 time split, inside the training window only |
| 6 | Selection bias | Best-of-N on shared OOS folds inflates the winner | Fold-mean ranking + Deflated Sharpe Ratio + **15% holdout never touched by any decision** |
| 7 | Execution-timing leak | Fill assumed at the close the signal needs | 1-day execution lag; lag-0 reported only as a decay diagnostic |
| 8 | Stale-data leak | Dead macro series forward-filled forever | `ffill(limit=5)` + coverage gates |
| 9 | Specification leak | Human designed features knowing this era | Irreducible; disclosed in Limitations.md |

## Walk-forward protocol

- Expanding window, 8 candidate folds, 5-day embargo.
- Folds with < 750 training days skipped (starvation folds pollute pooled
  metrics with noise).
- Degenerate folds (single-class training window) skipped.
- Per-fold artifacts stored: `y_true, proba, pred, threshold, fold,
  fwd_return, realized_vol` — sufficient to reproduce every downstream
  metric from the OOS frame alone.

## Holdout protocol

The final 15% of usable history is split off **before any model sees the
data** and is not used for validation, threshold tuning, ranking, or any
other decision. After selection, a clone of the winning model is fitted once
on the research window minus a 5-day embargo and evaluated once on the
holdout. One number, no retries. If walk-forward and holdout disagree, the
holdout wins.

## Test suite

18 offline tests (`python -m unittest -v test_stock_predictor`), zero network
access, covering:

- cost/turnover arithmetic (including the initial-entry charge),
- position mapping (scalar & per-row thresholds, long/short & long/flat),
- execution-lag mechanics,
- target alignment and last-row exclusion,
- **the causality property test** (channel #1 above — the single test that
  catches nearly any future leakage regression),
- ingest validation behaviour,
- PSR bounds and edge detection, DSR trial requirements, bootstrap CI sanity,
- an end-to-end report-generation smoke test.

## What validation cannot do

Validation controls *bias*, not *variance of inference*: one asset, one
decade, ~2,300 overlapping daily observations is a small effective sample.
The pipeline compensates by reporting uncertainty (SE, PSR, bootstrap CI)
rather than pretending point estimates are conclusions — see Limitations.md.
