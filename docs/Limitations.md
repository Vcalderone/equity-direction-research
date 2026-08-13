# Limitations

An honest limitations section is the difference between research and
marketing. These are ordered by how much they matter.

## 1. The information set cannot support an edge

The features are public, daily-frequency, and decades-known. The pipeline's
own output confirms it: the linear control beats the tree ensembles, holdout
AUC ≈ 0.49, DSR ≈ 0. **The binding constraint is information, not
methodology** — no amount of modeling extracts signal that isn't in the
data. Progress requires richer data (options surface, positioning, intraday
microstructure) or a reformulated question (cross-sectional, vol-scaled or
event-based targets).

## 2. Single asset, single path, small effective sample

~2,300 daily observations of one instrument, with overlapping rolling
features, is a far smaller effective sample than it looks. All inference
(SE, PSR, DSR, bootstrap) quantifies this uncertainty but cannot remove it.
No cross-sectional evidence exists: a result on SPY says nothing about
generalization.

## 3. Free data source

Yahoo Finance revises history silently, occasionally serves bad prints, and
rate-limits. Defenses (TTL cache, ingest validation, bounded ffill, coverage
gates) mitigate but do not equal a professional vendor with point-in-time
data. Adjusted prices are also retroactively rewritten by later dividends —
harmless for the return-based features used here, a trap for any future
level-based feature.

## 4. Execution model is approximate

The 1-day lag is honest but coarse: a production desk would estimate the
signal at 15:55 and work an MOC order, recovering part of the lagged-away
alpha. Not modeled: market impact, short borrow cost and locate, overnight
financing, slippage variance in stressed markets. Costs are a flat per-side
constant with a sensitivity sweep, not an impact model.

## 5. Timestamp asynchrony in macro features

VIX settles at 16:15 ET, ^TNX reflects a 15:00 ET close, equities close at
16:00. Features are approximately — not provably — synchronous with the
signal timestamp. Second-order relative to the 1-day execution lag, but a
data-review committee would flag it.

## 6. Expanding-window stationarity assumption

The walk-forward window learns a decade average; regime shifts (2020, 2022)
are absorbed slowly. No rolling-window comparison is run. The `vol_regime`
feature and per-fold thresholds partially adapt, but the model class itself
assumes more stationarity than markets offer.

## 7. Specification (researcher) bias is irreducible

Features, hyperparameters, the threshold grid, and the target were designed
by someone who has seen this data's era. DSR corrects for the *counted*
trials (5 models); it cannot count the design decisions. The only defense is
the never-touched holdout — and, ultimately, live paper-trading on data that
did not exist when the code was written.

## 8. Binary next-day target discards information

No magnitude, no dead zone for negligible moves, one fixed horizon, no
vol-scaling of the label. This is the highest-leverage *research* upgrade on
the roadmap (triple-barrier labels / meta-labeling, López de Prado 2018,
ch. 3) — deliberately deferred until an information set exists that could
give it something to label.

## What this project is, given all of the above

A validated **measuring instrument** demonstrated on the hardest question in
the asset class. It is not a trading system, and its honest negative result
on SPY is the strongest evidence that its positive results — should richer
data ever produce one — could be believed.
