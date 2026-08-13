# Contributing

Contributions are welcome — with one non-negotiable rule.

## The prime directive

**Any change that touches the research path must preserve statistical
validity.** In this codebase, bugs do not crash; they inflate metrics. Before
opening a PR that modifies features, validation, pricing, or inference:

1. Run the test suite: `python -m unittest -v test_stock_predictor`.
   All 18 tests must pass — especially `test_features_are_causal`, which
   enforces that every feature is invariant to deleting future data.
2. If you add a feature, it must be computable from information available at
   the close of day *t*, and you must extend the causality test's coverage
   (it runs over `build_features` output automatically — just confirm your
   feature survives the truncation comparison).
3. If you add a metric or change pricing, route it through
   `_oos_strategy_returns` so every consumer prices the strategy identically.
4. If you add a model, it enters the comparison table like every other —
   no side-channel evaluation, and remember each added model increases the
   selection-bias burden the DSR must deflate (`n_trials` updates
   automatically).

## Scope guidance

- **Welcome:** data-quality checks, additional statistical tests,
  documentation, report improvements, test coverage, reproducibility fixes.
- **Discuss first (open an issue):** new features/models/targets — the
  project intentionally resists complexity that its own inference layer
  says cannot pay for itself.
- **Out of scope:** live-trading integrations, broker APIs, anything that
  turns a research instrument into an unvalidated trading system.

## Style

- Match the existing code: type hints, docstrings that explain *why*,
  comments only for constraints the code cannot express.
- No new hard dependencies without discussion; optional dependencies must
  degrade gracefully (see the booster imports for the pattern).
- Keep the pipeline runnable offline after a first cached download.

## Workflow

Fork → branch → change + tests → `python -m unittest` green → PR with a
description of the statistical implications (or a statement that there are
none).
