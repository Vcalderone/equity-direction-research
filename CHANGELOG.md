# Changelog

All notable changes to this project. Format follows
[Keep a Changelog](https://keepachangelog.com/); versions follow SemVer.

## [2.1.0] — 2026-07-02

Research-platform release: professional reporting, documentation and
repository packaging. No changes to research methodology.

### Added
- `reporting.py`: automatic self-contained HTML report and multi-page PDF
  after every run, with 11 publication-quality figures (equity, drawdown,
  rolling Sharpe, cost sensitivity, ROC, precision-recall, calibration,
  confusion matrix, probability distributions, correlation heatmap,
  permutation importance) and an executive verdict computed from the
  statistics, not written by hand.
- JSON config-file support (`--config`, `config.example.json`) with
  precedence: defaults < file < CLI flags.
- `--no-report` flag; report generation is non-fatal by design.
- Documentation set: README, Architecture, Methodology, Features, Models,
  Validation, Backtesting, Limitations, Portfolio (docs/).
- Repository scaffolding: LICENSE (MIT), CONTRIBUTING, CHANGELOG,
  .gitignore, pyproject.toml, sample report in examples/.
- Report-generation smoke test (suite now 18 tests).

### Changed
- Permutation importance now returns its table so the report reuses the
  exact printed numbers.
- Config snapshot factored into `current_config()`, shared by manifest and
  report so recorded configuration cannot diverge.

## [2.0.0] — 2026-07-02

Statistical-rigor release. Headline: the pipeline now measures its own
significance and corrects its own selection bias.

### Added
- 1-day execution lag with lag-0 vs lag-1 decay reporting.
- Sharpe standard errors (Lo 2002), Probabilistic Sharpe Ratio
  (Bailey & López de Prado 2012), Deflated Sharpe Ratio across model trials
  (Bailey & López de Prado 2014), circular block-bootstrap 95% CI
  (Politis & Romano 1994).
- Reserved 15% selection-free holdout with embargoed final fit.
- Regularized logistic regression as the linear control model.
- Session-structure features: overnight gap, intraday return, relative
  volume, day-of-week.
- Volatility-targeted position sizing (10% budget, 1.5× cap).
- Permutation importance on the holdout (replaces impurity importances).
- Brier score; transaction-cost sensitivity sweep (0–10 bps).
- Ingest validation gate; bounded macro forward-fill; feature coverage gates.
- Threshold optimization moved to out-of-sample probabilities from an
  internal time split (was: in-sample `predict_proba`).
- Minimum-train-size floor for walk-forward folds.
- TTL disk cache for downloads; CLI arguments; JSON run manifests.
- Offline unit-test suite (17 tests) including the feature-causality
  property test.

### Fixed
- Function defaults binding module constants at import time, which would
  have silently ignored CLI overrides.

## [1.1.0] — 2026-07-02

### Fixed
- Crash in feature-importance reporting: truthiness check on an unfitted
  sklearn ensemble triggered `__len__` on a nonexistent `estimators_`
  attribute. Replaced with explicit `is None` checks.

## [1.0.0] — baseline

- Walk-forward validated direction classifier: RandomForest + optional
  XGBoost/LightGBM/CatBoost, calibrated probabilities, macro features
  (VIX complex, rates, credit), transaction-cost-aware backtest.
