# Equity Direction Research Pipeline

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-18%20passing-brightgreen)
![Status](https://img.shields.io/badge/status-research-orange)

A statistically rigorous, walk-forward research pipeline for next-day equity
direction prediction — built to answer the question honestly rather than to
manufacture a backtest. Every design decision prioritizes **statistical
validity over impressive numbers**: leakage-tested features, selection-bias
deflation, execution-lag realism, and a never-touched holdout.

> **The headline result is a defensible negative.** On liquid US equities
> (e.g. SPY), after execution lag, transaction costs, Deflated Sharpe
> correction and a selection-free holdout, the pipeline finds **no
> statistically significant edge** — exactly what market efficiency predicts
> for this target, and exactly what a trustworthy pipeline should report.
> The deliverable is the *instrument*, demonstrated on the hardest possible
> question: it tells you whether an edge is real, and here it correctly says
> no. A pipeline that cannot produce a negative result cannot produce a
> credible positive one.

## What it does

```
python stock_predictor.py SPY
```

downloads 10 years of daily data (price + VIX complex, rates, credit),
engineers 18 leak-free features, evaluates 5 model families (calibrated
RandomForest, Logistic control, XGBoost, LightGBM, CatBoost) under
expanding-window walk-forward validation with an embargo, tunes decision
thresholds on out-of-sample probabilities only, prices the strategy with
1-day execution lag + transaction costs + volatility targeting, quantifies
significance (Sharpe SE, PSR, **Deflated Sharpe Ratio**, block-bootstrap CI),
evaluates the selected model once on a reserved final holdout — and writes a
full **HTML + PDF research report**, a JSON run manifest, and
publication-quality figures.

## Quick start

```bash
pip install -r requirements.txt

python stock_predictor.py                 # interactive prompt
python stock_predictor.py SPY             # scriptable
python stock_predictor.py QQQ --years 15 --cost-bps 2 --long-flat
python stock_predictor.py SPY --config config.json   # file-based config
python -m unittest -v test_stock_predictor           # offline test suite
```

Outputs per run:

| Artifact | Location |
|---|---|
| HTML report (self-contained) | `reports/<TICKER>_<timestamp>/report.html` |
| PDF report | `reports/<TICKER>_<timestamp>/report.pdf` |
| Figures (11 PNGs) | `reports/<TICKER>_<timestamp>/figures/` |
| Model comparison table | `reports/<TICKER>_<timestamp>/model_comparison.csv` |
| Run manifest (config + all metrics) | `runs/<TICKER>_<timestamp>.json` |

A sample report is included in [`examples/`](examples/).

## Pipeline architecture

```mermaid
flowchart LR
    A[Yahoo Finance<br/>+ TTL disk cache] --> B[Ingest validation<br/>dedupe, sanity gates]
    B --> C[Feature engineering<br/>18 causal features]
    C --> D[Research window 85%]
    C --> H[Holdout 15%<br/>NEVER touched by selection]
    D --> E[Walk-forward validation<br/>expanding window + embargo]
    E --> F[Model comparison<br/>5 families + linear control]
    F --> G[Cost-aware backtest<br/>1-day lag, vol targeting]
    G --> I[Statistical inference<br/>PSR, DSR, bootstrap CI]
    F -->|selected model, once| H
    H --> J[Reports<br/>HTML + PDF + manifest]
    I --> J
```

## Design decisions

Each row states a choice and the failure mode it removes. Most of them cost
apparent performance; that is the point.

| Decision | Rationale |
|---|---|
| Expanding-window walk-forward with an embargo | Random-shuffle CV trains on the future. The embargo additionally purges the overlap region between folds; causality is enforced by unit test, not assumed. |
| 1-day execution lag | A signal formed at close *t* cannot fill at close *t*. Lag-0 vs lag-1 decay is reported, so the cost of realism is visible rather than hidden. |
| Sharpe **standard errors**, PSR, block-bootstrap CI | A Sharpe ratio quoted without an error bar is a point estimate presented as a finding. |
| Deflated Sharpe across all model trials | Evaluating 5 model families inflates the winner's Sharpe by construction; DSR prices that search explicitly. |
| 15% holdout, evaluated exactly once | No part of validation, tuning or model selection touches it, so the final number carries no selection bias. |
| Thresholds tuned on out-of-sample probabilities | Tuning on in-sample fits manufactures an edge that does not survive live. |
| Per-side bps costs + 0–10 bps sweep | Every strategy dies at some cost level; the sweep reports where this one dies. |
| Permutation importance on the holdout | Impurity importances are biased toward high-cardinality and high-variance features. |
| HTML/PDF reports, JSON manifests, versioned config | A result that cannot be regenerated from its manifest is an anecdote, not a finding. |

## Documentation

| Document | Contents |
|---|---|
| [docs/Architecture.md](docs/Architecture.md) | System design, folder structure, data flow (Mermaid diagrams) |
| [docs/Methodology.md](docs/Methodology.md) | Statistical methodology: math, intuition, assumptions, references |
| [docs/Features.md](docs/Features.md) | Every feature: formula, financial intuition, causality argument |
| [docs/Models.md](docs/Models.md) | Model zoo, calibration, hyperparameter philosophy |
| [docs/Validation.md](docs/Validation.md) | Leakage taxonomy and how each channel is closed |
| [docs/Backtesting.md](docs/Backtesting.md) | Execution model, costs, sizing, metric definitions |
| [docs/Limitations.md](docs/Limitations.md) | Honest limitations and what would fail live |
| [docs/Portfolio.md](docs/Portfolio.md) | Interview / portfolio presentation material |

## Key references

- Bailey & López de Prado (2012), *The Sharpe Ratio Efficient Frontier* — PSR
- Bailey & López de Prado (2014), *The Deflated Sharpe Ratio* — selection-bias correction
- Bailey, Borwein, López de Prado & Zhu (2014), *Pseudo-Mathematics and Financial Charlatanism*
- Lo (2002), *The Statistics of Sharpe Ratios* — Sharpe standard errors
- López de Prado (2018), *Advances in Financial Machine Learning* — leakage, embargo, labeling
- Moreira & Muir (2017), *Volatility-Managed Portfolios* — vol targeting
- Politis & Romano (1994), *The Stationary Bootstrap* — block bootstrap
- Lou, Polk & Skouras (2019), *A Tug of War: Overnight versus Intraday Expected Returns*

## Disclaimer

Research and educational software. **Not investment advice.** Past performance
— especially backtested performance — does not indicate future results; this
pipeline's own output explains why.

## License

MIT — see [LICENSE](LICENSE).
