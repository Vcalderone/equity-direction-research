# Portfolio & Interview Material

## GitHub project description (short)

> Statistically rigorous walk-forward research pipeline for equity direction
> prediction: leak-tested features, Deflated Sharpe inference, selection-free
> holdout, cost- and execution-aware backtesting, automated HTML/PDF research
> reports. Built to answer honestly — and it does: no significant edge in
> public daily data, proven properly.

## Portfolio description (one paragraph)

> An end-to-end quantitative research platform that evaluates machine-learning
> models for next-day equity direction under professional statistical
> standards. The pipeline enforces causality by unit test, validates with
> embargoed walk-forward splits, prices strategies with execution lag,
> transaction costs and volatility targeting, and quantifies significance with
> Sharpe standard errors, the Probabilistic and Deflated Sharpe Ratios, and
> block-bootstrap confidence intervals. A reserved holdout corrects best-of-N
> selection bias, and every run auto-generates an internal-quality HTML/PDF
> research report. The headline finding — no statistically significant edge in
> public daily features, with the linear control beating every tree ensemble —
> is presented as the honest, expected outcome for an efficient market, and
> demonstrates the difference between a backtest and an experiment.

## LinkedIn post / profile blurb

> I built a quant research pipeline designed to be impossible to fool with
> its own backtest: causality-tested features, embargoed walk-forward
> validation, execution-lagged and cost-aware pricing, Deflated Sharpe
> inference, and a holdout no modeling decision ever touches. Its conclusion
> on daily SPY direction? No edge — and proving that rigorously taught me
> more about real quantitative research than any inflated Sharpe could.
> Python · scikit-learn · XGBoost/LightGBM/CatBoost · statistical inference ·
> automated reporting.

## Resume bullet points

- Built an end-to-end quantitative research pipeline (Python, scikit-learn,
  gradient boosting) evaluating 5 model families for daily equity direction
  under embargoed walk-forward validation with a selection-free final holdout.
- Implemented professional statistical inference for strategy evaluation:
  Sharpe standard errors (Lo 2002), Probabilistic and Deflated Sharpe Ratios
  (Bailey & López de Prado), and circular block-bootstrap confidence intervals.
- Eliminated look-ahead bias by construction and by test — including a
  causality property test asserting feature invariance to future data — and
  corrected best-of-N model selection bias via DSR and a quarantined holdout.
- Engineered a realistic execution model (1-day signal lag, per-side
  transaction costs with 0–10 bps sensitivity analysis, volatility-targeted
  sizing) and automated publication-quality HTML/PDF research reports with
  11 diagnostic figures per experiment.
- Maintained an 18-test offline suite covering cost arithmetic, label
  alignment, execution mechanics and statistical helpers; reproducible runs
  via config files, JSON manifests and cached, validated data ingestion.

## Elevator pitch (30 seconds)

> "I built a research pipeline that answers whether machine learning can
> predict daily stock direction — and engineered it so it can't lie to me.
> Every feature is causality-tested, validation is walk-forward with an
> embargo, the backtest charges costs and a day of execution lag, and the
> final verdict comes from a Deflated Sharpe Ratio and a holdout that no
> modeling decision ever saw. The answer on public daily data is no — and
> being able to prove a negative rigorously is exactly the skill that
> separates research from curve-fitting."

## 2-minute interview explanation

> "The project asks a deliberately brutal question: can ML predict next-day
> direction of a liquid ETF from public data? The interesting part is the
> measurement infrastructure, because in this domain your bugs don't crash —
> they inflate your backtest.
>
> Data flows from a cached, validated ingest into 18 stationary features —
> price/momentum/vol, session structure like the overnight-intraday split,
> and macro signals like the VIX term structure. Validation is expanding
> walk-forward with an embargo gap; a unit test enforces that every feature
> is invariant to deleting the future, which mechanically rules out
> look-ahead. Five model families run side by side, including a regularized
> logistic regression as the linear null — if trees can't beat it, their
> nonlinearity is fitting noise. It turned out they couldn't.
>
> The backtest prices reality: the signal needs the close, so it fills at
> the *next* close; costs are charged on turnover with a sensitivity sweep;
> sizing is vol-targeted. Then inference: the annualized Sharpe's standard
> error on this sample is about 0.5, so I report PSR, and because I picked
> the best of five models I deflate it — DSR — and confirm on a 15% holdout
> that was quarantined from every decision. Result: DSR near zero, holdout
> AUC below 0.5. No edge — which is what market efficiency predicts, and
> the pipeline proves it instead of hiding it. Every run auto-generates an
> HTML and PDF research report where the executive verdict is computed from
> the statistics, so the report can't oversell the result even if I wanted
> it to."

## 10-minute technical presentation outline

1. **The question and the trap** (1 min) — daily direction ≈ the efficient-
   market noise floor; backtests inflate silently; the goal is an instrument
   that cannot fool its operator.
2. **Data & features** (1.5 min) — validated ingest, bounded ffill, coverage
   gates; stationarity-by-construction; the causality unit test.
3. **Validation design** (2 min) — walk-forward + embargo diagram; the
   leakage taxonomy table (9 channels, each with its defense); the holdout
   quarantine protocol.
4. **Execution & costs** (1.5 min) — the lag-0 vs lag-1 decay chart; cost
   sensitivity as the capacity story; vol targeting as a sizing overlay.
5. **Inference layer** (2 min) — Sharpe SE ≈ 0.5 on this sample size; PSR;
   why best-of-5 selection demands the Deflated Sharpe; block bootstrap for
   a distribution-free check.
6. **Results** (1 min) — linear control beats trees; DSR ≈ 0; holdout
   confirms; what the permutation importances show.
7. **What I'd do with real resources** (1 min) — richer information sets,
   cross-sectional reformulation, triple-barrier labels; why methodology is
   no longer the binding constraint.

## Anticipated interview questions & answers

**"Why is your headline result negative?"** Because the question is the
hardest one in the asset class and the instrument is honest. A pipeline
demonstrated only on positive results is untested where it matters.

**"What was the subtlest bug you prevented?"** Threshold tuning on in-sample
`predict_proba` — probabilities from a model scored on its own training data
are overconfidently separated, so the tuned threshold optimizes a
distribution that never occurs at test time. Fixed with an internal
time-split; the general lesson is that *any* decision parameter needs its own
out-of-sample data.

**"What would you change first for production?"** The data layer: a
point-in-time vendor, and intraday timestamps so the execution model can
tighten from a 1-day lag to a 15:55-signal MOC fill. The statistics are
already production-grade; the data is not.
