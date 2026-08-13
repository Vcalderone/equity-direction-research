# Models

## The zoo

| Model | Role | Key settings |
|---|---|---|
| Logistic regression (scaled, L2, C=0.1) | **Linear control / null hypothesis** | StandardScaler + LogisticRegression pipeline |
| RandomForest | Bagged-tree baseline | 300 trees, depth 5, min_samples_leaf 50 |
| XGBoost* | Gradient boosting | 300 rounds, depth 3, lr 0.03, subsample 0.8 |
| LightGBM* | Gradient boosting | 300 rounds, depth 3, 15 leaves, lr 0.03 |
| CatBoost* | Gradient boosting | 300 iters, depth 3, l2_leaf_reg 3 |

*Optional — the pipeline degrades gracefully if not installed.

## Hyperparameter philosophy: restraint as a design choice

Daily direction is an extremely low signal-to-noise problem where
**overfitting is the dominant failure mode**. All tree models are therefore
deliberately shallow (depth 3–5), heavily leaf-regularized, and subsampled.
There is intentionally **no hyperparameter search**: with this little signal,
nested tuning mostly optimizes noise, and a tuned configuration selected on
in-sample criteria adds another layer of selection bias. The trade-off — the
settings are unvalidated defaults — is documented rather than hidden.

## Why the linear control is the most important model

Four correlated tree ensembles constitute a much narrower hypothesis space
than they appear to; comparing them to each other tests almost nothing. The
logistic regression provides the two falsifiable claims that matter:

1. If trees beat logistic → the features contain nonlinear structure.
2. If logistic beats trees → tree capacity is fitting noise.
3. If neither beats AUC 0.50 → the features carry no signal, full stop.

On SPY, outcome 2–3 obtains — which is the diagnostic functioning, not
failing.

## Probability calibration

Every model is wrapped in `CalibratedClassifierCV(method="sigmoid")` with an
internal `TimeSeriesSplit(3)` — sklearn's default shuffled folds would let
the calibrator see the future. Calibration is verified (not assumed) via the
Brier score column in the comparison table. Known cost: with `ensemble=True`
the calibrated model averages 3 sub-models each fitted on a fraction of the
window, and fit cost triples — an accepted trade for meaningful thresholds.

## Model selection protocol

1. Rank by **cross-fold mean AUC** (stability), not pooled AUC (luck-prone).
2. Report cross-fold std beside it.
3. Deflate the winner's Sharpe by the expected-max of N trials (DSR).
4. Confirm on the selection-free holdout — the only unbiased estimate.
