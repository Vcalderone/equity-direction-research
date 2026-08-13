#!/usr/bin/env python3
"""
Next-Day Directional Movement Predictor — Enhanced Research Pipeline
====================================================================

A research pipeline for next-day equity direction, built on four core
design decisions:

  1. WALK-FORWARD validation (expanding window) with an embargo gap to
     prevent leakage across the train/test boundary — replaces the single
     80/20 split.
  2. Gradient-boosted models — XGBoost, LightGBM, CatBoost — benchmarked
     against RandomForest. Each booster is optional; the pipeline degrades
     gracefully if a library is not installed.
  3. Macro & options-market features — VIX level & term structure (implied
     volatility), 10-year Treasury yield changes (rates), and a HYG/LQD
     credit-spread proxy (risk appetite). These are forward-looking signals
     absent from pure price history.
  4. Calibrated probabilities + a transaction-cost-aware backtest reporting
     Sharpe, annualized return, max drawdown and hit-rate vs. buy-and-hold —
     because classification accuracy alone does not measure a tradable edge.

Rigor controls layered on top of that core:

  5. EXECUTION REALISM — signals formed at close t fill at close t+1
     (EXECUTION_LAG_DAYS); volatility-targeted position sizing; cost- and
     timing-sensitivity sweeps.
  6. STATISTICAL INFERENCE — Sharpe standard errors (Lo 2002), Probabilistic
     Sharpe Ratio (Bailey & Lopez de Prado 2012), Deflated Sharpe Ratio
     pricing best-of-N model selection (Bailey & Lopez de Prado 2014), and a
     circular block-bootstrap CI (Politis & Romano 1994).
  7. SELECTION-BIAS CONTROL — the final HOLDOUT_FRACTION of history is never
     touched by validation, threshold tuning or model selection; the chosen
     model is evaluated on it exactly once.
  8. HONEST BASELINES & DIAGNOSTICS — a regularized logistic regression as
     the linear control, Brier scores to verify calibration, and permutation
     importance on the holdout instead of biased impurity importances.
  9. LEAKAGE-FREE THRESHOLDS — decision thresholds tuned on out-of-sample
     probabilities from an internal time split, never on in-sample fits.
 10. INFRASTRUCTURE — ingest data-quality gate, bounded macro forward-fill,
     TTL disk cache for downloads, CLI arguments (backward-compatible
     interactive prompt), JSON run manifests, and an offline unit-test suite
     (test_stock_predictor.py) covering every statistically critical helper.

Zero look-ahead bias is preserved everywhere: every feature at time t uses
only information available at/before t; the target references t+1; the
walk-forward embargo purges the overlap region between folds; the causality
property is enforced by test (features must be invariant to deleting the
future).

Usage
-----
    python stock_predictor.py                # interactive prompt
    python stock_predictor.py SPY            # scriptable
    python stock_predictor.py SPY --years 15 --cost-bps 2 --long-flat
    python -m unittest -v test_stock_predictor

Author: Vicente Calderon East
Python : 3.9+
Core deps    : yfinance, pandas, numpy, scikit-learn, scipy
Optional deps: xgboost, lightgbm, catboost   (pip install as desired)
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    sys.exit("Missing dependency. Install with: pip install yfinance")

from scipy.stats import kurtosis as _scipy_kurtosis
from scipy.stats import norm as _norm
from scipy.stats import skew as _scipy_skew
from sklearn.base import ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("quant")

# ----------------------------------------------------------------------------
# Global configuration
# ----------------------------------------------------------------------------
RANDOM_STATE: int = 42           # single seed threaded through every estimator
LOOKBACK_YEARS: int = 10         # history to download
WF_SPLITS: int = 8               # number of walk-forward folds
WF_EMBARGO: int = 5              # embargo (gap) in days between train and test
CALIBRATE: bool = True           # wrap models in probability calibration
TRADING_DAYS: int = 252          # for annualization
COST_BPS: float = 1.0            # per-side transaction cost, basis points
LONG_SHORT: bool = True          # True: long/short; False: long/flat backtest
OPTIMIZE_THRESHOLD: bool = True  # tune the decision threshold per fold (train-only)
# Decision-threshold search grid. Centered on 0.5 and deliberately narrow: a
# single scalar tuned on in-sample data has negligible over-fit risk, but a wide
# grid would let the strategy chase noise, so we keep it tight around the prior.
THRESHOLD_GRID: np.ndarray = np.linspace(0.40, 0.60, 21)
# A macro feature is kept only if it covers at least this fraction of the target
# asset's history. Series with poorer coverage (e.g. VIX3M pre-2017) are dropped
# rather than silently truncating years of data for every other feature.
MACRO_MIN_COVERAGE: float = 0.80

# --- Execution & statistical-validity settings -------------------------------
# Every feature requires the day-t closing print, so a fill AT that close does
# not exist; the earliest realistic execution is the next close. Lag 0 is still
# reported alongside for transparency about signal decay.
EXECUTION_LAG_DAYS: int = 1
MIN_TRAIN_DAYS: int = 750        # skip walk-forward folds trained on less (~3y)
HOLDOUT_FRACTION: float = 0.15   # final slice never seen by model selection
MIN_HOLDOUT_DAYS: int = 100      # below this, skip the holdout evaluation
FFILL_LIMIT: int = 5             # max consecutive days a macro gap may be filled
MAX_ABS_DAILY_RETURN: float = 0.25  # ingest sanity threshold (warn only)
COST_SENSITIVITY_BPS: Tuple[float, ...] = (0.0, 1.0, 2.0, 5.0, 10.0)

# --- Position sizing ---------------------------------------------------------
# Scale |position| to a constant volatility budget using trailing realized vol
# (known at signal time, so causal). Binary full-notional sizing takes the same
# risk at VIX 15 and VIX 80; vol targeting is one of the most robust known
# improvements for daily directional strategies (Moreira & Muir 2017, JF;
# Harvey et al. 2018, JPM). Direction (threshold) and sizing stay separate:
# the threshold is tuned on unit positions, sizing is applied as an overlay.
VOL_TARGETING: bool = True
VOL_TARGET_ANNUAL: float = 0.10  # annualized vol budget for the strategy
MAX_LEVERAGE: float = 1.5        # cap on the vol-scaling multiplier

# --- Infrastructure ----------------------------------------------------------
USE_CACHE: bool = True           # disk-cache downloads (reliability + intra-
                                 # session reproducibility vs. a rate-limited,
                                 # silently-revised free API)
CACHE_TTL_HOURS: float = 12.0
CACHE_DIR: Path = Path(__file__).resolve().parent / ".data_cache"
RUNS_DIR: Path = Path(__file__).resolve().parent / "runs"
WRITE_MANIFEST: bool = True      # persist a JSON record of config + results
GENERATE_REPORT: bool = True     # write HTML+PDF research report after each run
N_BOOTSTRAP: int = 1000          # block-bootstrap draws for the Sharpe CI
BOOTSTRAP_BLOCK: int = 20        # block length (days) preserves vol clustering

# Price-only features. Macro features are appended dynamically at runtime.
PRICE_FEATURES: List[str] = [
    "log_return",
    "volatility_20d",
    "px_to_sma10",   # stationary: price distance from 10-day SMA
    "px_to_sma50",   # stationary: price distance from 50-day SMA
    "sma_ratio",
    "rsi_14",
    "hl_range",
    "cum_return_5d",
    "vol_regime",     # realized-vol regime (current vs. 1y median)
]
TARGET_COLUMN: str = "target"
FWD_RETURN_COLUMN: str = "fwd_return"  # realized next-day log return (backtest)

# Optional booster availability is probed once at import time.
try:
    from xgboost import XGBClassifier

    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    from lightgbm import LGBMClassifier

    _HAS_LGBM = True
except ImportError:
    _HAS_LGBM = False

try:
    from catboost import CatBoostClassifier

    _HAS_CATBOOST = True
except ImportError:
    _HAS_CATBOOST = False


# ----------------------------------------------------------------------------
# Data acquisition
# ----------------------------------------------------------------------------
def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten a possible (field, ticker) MultiIndex to single-level columns."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def _cached_download(key: str, fetch) -> pd.DataFrame:
    """Disk-cached wrapper around a download callable.

    Two purposes: (1) reliability — Yahoo rate-limits repeated requests, the
    pipeline's most common real-world failure; (2) intra-session
    reproducibility — within the TTL every run sees IDENTICAL data, so
    run-to-run differences are attributable to code, not to Yahoo silently
    revising history. Cache I/O is strictly best-effort: any failure falls
    back to a live fetch.
    """
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in key)
    path = CACHE_DIR / f"{safe}.pkl"
    if USE_CACHE:
        try:
            age_h = (time.time() - path.stat().st_mtime) / 3600.0
            if age_h < CACHE_TTL_HOURS:
                cached = pd.read_pickle(path)
                if isinstance(cached, pd.DataFrame) and not cached.empty:
                    logger.info("Cache hit: %s (age %.1f h).", safe, age_h)
                    return cached
        except Exception:
            pass  # missing/corrupt cache -> live fetch

    df = fetch()
    if USE_CACHE and isinstance(df, pd.DataFrame) and not df.empty:
        try:
            CACHE_DIR.mkdir(exist_ok=True)
            df.to_pickle(path)
        except Exception as exc:
            logger.warning("Cache write failed for %s: %s", safe, exc)
    return df


def validate_price_data(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Ingest-time data-quality gate.

    Yahoo data occasionally contains duplicated dates, zero/negative prices and
    bad prints. In a low signal-to-noise problem a single corrupt bar poisons
    every rolling window that touches it, and — worse — does so silently.
    Checks: (a) sorted, de-duplicated index; (b) strictly positive prices;
    (c) a warning (not a drop) for daily moves beyond MAX_ABS_DAILY_RETURN so a
    genuine crash day is never deleted but a fat-fingered print is surfaced.
    """
    df = df.sort_index()
    if df.index.has_duplicates:
        n_dup = int(df.index.duplicated().sum())
        logger.warning("'%s': dropping %d duplicated dates (keeping last).", ticker, n_dup)
        df = df[~df.index.duplicated(keep="last")]

    bad = df["price"] <= 0
    if bad.any():
        logger.warning("'%s': dropping %d rows with non-positive prices.", ticker, int(bad.sum()))
        df = df[~bad]

    abs_ret = np.log(df["price"] / df["price"].shift(1)).abs()
    extreme = abs_ret > MAX_ABS_DAILY_RETURN
    if extreme.any():
        dates = ", ".join(str(d.date()) for d in df.index[extreme][:5])
        logger.warning(
            "'%s': %d daily move(s) exceed %.0f%% — verify these are real, not bad prints: %s",
            ticker, int(extreme.sum()), 100 * MAX_ABS_DAILY_RETURN, dates,
        )
    return df


def download_price_data(ticker: str, years: int = LOOKBACK_YEARS) -> pd.DataFrame:
    """Download adjusted daily OHLCV history for ``ticker``.

    auto_adjust=True (yfinance default) returns split/dividend-adjusted OHLC,
    so ``Close`` is already the adjusted close. We never fall back to a raw
    unadjusted close, which would inject artificial jumps into return features.

    Raises
    ------
    ValueError
        If no data is returned for the supplied ticker.
    """
    raw = _cached_download(
        f"{ticker}_{years}y",
        lambda: yf.download(
            ticker,
            period=f"{years}y",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
        ),
    )
    if raw is None or raw.empty:
        raise ValueError(
            f"No data returned for ticker '{ticker}'. It may be delisted, "
            "misspelled, or unsupported by Yahoo Finance."
        )

    df = _flatten_columns(raw).copy()

    if "Adj Close" in df.columns:
        df["price"] = df["Adj Close"]
    elif "Close" in df.columns:
        df["price"] = df["Close"]  # already adjusted under auto_adjust=True
    else:
        raise ValueError(f"Downloaded data for '{ticker}' has no Close column.")

    return validate_price_data(df, ticker)


def _download_closes(tickers: List[str], years: int = LOOKBACK_YEARS) -> pd.DataFrame:
    """Batch-download adjusted closes for several tickers in a single request.

    Batching replaces N sequential network round-trips with one, which is both
    faster and more robust (fewer independent failure points). Best-effort: on
    total failure an empty DataFrame is returned so the caller can proceed on
    price features alone. Columns are ticker symbols; missing tickers are simply
    absent.
    """
    try:
        raw = _cached_download(
            f"macro_{years}y",
            lambda: yf.download(
                tickers,
                period=f"{years}y",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            ),
        )
    except Exception as exc:  # network / API failure
        logger.warning("Macro batch download failed (%s); skipping macro block.", exc)
        return pd.DataFrame()

    if raw is None or raw.empty:
        return pd.DataFrame()

    # With multiple tickers yfinance returns a (field, ticker) MultiIndex; with a
    # single surviving ticker it may return flat columns.
    if isinstance(raw.columns, pd.MultiIndex):
        fields = raw.columns.get_level_values(0)
        field = "Adj Close" if "Adj Close" in fields else "Close"
        closes = raw[field].copy()
    else:
        col = "Adj Close" if "Adj Close" in raw.columns else "Close"
        closes = raw[[col]].copy()
        closes.columns = [tickers[0]]

    return closes.sort_index()


def build_macro_features(index: pd.DatetimeIndex, years: int) -> pd.DataFrame:
    """Construct macro / options-market features aligned to the price index.

    All values are known at the close of day t and therefore causal for a
    prediction of the t -> t+1 move.

    Features
    --------
    vix_level    : CBOE VIX close — market-implied 30-day volatility (fear gauge).
    vix_change   : daily log change in VIX — shifts in expected volatility.
    vix_term     : VIX3M / VIX — the implied-vol term structure. > 1 (contango)
                   is the calm-market norm; < 1 (backwardation) flags acute
                   near-term stress. A genuinely forward-looking options signal.
    tnx_change   : daily change in the 10-year Treasury yield (rates regime).
    credit_ratio : log(HYG / LQD) — high-yield vs. investment-grade credit, a
                   risk-appetite proxy; falling values signal risk-off flows.

    Robustness
    ----------
    A macro series with short history (e.g. VIX3M began ~2017) would, after the
    downstream ``dropna``, silently delete every earlier row for *all* features.
    To avoid that, each candidate feature is kept only if its coverage over the
    target's history is at least ``MACRO_MIN_COVERAGE``; otherwise it is dropped
    (with a logged warning) so the full price history is preserved.
    """
    closes = _download_closes(["^VIX", "^VIX3M", "^TNX", "HYG", "LQD"], years)
    feats: Dict[str, pd.Series] = {}

    if "^VIX" in closes.columns:
        vix = closes["^VIX"]
        feats["vix_level"] = vix
        feats["vix_change"] = np.log(vix / vix.shift(1))
        if "^VIX3M" in closes.columns:
            feats["vix_term"] = closes["^VIX3M"] / vix  # implied-vol term structure

    if "^TNX" in closes.columns:  # 10y yield * 10
        feats["tnx_change"] = closes["^TNX"].diff()

    if "HYG" in closes.columns and "LQD" in closes.columns:
        feats["credit_ratio"] = np.log(closes["HYG"] / closes["LQD"])

    if not feats:
        logger.warning("No macro features available; using price features only.")
        return pd.DataFrame(index=index)

    # Reindex onto the target's trading calendar and forward-fill small holiday
    # misalignments (uses only past values, so still causal). The fill is
    # BOUNDED: an unbounded ffill would carry a dead series forward forever,
    # silently feeding the model a frozen value while still passing the
    # coverage gate below. Beyond FFILL_LIMIT days the gap stays NaN and is
    # surfaced by coverage/dropna instead of being papered over.
    macro = pd.DataFrame(feats).reindex(index).ffill(limit=FFILL_LIMIT)

    # Coverage-gated inclusion: drop columns that would truncate too much history.
    coverage = macro.notna().mean()
    keep = coverage.index[coverage >= MACRO_MIN_COVERAGE].tolist()
    for col in coverage.index[coverage < MACRO_MIN_COVERAGE]:
        logger.warning(
            "Dropping macro feature '%s' (coverage %.0f%% < %.0f%%) to preserve history.",
            col, 100 * coverage[col], 100 * MACRO_MIN_COVERAGE,
        )
    return macro[keep]


# ----------------------------------------------------------------------------
# Feature engineering (fully vectorized)
# ----------------------------------------------------------------------------
def _rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """Wilder-style Relative Strength Index (0-100 momentum oscillator)."""
    delta = prices.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss != 0.0, 100.0)


def build_features(
    df: pd.DataFrame, macro: Optional[pd.DataFrame] = None
) -> Tuple[pd.DataFrame, List[str]]:
    """Construct causal features, the next-day target, and realized fwd return.

    Returns
    -------
    (dataset, feature_columns)
        ``dataset`` has all features + target + fwd_return with NaNs dropped;
        ``feature_columns`` lists the feature names actually available
        (price features plus whichever macro features downloaded successfully).
    """
    out = df.copy()
    price = out["price"]

    # --- Price / momentum / volatility features ---------------------------
    out["log_return"] = np.log(price / price.shift(1))
    out["volatility_20d"] = out["log_return"].rolling(window=20).std()

    # Moving averages are used only as *stationary distances* (price / SMA - 1),
    # never as raw levels. Raw SMA levels are non-stationary: over a decade the
    # price drifts far outside the training range, and tree models cannot
    # extrapolate beyond training support, so a level feature just encodes "how
    # high has price drifted" — a spurious proxy for calendar time. The distance
    # form is bounded, mean-reverting, and carries the same trend information.
    sma_10 = price.rolling(window=10).mean()
    sma_50 = price.rolling(window=50).mean()
    out["px_to_sma10"] = price / sma_10 - 1.0
    out["px_to_sma50"] = price / sma_50 - 1.0
    out["sma_ratio"] = sma_10 / sma_50

    out["rsi_14"] = _rsi(price, window=14)
    if {"High", "Low"}.issubset(out.columns):
        out["hl_range"] = (out["High"] - out["Low"]) / price
    else:
        out["hl_range"] = np.nan
    out["cum_return_5d"] = out["log_return"].rolling(window=5).sum()

    # Volatility regime: current 20d realized vol vs. its trailing 1-year median.
    # > 1 marks a high-volatility regime, < 1 a calm one. Regime matters because
    # the sign and reliability of momentum/mean-reversion signals differ sharply
    # between calm and stressed markets; this lets the trees condition on it.
    # Stationary (a ratio) and strictly causal (trailing median).
    out["vol_regime"] = out["volatility_20d"] / out["volatility_20d"].rolling(
        window=TRADING_DAYS, min_periods=TRADING_DAYS
    ).median()

    # --- Session-structure features -----------------------------------------
    # The close-to-close return conflates two economically distinct sessions:
    # the news-driven overnight gap and the flow-driven intraday move. Their
    # decomposition is one of the better-documented daily regularities (Lou,
    # Polk & Skouras 2019, JFE). Relative volume proxies abnormal
    # participation. Day-of-week is free calendar conditioning the trees can
    # ignore if useless. All values are known at the close of day t (causal).
    if "Volume" in out.columns:
        volume = out["Volume"].replace(0, np.nan)  # zero-volume days -> NaN, not -inf
        out["volume_ratio"] = np.log(volume / volume.rolling(window=20).mean())
    if "Open" in out.columns:
        out["overnight_gap"] = np.log(out["Open"] / price.shift(1))
        out["intraday_ret"] = np.log(price / out["Open"])
    out["dow"] = out.index.dayofweek.astype(float)

    feature_columns: List[str] = list(PRICE_FEATURES)
    for extra in ("volume_ratio", "overnight_gap", "intraday_ret", "dow"):
        if extra in out.columns:
            feature_columns.append(extra)

    # --- Merge macro features ---------------------------------------------
    if macro is not None and not macro.empty:
        for col in macro.columns:
            out[col] = macro[col]
            feature_columns.append(col)

    # --- Target & realized forward return ---------------------------------
    future_price = price.shift(-1)  # brings t+1 close back to row t
    out[TARGET_COLUMN] = (future_price > price).astype(int)
    # Realized next-day log return of the position taken on row t (for backtest).
    out[FWD_RETURN_COLUMN] = np.log(future_price / price)

    # Coverage gate (mirrors the macro logic): a feature whose source column
    # is missing or degenerate (e.g. hl_range when High/Low are absent) would
    # otherwise be all-NaN and cause the dropna below to delete EVERY row.
    coverage = out[feature_columns].notna().mean()
    kept = [c for c in feature_columns if coverage[c] >= 0.5]
    for col in sorted(set(feature_columns) - set(kept)):
        logger.warning(
            "Dropping feature '%s' (coverage %.0f%%) to preserve history.",
            col, 100 * coverage[col],
        )
    feature_columns = kept

    out = out.dropna(subset=feature_columns + [TARGET_COLUMN, FWD_RETURN_COLUMN])
    return out, feature_columns


# ----------------------------------------------------------------------------
# Model zoo
# ----------------------------------------------------------------------------
def _calibrated(base: ClassifierMixin) -> ClassifierMixin:
    """Wrap an estimator in time-series-aware probability calibration.

    Calibration uses an internal expanding-window TimeSeriesSplit so folds
    never train on future data. Handles the sklearn param rename
    (base_estimator -> estimator) across versions.
    """
    if not CALIBRATE:
        return base
    inner_cv = TimeSeriesSplit(n_splits=3)
    kwargs = dict(method="sigmoid", cv=inner_cv)
    params = inspect.signature(CalibratedClassifierCV).parameters
    if "estimator" in params:
        return CalibratedClassifierCV(estimator=base, **kwargs)
    return CalibratedClassifierCV(base_estimator=base, **kwargs)  # older sklearn


def get_models() -> Dict[str, ClassifierMixin]:
    """Build the dict of candidate models, including whichever boosters exist.

    Hyperparameters are deliberately conservative (shallow depth, strong leaf
    regularization) because daily direction is a very low signal-to-noise
    problem where over-fitting is the dominant failure mode.
    """
    models: Dict[str, ClassifierMixin] = {}

    models["RandomForest"] = _calibrated(
        RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=50,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    )

    # Regularized logistic regression — the LINEAR CONTROL. Every other model
    # in the zoo is a tree ensemble; without a linear null there is no way to
    # know whether tree nonlinearity adds information or fits noise. If the
    # trees cannot beat this row (and this row cannot beat 0.50 AUC), the
    # honest conclusion is that the feature set carries no exploitable signal.
    models["Logistic"] = _calibrated(
        Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.1, max_iter=2000, random_state=RANDOM_STATE
                    ),
                ),
            ]
        )
    )

    if _HAS_XGB:
        models["XGBoost"] = _calibrated(
            XGBClassifier(
                n_estimators=300,
                max_depth=3,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
        )

    if _HAS_LGBM:
        models["LightGBM"] = _calibrated(
            LGBMClassifier(
                n_estimators=300,
                max_depth=3,
                num_leaves=15,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbose=-1,
            )
        )

    if _HAS_CATBOOST:
        models["CatBoost"] = _calibrated(
            CatBoostClassifier(
                iterations=300,
                depth=3,
                learning_rate=0.03,
                l2_leaf_reg=3.0,
                random_seed=RANDOM_STATE,
                verbose=False,
            )
        )

    return models


# ----------------------------------------------------------------------------
# Strategy helpers (shared by threshold search and backtest)
# ----------------------------------------------------------------------------
def _positions_from_proba(
    proba: np.ndarray, threshold: "float | np.ndarray", long_short: bool
) -> np.ndarray:
    """Map probabilities to positions given a scalar or per-row threshold."""
    if long_short:
        return np.where(proba >= threshold, 1.0, -1.0)
    return np.where(proba >= threshold, 1.0, 0.0)  # long/flat


def _apply_execution_lag(position: np.ndarray, lag: int) -> np.ndarray:
    """Shift positions forward by ``lag`` days (flat before the first fill).

    A signal formed at close t cannot be executed at close t: the features
    require the closing print. With lag=1 the position decided at close t is
    established at close t+1 and earns the t+1 -> t+2 return — the earliest
    fill available to a strategy that trades at the close. Lag 0 measures the
    (untradable) undecayed signal and is reported only for comparison.
    """
    if lag <= 0:
        return position
    lagged = np.zeros_like(np.asarray(position, dtype=float))
    lagged[lag:] = position[:-lag]
    return lagged


# ----------------------------------------------------------------------------
# Statistical inference on performance estimates
# ----------------------------------------------------------------------------
def _psr_value(returns: np.ndarray, sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio: P(true Sharpe > ``sr_benchmark``).

    Bailey & Lopez de Prado (2012), "The Sharpe Ratio Efficient Frontier",
    Journal of Risk. Uses the non-normal finite-sample distribution of the
    Sharpe estimator (skew/kurtosis-adjusted, Mertens 2002). Inputs are
    per-period (daily) returns; the benchmark is a per-period Sharpe.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n < 30:
        return float("nan")
    sd = r.std(ddof=1)
    if sd <= 0:
        return float("nan")
    sr = float(r.mean() / sd)
    g3 = float(_scipy_skew(r))
    g4 = float(_scipy_kurtosis(r, fisher=False))  # raw kurtosis (normal = 3)
    var_sr = (1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2) / (n - 1)
    if var_sr <= 0:
        return float("nan")
    return float(_norm.cdf((sr - sr_benchmark) / np.sqrt(var_sr)))


def _deflated_sharpe_ratio(
    returns: np.ndarray, trial_daily_sharpes: List[float]
) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014, JPM).

    The comparison table reports the best of N models evaluated on the SAME
    OOS data — its Sharpe is the maximum of N trials, which is upward-biased
    by luck alone. The DSR is the PSR evaluated against the Sharpe the best
    of N *unskilled* trials would be expected to show, given the observed
    cross-trial Sharpe variance. DSR > 0.95 is the conventional bar for "the
    edge survives its own selection process".
    """
    n_trials = len(trial_daily_sharpes)
    if n_trials < 2:
        return float("nan")
    var_trials = float(np.var(trial_daily_sharpes, ddof=1))
    if var_trials <= 0:
        return float("nan")
    euler_gamma = 0.5772156649015329
    z1 = _norm.ppf(1.0 - 1.0 / n_trials)
    z2 = _norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    expected_max_sr = np.sqrt(var_trials) * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
    return _psr_value(returns, sr_benchmark=expected_max_sr)


def _bootstrap_sharpe_ci(
    returns: np.ndarray, alpha: float = 0.05
) -> Tuple[float, float]:
    """Circular block-bootstrap confidence interval for the annualized Sharpe.

    Politis & Romano (1994), "The Stationary Bootstrap", JASA. Resampling
    BLOCKS of consecutive days (wrapping circularly) preserves the short-range
    autocorrelation and volatility clustering that an iid bootstrap would
    destroy — with clustered vol, iid resampling materially understates the
    Sharpe's sampling variance. Complements the parametric PSR/DSR with a
    distribution-free interval. Deterministic under RANDOM_STATE.
    """
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n < 2 * BOOTSTRAP_BLOCK:
        return float("nan"), float("nan")
    rng = np.random.default_rng(RANDOM_STATE)
    n_blocks = int(np.ceil(n / BOOTSTRAP_BLOCK))
    starts = rng.integers(0, n, size=(N_BOOTSTRAP, n_blocks))
    idx = (starts[..., None] + np.arange(BOOTSTRAP_BLOCK)) % n
    samples = r[idx.reshape(N_BOOTSTRAP, -1)[:, :n]]
    means = samples.mean(axis=1)
    sds = samples.std(axis=1, ddof=1)
    sharpes = np.where(sds > 0, np.sqrt(TRADING_DAYS) * means / sds, 0.0)
    lo, hi = np.percentile(sharpes, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _sharpe_inference(returns: np.ndarray) -> Dict[str, float]:
    """Finite-sample inference block for a daily return series.

    Point Sharpe ratios are not evidence: on ~2,000 daily observations the
    standard error of an annualized Sharpe is roughly 0.5 (Lo 2002, "The
    Statistics of Sharpe Ratios", FAJ). Reports the skew/kurtosis-adjusted
    annualized SE and the PSR against a zero benchmark, plus the return skew
    and excess kurtosis (threshold strategies often manufacture negative skew
    that a bare Sharpe hides).
    """
    out = {
        "strategy_sharpe_se": np.nan,
        "strategy_psr": np.nan,
        "ret_skew": np.nan,
        "ret_kurtosis": np.nan,
    }
    r = np.asarray(returns, dtype=float)
    n = len(r)
    if n < 30:
        return out
    sd = r.std(ddof=1)
    if sd <= 0:
        return out
    sr = float(r.mean() / sd)
    g3 = float(_scipy_skew(r))
    g4 = float(_scipy_kurtosis(r, fisher=False))
    out["ret_skew"] = g3
    out["ret_kurtosis"] = g4 - 3.0  # excess kurtosis
    var_sr = (1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2) / (n - 1)
    if var_sr > 0:
        out["strategy_sharpe_se"] = float(np.sqrt(var_sr * TRADING_DAYS))
        out["strategy_psr"] = _psr_value(r)
    return out


def _strategy_returns(
    position: np.ndarray, fwd_return: np.ndarray, cost_bps: float
) -> np.ndarray:
    """Net per-period returns: position * realized return minus turnover cost.

    Turnover is the absolute change in position (2.0 for a long<->short flip);
    the first period is charged for establishing the initial position.
    """
    position = np.asarray(position, dtype=float)
    turnover = np.abs(np.diff(position, prepend=0.0))
    cost = turnover * (cost_bps / 1e4)
    return position * np.asarray(fwd_return, dtype=float) - cost


def _optimize_threshold(
    proba: np.ndarray,
    fwd_return: np.ndarray,
    long_short: bool,
    cost_bps: float,
    grid: np.ndarray = THRESHOLD_GRID,
) -> float:
    """Pick the decision threshold that maximizes cost-aware Sharpe.

    Called ONLY on training-window data, so the chosen threshold never sees the
    test set (no look-ahead). Candidate positions are evaluated under the same
    EXECUTION_LAG_DAYS as the backtest so the tuned threshold optimizes the
    strategy that will actually be traded. Optimizing a single scalar over a
    narrow grid has negligible over-fit risk. Degenerate cases fall back to 0.5.
    """
    best_threshold, best_sharpe = 0.5, -np.inf
    for candidate in grid:
        position = _apply_execution_lag(
            _positions_from_proba(proba, candidate, long_short), EXECUTION_LAG_DAYS
        )
        net = _strategy_returns(position, fwd_return, cost_bps)
        sd = net.std()
        sharpe = net.mean() / sd if sd > 0 else -np.inf
        if sharpe > best_sharpe:
            best_sharpe, best_threshold = sharpe, float(candidate)
    return best_threshold


def _validation_threshold(
    model: ClassifierMixin,
    x: pd.DataFrame,
    y: pd.Series,
    fwd_return: pd.Series,
    val_fraction: float = 0.3,
    embargo: int = WF_EMBARGO,
) -> float:
    """Tune the decision threshold on OUT-OF-SAMPLE probabilities.

    Previous behaviour tuned the threshold on ``predict_proba`` of the very
    data the model was fitted on. In-sample probabilities are overconfidently
    separated, so the threshold was optimized against a distribution that does
    not resemble test-time output. Here the window is split 70/30 in time: a
    CLONE of the model is fitted on the front portion (minus an embargo) and
    the threshold is optimized on the held-out tail — genuine out-of-sample
    probabilities, still strictly inside the training window (no look-ahead).

    Cost: one extra model fit per call. Falls back to 0.5 when the split
    would leave too little data to be meaningful.
    """
    split = int(len(x) * (1.0 - val_fraction))
    train_end = split - embargo
    if train_end < MIN_TRAIN_DAYS // 2 or y.iloc[:train_end].nunique() < 2:
        return 0.5
    fitted = clone(model)
    fitted.fit(x.iloc[:train_end], y.iloc[:train_end])
    proba = fitted.predict_proba(x.iloc[split:])[:, 1]
    return _optimize_threshold(
        proba, fwd_return.iloc[split:].values, LONG_SHORT, COST_BPS
    )


# ----------------------------------------------------------------------------
# Walk-forward validation
# ----------------------------------------------------------------------------
def run_walk_forward(
    model: ClassifierMixin,
    x: pd.DataFrame,
    y: pd.Series,
    fwd_return: pd.Series,
    n_splits: int = WF_SPLITS,
    embargo: int = WF_EMBARGO,
) -> pd.DataFrame:
    """Generate out-of-sample predictions via expanding-window walk-forward.

    For each fold the model trains on all data up to the fold start and
    predicts the next block. An ``embargo`` (gap) of a few days between the
    train tail and the test head purges the region where rolling-window
    features and the shifted target overlap, eliminating boundary leakage.

    When ``OPTIMIZE_THRESHOLD`` is set, the trading threshold is tuned on each
    fold's TRAINING data only and stored per row for the backtest; the ``pred``
    column always uses 0.5 so classification metrics measure the raw classifier
    rather than the trading rule.

    Returns
    -------
    pd.DataFrame
        Concatenated OOS rows indexed by date with columns
        ``[y_true, proba, pred, threshold, fold, fwd_return]``.
    """
    splitter = TimeSeriesSplit(n_splits=n_splits, gap=embargo)
    frames: List[pd.DataFrame] = []

    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(x)):
        x_tr, y_tr = x.iloc[train_idx], y.iloc[train_idx]
        x_te, y_te = x.iloc[test_idx], y.iloc[test_idx]

        # Skip folds whose training window is too short to be meaningful.
        # TimeSeriesSplit gives the first fold only ~1/(n_splits+1) of the
        # sample; a model trained on a few hundred rows contributes mostly
        # noise to the pooled OOS metrics.
        if len(train_idx) < MIN_TRAIN_DAYS:
            continue

        # Skip degenerate folds where the training slice has a single class.
        if y_tr.nunique() < 2:
            continue

        model.fit(x_tr, y_tr)
        proba = model.predict_proba(x_te)[:, 1]
        pred = (proba >= 0.5).astype(int)

        if OPTIMIZE_THRESHOLD:
            # Tuned strictly inside the training window, on out-of-sample
            # probabilities from an internal time split (_validation_threshold)
            # rather than on in-sample predict_proba.
            threshold = _validation_threshold(
                model, x_tr, y_tr, fwd_return.iloc[train_idx]
            )
        else:
            threshold = 0.5

        frames.append(
            pd.DataFrame(
                {
                    "y_true": y_te.values,
                    "proba": proba,
                    "pred": pred,
                    "threshold": threshold,
                    "fold": fold_id,
                    FWD_RETURN_COLUMN: fwd_return.iloc[test_idx].values,
                    # Trailing realized vol at signal time, for vol targeting.
                    "realized_vol": (
                        x_te["volatility_20d"].values
                        if "volatility_20d" in x_te.columns else np.nan
                    ),
                },
                index=x_te.index,
            )
        )

    if not frames:
        raise RuntimeError("Walk-forward produced no usable folds.")
    return pd.concat(frames)


# ----------------------------------------------------------------------------
# Evaluation & backtest
# ----------------------------------------------------------------------------
def classification_metrics(oos: pd.DataFrame) -> Dict[str, float]:
    """Compute headline OOS classification metrics from walk-forward output."""
    y_true, y_pred, proba = oos["y_true"], oos["pred"], oos["proba"]
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba) if y_true.nunique() > 1 else np.nan,
        # Brier score verifies the calibration the pipeline pays 3x fit cost
        # for. Lower is better; an uninformative-but-calibrated forecaster on
        # a ~53/47 problem scores ~0.249. If calibrated models don't beat raw
        # ones here, CALIBRATE should be turned off.
        "brier": brier_score_loss(y_true, proba),
    }
    return metrics


def fold_auc_dispersion(oos: pd.DataFrame) -> Tuple[float, float]:
    """Return (mean, std) of per-fold ROC AUC.

    Pooling all folds into one AUC can be dominated by a single lucky fold.
    Reporting the cross-fold mean and standard deviation exposes *stability*:
    a high mean with a low std is a far more credible edge than the same mean
    with a std that swamps it. This also partially guards against the
    multiple-comparison bias of selecting the best-of-N models on pooled OOS.
    """
    if "fold" not in oos.columns:
        return np.nan, np.nan
    aucs = [
        roc_auc_score(g["y_true"], g["proba"])
        for _, g in oos.groupby("fold")
        if g["y_true"].nunique() > 1
    ]
    if not aucs:
        return np.nan, np.nan
    return float(np.mean(aucs)), float(np.std(aucs))


def _oos_strategy_returns(
    oos: pd.DataFrame,
    threshold: float = 0.5,
    cost_bps: Optional[float] = None,
    long_short: Optional[bool] = None,
    execution_lag: int = EXECUTION_LAG_DAYS,
) -> Tuple[pd.Series, np.ndarray]:
    """Executed positions and net per-period returns for an OOS frame.

    Single source of truth for pricing the strategy — shared by the backtest
    and any inference computation so every consumer prices it identically.
    ``cost_bps``/``long_short`` default to None and are resolved to the module
    globals AT CALL TIME so CLI overrides propagate (a ``=COST_BPS`` default
    would freeze the import-time value).
    """
    if cost_bps is None:
        cost_bps = COST_BPS
    if long_short is None:
        long_short = LONG_SHORT
    df = oos.sort_index()
    thr = df["threshold"].values if "threshold" in df.columns else threshold
    signal_position = _positions_from_proba(df["proba"].values, thr, long_short)

    # Volatility targeting: scale |position| to a constant vol budget using
    # trailing realized vol known at signal time (causal). Applied BEFORE the
    # execution lag so the size decision travels with the direction decision.
    if VOL_TARGETING and "realized_vol" in df.columns:
        daily_target = VOL_TARGET_ANNUAL / np.sqrt(TRADING_DAYS)
        realized = df["realized_vol"].values.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = daily_target / realized
        scale = np.where(np.isfinite(scale), np.minimum(scale, MAX_LEVERAGE), 1.0)
        signal_position = signal_position * scale

    position = _apply_execution_lag(signal_position, execution_lag)
    net = _strategy_returns(position, df[FWD_RETURN_COLUMN].values, cost_bps)
    return pd.Series(net, index=df.index), position


def backtest(
    oos: pd.DataFrame,
    threshold: float = 0.5,
    cost_bps: Optional[float] = None,
    long_short: Optional[bool] = None,
    execution_lag: int = EXECUTION_LAG_DAYS,
) -> Dict[str, float]:
    """Transaction-cost-aware backtest of the model's OOS signal.

    The signal is formed at close t; with ``execution_lag`` = 1 (default) the
    position is established at close t+1 — the earliest fill available to a
    close-based signal — and earns the following day's return. Turnover is
    charged ``cost_bps`` per side. Reports Sharpe with its standard error and
    PSR (P(true Sharpe > 0)), annualized return, drawdown, turnover and
    hit-rate against buy-and-hold — plus return skew/kurtosis, because
    threshold rules often manufacture tail risk a bare Sharpe hides.
    """
    df = oos.sort_index().copy()
    thr = df["threshold"].values if "threshold" in df.columns else threshold

    strat_ret, position = _oos_strategy_returns(
        df, threshold=threshold, cost_bps=cost_bps,
        long_short=long_short, execution_lag=execution_lag,
    )
    bench_ret = df[FWD_RETURN_COLUMN]

    def _sharpe(r: pd.Series) -> float:
        sd = r.std()
        return float(np.sqrt(TRADING_DAYS) * r.mean() / sd) if sd > 0 else 0.0

    def _sortino(r: pd.Series) -> float:
        # Downside deviation only penalizes losses — the risk a trader cares
        # about — so it rewards strategies with asymmetric (right-skewed) payoffs
        # that a symmetric Sharpe understates.
        downside = r[r < 0].std()
        return float(np.sqrt(TRADING_DAYS) * r.mean() / downside) if downside > 0 else 0.0

    def _ann_vol(r: pd.Series) -> float:
        return float(r.std() * np.sqrt(TRADING_DAYS))

    def _max_drawdown(r: pd.Series) -> float:
        equity = r.cumsum().apply(np.exp)  # log returns -> equity curve
        peak = equity.cummax()
        return float((equity / peak - 1.0).min())

    def _cum_return(r: pd.Series) -> float:
        return float(np.exp(r.sum()) - 1.0)

    strat_ann_return = float(np.exp(strat_ret.mean() * TRADING_DAYS) - 1.0)
    strat_max_dd = _max_drawdown(strat_ret)
    # Calmar = annualized return / worst drawdown: return earned per unit of
    # peak-to-trough pain, the metric capital allocators actually size against.
    calmar = float(strat_ann_return / abs(strat_max_dd)) if strat_max_dd < 0 else np.nan

    # Hit rate on EXECUTED positions only (the flat warm-up rows introduced by
    # the execution lag are not bets and should not count as misses).
    active = position != 0
    fwd = df[FWD_RETURN_COLUMN].values
    hit_rate = (
        float((np.sign(position[active]) == np.sign(fwd[active])).mean())
        if active.any() else np.nan
    )
    daily_sd = strat_ret.std(ddof=1)

    return {
        "strategy_sharpe": _sharpe(strat_ret),
        "strategy_daily_sharpe": (
            float(strat_ret.mean() / daily_sd) if daily_sd > 0 else np.nan
        ),
        "strategy_sortino": _sortino(strat_ret),
        "strategy_calmar": calmar,
        "strategy_ann_vol": _ann_vol(strat_ret),
        "strategy_cum_return": _cum_return(strat_ret),
        "strategy_ann_return": strat_ann_return,
        "strategy_max_drawdown": strat_max_dd,
        "buy_hold_sharpe": _sharpe(bench_ret),
        "buy_hold_cum_return": _cum_return(bench_ret),
        "buy_hold_max_drawdown": _max_drawdown(bench_ret),
        "hit_rate": hit_rate,
        "avg_turnover": float(np.abs(np.diff(position, prepend=0.0)).mean()),
        "avg_exposure": float(np.abs(position).mean()),
        "avg_threshold": float(np.mean(thr)) if np.ndim(thr) else float(thr),
        "n_days": int(len(df)),
        **_sharpe_inference(strat_ret.values),
    }


def print_detailed_report(name: str, oos: pd.DataFrame) -> None:
    """Print the full classification report for the winning model."""
    print("\n" + "=" * 64)
    print(f"DETAILED OUT-OF-SAMPLE REPORT — {name}")
    print("=" * 64)
    print(f"OOS observations: {len(oos)}")
    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(oos["y_true"], oos["pred"]))
    print("\nClassification Report:")
    print(classification_report(oos["y_true"], oos["pred"], zero_division=0))


def report_permutation_importance(
    fitted_model: ClassifierMixin,
    x_eval: pd.DataFrame,
    y_eval: pd.Series,
    feature_columns: List[str],
) -> Optional[pd.DataFrame]:
    """Permutation importance on genuinely out-of-sample data.

    Replaces impurity-based ``feature_importances_``, which (a) are biased
    toward continuous / high-cardinality features, (b) split credit
    arbitrarily among correlated features — this feature set has three
    SMA-derived and several vol-related columns — and (c) described a
    full-sample refit that was never evaluated (Strobl et al. 2007; Breiman
    2001). Permuting each feature on held-out data and measuring the AUC drop
    answers the question that matters: what does the model actually rely on
    out of sample? Works for ANY estimator, including calibrated pipelines.
    Values near zero (or negative) within one std of zero mean the feature
    contributes nothing distinguishable from noise.

    Returns the importance table (or None) so downstream consumers — e.g. the
    report generator — reuse the exact numbers that were printed.
    """
    if y_eval.nunique() < 2:
        print("\n(Holdout has a single class; permutation importance skipped.)")
        return None
    try:
        result = permutation_importance(
            fitted_model, x_eval, y_eval,
            scoring="roc_auc", n_repeats=10,
            random_state=RANDOM_STATE, n_jobs=-1,
        )
    except Exception as exc:
        print(f"\n(Permutation importance unavailable: {exc})")
        return None

    table = pd.DataFrame(
        {
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        },
        index=feature_columns,
    )
    print("\nPermutation importances (holdout AUC drop, mean +/- std, 10 shuffles):")
    for feat, row in table.sort_values("importance_mean", ascending=False).iterrows():
        print(f"  {feat:<16} {row['importance_mean']:+.4f} +/- {row['importance_std']:.4f}")
    return table


def evaluate_holdout(
    model: ClassifierMixin,
    name: str,
    research: pd.DataFrame,
    holdout: pd.DataFrame,
    feature_columns: List[str],
) -> Tuple[Optional[Dict[str, float]], Optional[ClassifierMixin]]:
    """Selection-free evaluation of the chosen model on the reserved holdout.

    Model selection (best-of-N on shared walk-forward folds) inflates the
    winner's reported metrics — a multiple-testing bias this pipeline's
    comparison table cannot avoid (Bailey, Borwein, Lopez de Prado & Zhu 2014,
    "Pseudo-Mathematics and Financial Charlatanism"; Harvey & Liu 2015,
    "Backtesting"). The corrective: the model is selected using ONLY the
    research window; here a clone is fitted once on that window (minus an
    embargo), its threshold tuned inside it, and evaluated exactly once on
    data no modelling decision has ever touched. This is the closest thing to
    an unbiased live-performance estimate the pipeline produces — trust it
    over the comparison table.

    Returns the backtest metrics and the fitted model (for post-hoc
    inspection such as feature importance).
    """
    x_res = research[feature_columns]
    y_res = research[TARGET_COLUMN]
    fwd_res = research[FWD_RETURN_COLUMN]

    threshold = (
        _validation_threshold(model, x_res, y_res, fwd_res)
        if OPTIMIZE_THRESHOLD else 0.5
    )

    fitted = clone(model)
    fit_end = len(research) - WF_EMBARGO  # embargo before the holdout head
    fitted.fit(x_res.iloc[:fit_end], y_res.iloc[:fit_end])

    proba = fitted.predict_proba(holdout[feature_columns])[:, 1]
    oos = pd.DataFrame(
        {
            "y_true": holdout[TARGET_COLUMN].values,
            "proba": proba,
            "pred": (proba >= 0.5).astype(int),
            "threshold": threshold,
            FWD_RETURN_COLUMN: holdout[FWD_RETURN_COLUMN].values,
            "realized_vol": (
                holdout["volatility_20d"].values
                if "volatility_20d" in holdout.columns else np.nan
            ),
        },
        index=holdout.index,
    )
    cls = classification_metrics(oos)
    bt = backtest(oos)

    print("\n" + "=" * 64)
    print(f"FINAL HOLDOUT — never used in model selection — {name}")
    print("=" * 64)
    print(f"  Period               : {holdout.index.min().date()} -> "
          f"{holdout.index.max().date()}  ({len(holdout)} days)")
    print(f"  Accuracy / ROC AUC   : {cls['accuracy']:.4f} / {cls['roc_auc']:.4f}")
    print(f"  Brier score          : {cls['brier']:.4f}")
    print(f"  Threshold (research) : {threshold:.3f}")
    print(f"  Sharpe (net, lagged) : {bt['strategy_sharpe']:.4f}  "
          f"(ann. SE ~{bt['strategy_sharpe_se']:.2f})")
    print(f"  PSR  P(SR > 0)       : {bt['strategy_psr']:.4f}")
    hold_returns, _ = _oos_strategy_returns(oos)
    ci_lo, ci_hi = _bootstrap_sharpe_ci(hold_returns.values)
    print(f"  Bootstrap 95% CI (SR): [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    print(f"  Cum. return          : {bt['strategy_cum_return']:.4%}  "
          f"vs buy&hold {bt['buy_hold_cum_return']:.4%}")
    print(f"  Max drawdown         : {bt['strategy_max_drawdown']:.4%}")
    print("  NOTE: walk-forward numbers above are selection-biased upward;")
    print("        this block is the honest estimate.")
    return bt, fitted


# ----------------------------------------------------------------------------
# Orchestration
# ----------------------------------------------------------------------------
def prompt_for_ticker() -> str:
    """Prompt for and normalize a ticker symbol."""
    ticker = input(
        "Enter an ETF or stock ticker (e.g. SPY, QQQ, VTI, AAPL, MSFT, NVDA): "
    ).strip().upper()
    if not ticker:
        sys.exit("No ticker entered. Exiting.")
    return ticker


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """CLI arguments. With no arguments the script prompts interactively; with
    a ticker argument it is scriptable/automatable (cron jobs, batch sweeps,
    CI)."""
    parser = argparse.ArgumentParser(
        description="Walk-forward next-day direction research pipeline."
    )
    parser.add_argument("ticker", nargs="?", default=None,
                        help="Ticker symbol; prompts interactively if omitted.")
    parser.add_argument("--years", type=int, default=LOOKBACK_YEARS,
                        help=f"Years of history (default {LOOKBACK_YEARS}).")
    parser.add_argument("--cost-bps", type=float, default=COST_BPS,
                        help=f"Per-side transaction cost in bps (default {COST_BPS}).")
    parser.add_argument("--long-flat", action="store_true",
                        help="Long/flat instead of long/short positions.")
    parser.add_argument("--no-vol-target", action="store_true",
                        help="Disable volatility-targeted position sizing.")
    parser.add_argument("--no-cache", action="store_true",
                        help="Force fresh downloads, bypassing the disk cache.")
    parser.add_argument("--no-manifest", action="store_true",
                        help="Do not write the JSON run manifest.")
    parser.add_argument("--no-report", action="store_true",
                        help="Skip HTML/PDF report generation.")
    parser.add_argument("--config", metavar="PATH", default=None,
                        help="JSON file overriding configuration constants "
                             "(see config.example.json). CLI flags take "
                             "precedence over the file.")
    return parser.parse_args(argv)


def current_config() -> Dict[str, object]:
    """Snapshot of the run-relevant configuration.

    Single source of truth consumed by both the JSON manifest and the report
    generator, so the recorded configuration can never diverge between them.
    """
    return {
        "lookback_years": LOOKBACK_YEARS,
        "wf_splits": WF_SPLITS,
        "wf_embargo": WF_EMBARGO,
        "min_train_days": MIN_TRAIN_DAYS,
        "holdout_fraction": HOLDOUT_FRACTION,
        "execution_lag_days": EXECUTION_LAG_DAYS,
        "cost_bps": COST_BPS,
        "long_short": LONG_SHORT,
        "vol_targeting": VOL_TARGETING,
        "vol_target_annual": VOL_TARGET_ANNUAL,
        "max_leverage": MAX_LEVERAGE,
        "calibrate": CALIBRATE,
        "optimize_threshold": OPTIMIZE_THRESHOLD,
        "random_state": RANDOM_STATE,
    }


def _apply_config_file(path: str) -> None:
    """Apply overrides from a JSON config file (see config.example.json).

    Keys are case-insensitive names of module configuration constants
    (UPPER_CASE globals). Unknown keys are warned about and ignored rather
    than raising: a typo should not kill a batch of scheduled runs, but it
    must never be silent either.
    """
    with open(path, "r", encoding="utf-8") as fh:
        overrides = json.load(fh)
    allowed = {name for name in globals() if name.isupper()}
    for key, value in overrides.items():
        name = key.upper()
        if name in allowed:
            globals()[name] = value
            logger.info("Config override: %s = %r", name, value)
        else:
            logger.warning("Unknown config key '%s' ignored.", key)


def write_run_manifest(
    ticker: str,
    results: Dict[str, Dict[str, float]],
    best_name: str,
    holdout_metrics: Optional[Dict[str, float]],
) -> None:
    """Persist config + results as a timestamped JSON record.

    Minimum-viable experiment tracking: without a durable record of what each
    run produced under which configuration, research results are folklore —
    unanswerable questions like "what did this show last month?" are exactly
    how selection bias creeps in across sessions. Best-effort: failure to
    write never kills a run.
    """
    if not WRITE_MANIFEST:
        return
    try:
        RUNS_DIR.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        payload = {
            "timestamp": stamp,
            "ticker": ticker,
            "config": current_config(),
            "best_model": best_name,
            "walk_forward_results": results,
            "holdout": holdout_metrics,
        }
        path = RUNS_DIR / f"{ticker}_{stamp}.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=float)
        logger.info("Run manifest written: %s", path)
    except Exception as exc:
        logger.warning("Could not write run manifest: %s", exc)


def main(argv: Optional[List[str]] = None) -> None:
    """End-to-end enhanced pipeline."""
    args = parse_args(argv)

    # Config precedence: module defaults < --config file < explicit CLI flags.
    # Globals-as-config is a deliberate, documented trade-off to preserve the
    # existing architecture; every override happens HERE and nowhere else.
    global LOOKBACK_YEARS, COST_BPS, LONG_SHORT, VOL_TARGETING, USE_CACHE
    global WRITE_MANIFEST, GENERATE_REPORT
    if args.config:
        try:
            _apply_config_file(args.config)
        except Exception as exc:
            sys.exit(f"ERROR: could not read config file '{args.config}': {exc}")
    LOOKBACK_YEARS = args.years
    COST_BPS = args.cost_bps
    if args.long_flat:
        LONG_SHORT = False
    if args.no_vol_target:
        VOL_TARGETING = False
    if args.no_cache:
        USE_CACHE = False
    if args.no_manifest:
        WRITE_MANIFEST = False
    if args.no_report:
        GENERATE_REPORT = False

    ticker = (args.ticker or prompt_for_ticker()).strip().upper()

    # --- Data acquisition --------------------------------------------------
    try:
        prices = download_price_data(ticker, years=LOOKBACK_YEARS)
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")
    except Exception as exc:
        sys.exit(f"ERROR: Failed to download data for '{ticker}': {exc}")

    logger.info(
        "Downloaded %d daily bars for '%s' (%s -> %s).",
        len(prices), ticker, prices.index.min().date(), prices.index.max().date(),
    )

    logger.info("Downloading macro / options-market features (VIX, rates, credit)...")
    macro = build_macro_features(prices.index, LOOKBACK_YEARS)
    if macro.empty:
        logger.info("No macro series available — proceeding on price features only.")
    else:
        logger.info("Added macro features: %s", ", ".join(macro.columns))

    # --- Feature engineering ----------------------------------------------
    dataset, feature_columns = build_features(prices, macro)
    if len(dataset) < 400:
        sys.exit(
            f"ERROR: Only {len(dataset)} usable rows after feature engineering; "
            "not enough history for reliable walk-forward validation."
        )
    logger.info(
        "Usable samples: %d (%s -> %s) | Features: %d",
        len(dataset), dataset.index.min().date(), dataset.index.max().date(),
        len(feature_columns),
    )

    # --- Research / holdout partition ---------------------------------------
    # The final HOLDOUT_FRACTION of history is reserved and NEVER touched by
    # walk-forward evaluation, threshold tuning or model selection. Selecting
    # the best of N models on shared OOS folds inflates its metrics (multiple
    # testing); the holdout provides one selection-free estimate at the end.
    n_holdout = int(round(len(dataset) * HOLDOUT_FRACTION))
    if n_holdout >= MIN_HOLDOUT_DAYS:
        research, holdout = dataset.iloc[:-n_holdout], dataset.iloc[-n_holdout:]
    else:
        research, holdout = dataset, dataset.iloc[0:0]
        logger.warning(
            "History too short for a holdout slice; selection bias in the "
            "comparison table will NOT be corrected."
        )
    logger.info(
        "Research window: %d rows (%s -> %s) | Holdout reserved: %d rows.",
        len(research), research.index.min().date(), research.index.max().date(),
        len(holdout),
    )

    x = research[feature_columns]
    y = research[TARGET_COLUMN]
    fwd_return = research[FWD_RETURN_COLUMN]

    # Naive baseline: fraction of up-days. A directional model must beat both
    # this (always-predict-up accuracy) and 0.50 ROC AUC to add any information.
    up_rate = float(y.mean())
    logger.info(
        "Baseline up-day rate: %.4f (always-up accuracy); random ROC AUC = 0.50.",
        up_rate,
    )

    available = get_models()
    logger.info("Models: %s", ", ".join(available))
    missing = [
        n
        for n, present in [
            ("xgboost", _HAS_XGB),
            ("lightgbm", _HAS_LGBM),
            ("catboost", _HAS_CATBOOST),
        ]
        if not present
    ]
    if missing:
        logger.info("Not installed, skipped: %s", ", ".join(missing))

    # --- Walk-forward evaluation of every model ---------------------------
    results: Dict[str, Dict[str, float]] = {}
    oos_by_model: Dict[str, pd.DataFrame] = {}

    for name, model in available.items():
        logger.info("Walk-forward validating: %s ...", name)
        try:
            oos = run_walk_forward(model, x, y, fwd_return)
        except Exception as exc:
            logger.warning("Skipped %s: %s", name, exc)
            continue
        oos_by_model[name] = oos
        auc_mean, auc_std = fold_auc_dispersion(oos)
        results[name] = {
            **classification_metrics(oos),
            **backtest(oos),
            "fold_auc_mean": auc_mean,
            "fold_auc_std": auc_std,
        }

    if not results:
        sys.exit("ERROR: No model produced valid walk-forward results.")

    # --- Comparison table --------------------------------------------------
    table = pd.DataFrame(results).T
    display_cols = [
        "accuracy",
        "roc_auc",
        "fold_auc_mean",
        "fold_auc_std",
        "brier",
        "strategy_sharpe",
        "strategy_sharpe_se",
        "strategy_psr",
        "strategy_ann_return",
        "strategy_max_drawdown",
    ]
    # Rank by cross-fold mean AUC rather than pooled AUC: a model that is
    # consistently informative across regimes is preferred over one that owes a
    # high pooled score to a single fold.
    table = table[display_cols].sort_values("fold_auc_mean", ascending=False)
    print("\n" + "=" * 78)
    print("MODEL COMPARISON (out-of-sample, walk-forward)")
    print("=" * 78)
    with pd.option_context("display.float_format", lambda v: f"{v:0.4f}"):
        print(table.to_string())

    # --- Detailed report + backtest for the best model --------------------
    best_name = table.index[0]
    best_oos = oos_by_model[best_name]
    print_detailed_report(best_name, best_oos)

    bt = backtest(best_oos)
    print(f"\nBacktest (cost-aware, walk-forward OOS, {EXECUTION_LAG_DAYS}-day execution lag):")
    print(f"  Days traded          : {bt['n_days']}")
    print(f"  Avg. threshold        : {bt['avg_threshold']:.3f}"
          + ("  (tuned per fold, OOS-validated)" if OPTIMIZE_THRESHOLD else "  (fixed)"))
    print(f"  Hit rate             : {bt['hit_rate']:.4f}")
    print(f"  Strategy Sharpe      : {bt['strategy_sharpe']:.4f}"
          f"  (ann. SE ~{bt['strategy_sharpe_se']:.2f})")
    print(f"  PSR  P(SR > 0)       : {bt['strategy_psr']:.4f}")
    # DSR prices the best-of-N selection: PSR against the Sharpe the best of
    # N unskilled trials would show by luck (Bailey & Lopez de Prado 2014).
    trial_sharpes = [
        r["strategy_daily_sharpe"] for r in results.values()
        if np.isfinite(r.get("strategy_daily_sharpe", np.nan))
    ]
    best_returns, _ = _oos_strategy_returns(best_oos)
    dsr = _deflated_sharpe_ratio(best_returns.values, trial_sharpes)
    print(f"  DSR  (N={len(trial_sharpes)} trials)   : {dsr:.4f}")
    print(f"  Strategy Sortino     : {bt['strategy_sortino']:.4f}")
    print(f"  Strategy Calmar      : {bt['strategy_calmar']:.4f}")
    print(f"  Return skew / x-kurt : {bt['ret_skew']:.2f} / {bt['ret_kurtosis']:.2f}")
    print(f"  Avg daily turnover   : {bt['avg_turnover']:.3f}")
    print(f"  Avg exposure         : {bt['avg_exposure']:.3f}")
    print(f"  Strategy ann. vol    : {bt['strategy_ann_vol']:.4%}")
    print(f"  Strategy cum. return : {bt['strategy_cum_return']:.4%}")
    print(f"  Strategy ann. return : {bt['strategy_ann_return']:.4%}")
    print(f"  Strategy max drawdown: {bt['strategy_max_drawdown']:.4%}")
    print(f"  Buy&Hold Sharpe      : {bt['buy_hold_sharpe']:.4f}")
    print(f"  Buy&Hold cum. return : {bt['buy_hold_cum_return']:.4%}")
    print(f"  Buy&Hold max drawdown: {bt['buy_hold_max_drawdown']:.4%}")

    # Execution-timing sensitivity: the gap between lag-0 (fill at the same
    # close the signal needs — untradable) and lag-1 (realistic) is the alpha
    # decay of the signal. A strategy that only works at lag 0 is fiction.
    bt_lag0 = backtest(best_oos, execution_lag=0)
    print("\nExecution-timing sensitivity:")
    print(f"  Sharpe, lag 0 (untradable): {bt_lag0['strategy_sharpe']:+.4f}")
    print(f"  Sharpe, lag {EXECUTION_LAG_DAYS} (realistic) : {bt['strategy_sharpe']:+.4f}")

    # Cost sensitivity: for marginal daily strategies the difference between
    # 1bp and 3bps of per-side cost is usually the difference between
    # "publishable" and zero. The slope of this curve IS the capacity story.
    print("\nCost sensitivity (per-side cost -> net Sharpe):")
    for c in COST_SENSITIVITY_BPS:
        s = backtest(best_oos, cost_bps=c)["strategy_sharpe"]
        print(f"  {c:>5.1f} bps : {s:+.4f}")

    # Distribution-free interval to complement the parametric PSR/DSR.
    ci_lo, ci_hi = _bootstrap_sharpe_ci(best_returns.values)
    print(f"\nBlock-bootstrap 95% CI, annualized Sharpe: [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    print("  (If this interval contains 0, the walk-forward edge is not")
    print("   statistically distinguishable from no edge.)")

    # --- Selection-free holdout evaluation + OOS feature attribution -------
    holdout_bt: Optional[Dict[str, float]] = None
    perm_table: Optional[pd.DataFrame] = None
    if len(holdout):
        holdout_bt, fitted_final = evaluate_holdout(
            available[best_name], best_name, research, holdout, feature_columns
        )
        perm_table = report_permutation_importance(
            fitted_final,
            holdout[feature_columns],
            holdout[TARGET_COLUMN],
            feature_columns,
        )
    else:
        print("\n(No holdout available; permutation importance skipped.)")

    write_run_manifest(ticker, results, best_name, holdout_bt)

    # --- HTML + PDF research report -----------------------------------------
    # Imported lazily so the research pipeline stays runnable without
    # matplotlib, and wrapped so a presentation failure can never invalidate
    # a research run.
    if GENERATE_REPORT:
        try:
            from reporting import generate_reports

            report_dir = generate_reports(
                ticker=ticker,
                results=results,
                best_name=best_name,
                best_oos=best_oos,
                dataset=dataset,
                feature_columns=feature_columns,
                config=current_config(),
                significance={
                    "psr": bt["strategy_psr"],
                    "dsr": dsr,
                    "ci_lo": ci_lo,
                    "ci_hi": ci_hi,
                    "n_trials": len(trial_sharpes),
                },
                holdout_metrics=holdout_bt,
                holdout_period=(
                    (holdout.index.min(), holdout.index.max())
                    if len(holdout) else None
                ),
                perm_importance=perm_table,
            )
            logger.info("Research report written: %s", report_dir / "report.html")
        except Exception as exc:
            logger.warning("Report generation failed (results unaffected): %s", exc)

    print(
        """
============================================================
NOTES ON INTERPRETATION
============================================================
- ROC AUC modestly above 0.50 and a Sharpe that does NOT dominate buy-and-hold
  after costs is the honest, expected outcome — daily direction is near the
  efficient-market noise floor. Treat any large edge with suspicion (likely
  leakage or an over-fit fold).
- SELECTION BIAS: the best model is chosen from several on the SAME OOS folds,
  which inflates its reported score. The fold_auc_std column is your guard —
  prefer a high fold_auc_mean with a SMALL std over a marginally higher mean
  with a std that swamps it. For a deployable estimate, hold out a final,
  never-touched period after model selection.
- Features are stationary by construction (return/ratio/distance forms, not
  price levels) so the trees are not asked to extrapolate beyond training
  support as price drifts.
- The decision threshold is tuned per fold on TRAINING data only (leakage-free);
  it adapts the trading rule to each regime without peeking at the test set.
- Calibrated probabilities matter for the backtest: position sizing / thresholds
  are only meaningful if P(up) is well-calibrated, not just rank-ordered.
- Next steps for a real system: purged K-fold with a longer embargo (Lopez de
  Prado), meta-labeling, ensembling the boosters, richer options data
  (full IV surface, skew, put/call & gamma positioning), volatility-scaled
  position sizing, and walk-forward hyperparameter tuning inside each fold.
============================================================
"""
    )


if __name__ == "__main__":
    main()