#!/usr/bin/env python3
"""Automated research-report generation for the stock_predictor pipeline.

Produces, after every experiment:

  * a self-contained HTML report (all figures embedded as base64 PNG), and
  * a multi-page PDF (matplotlib PdfPages — no external system dependencies),

plus the individual publication-quality figures as PNG files and the model
comparison table as CSV. Everything lands in ``reports/<TICKER>_<timestamp>/``.

Design constraints:

  * READ-ONLY with respect to the research pipeline: this module consumes the
    pipeline's outputs and recomputes presentation-level quantities (curves,
    sweeps) through the pipeline's own pricing functions, so the report can
    never disagree with the console output.
  * NON-FATAL: the pipeline calls this inside try/except; a plotting failure
    must never invalidate a research run.
  * Honest by construction: the executive summary verdict is generated from
    the statistical-significance numbers (DSR, PSR, bootstrap CI, holdout),
    not hand-written optimism.
"""

from __future__ import annotations

import base64
import io
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless backend: reports generate without a display

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

import stock_predictor as sp

# ----------------------------------------------------------------------------
# Style: consistent, restrained, publication-oriented
# ----------------------------------------------------------------------------
plt.rcParams.update(
    {
        "figure.figsize": (9, 5),
        "figure.dpi": 110,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "legend.frameon": False,
    }
)

STRATEGY_COLOR = "#1f77b4"
BENCH_COLOR = "#7f7f7f"
ACCENT_COLOR = "#d62728"


# ----------------------------------------------------------------------------
# Figure builders — each returns a matplotlib Figure
# ----------------------------------------------------------------------------
def fig_equity_curve(best_oos: pd.DataFrame) -> plt.Figure:
    strat_ret, _ = sp._oos_strategy_returns(best_oos)
    bench_ret = best_oos.sort_index()[sp.FWD_RETURN_COLUMN]
    fig, ax = plt.subplots()
    ax.plot(np.exp(strat_ret.cumsum()), color=STRATEGY_COLOR, label="Strategy (net)")
    ax.plot(np.exp(bench_ret.cumsum()), color=BENCH_COLOR, label="Buy & hold")
    ax.axhline(1.0, color="black", lw=0.6)
    ax.set_title("Equity Curve — walk-forward out-of-sample, net of costs")
    ax.set_ylabel("Growth of $1")
    ax.legend()
    return fig


def fig_drawdown(best_oos: pd.DataFrame) -> plt.Figure:
    strat_ret, _ = sp._oos_strategy_returns(best_oos)
    equity = np.exp(strat_ret.cumsum())
    drawdown = equity / equity.cummax() - 1.0
    fig, ax = plt.subplots()
    ax.fill_between(drawdown.index, drawdown.values, 0, color=ACCENT_COLOR, alpha=0.4)
    ax.set_title("Strategy Drawdown")
    ax.set_ylabel("Drawdown")
    return fig


def fig_roc(best_oos: pd.DataFrame) -> plt.Figure:
    fpr, tpr, _ = roc_curve(best_oos["y_true"], best_oos["proba"])
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(fpr, tpr, color=STRATEGY_COLOR, label=f"Model (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color=BENCH_COLOR, label="No skill (AUC = 0.500)")
    ax.set_title("ROC Curve — pooled walk-forward OOS")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend()
    return fig


def fig_precision_recall(best_oos: pd.DataFrame) -> plt.Figure:
    precision, recall, _ = precision_recall_curve(best_oos["y_true"], best_oos["proba"])
    baseline = float(best_oos["y_true"].mean())
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(recall, precision, color=STRATEGY_COLOR, label="Model")
    ax.axhline(baseline, ls="--", color=BENCH_COLOR,
               label=f"No skill (up-rate = {baseline:.3f})")
    ax.set_title("Precision–Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    return fig


def fig_calibration(best_oos: pd.DataFrame) -> plt.Figure:
    frac_pos, mean_pred = calibration_curve(
        best_oos["y_true"], best_oos["proba"], n_bins=10, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], "--", color=BENCH_COLOR, label="Perfect calibration")
    ax.plot(mean_pred, frac_pos, "o-", color=STRATEGY_COLOR, label="Model")
    lo = min(mean_pred.min(), frac_pos.min()) - 0.02
    hi = max(mean_pred.max(), frac_pos.max()) + 0.02
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_title("Calibration (Reliability) Curve")
    ax.set_xlabel("Mean predicted P(up)")
    ax.set_ylabel("Observed up-frequency")
    ax.legend()
    return fig


def fig_confusion(best_oos: pd.DataFrame) -> plt.Figure:
    cm = confusion_matrix(best_oos["y_true"], best_oos["pred"])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), value in np.ndenumerate(cm):
        color = "white" if value > cm.max() / 2 else "black"
        ax.text(j, i, f"{value:,}", ha="center", va="center", color=color)
    ax.set_xticks([0, 1], ["Pred down", "Pred up"])
    ax.set_yticks([0, 1], ["Actual down", "Actual up"])
    ax.set_title("Confusion Matrix (0.5 threshold)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return fig


def fig_probability_distribution(best_oos: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots()
    for label, name, color in ((1, "Up days", STRATEGY_COLOR),
                               (0, "Down days", ACCENT_COLOR)):
        subset = best_oos.loc[best_oos["y_true"] == label, "proba"]
        ax.hist(subset, bins=40, alpha=0.55, label=name, color=color, density=True)
    ax.axvline(0.5, color="black", lw=0.8, ls="--")
    ax.set_title("Predicted-Probability Distribution by Realized Outcome")
    ax.set_xlabel("Predicted P(up)")
    ax.set_ylabel("Density")
    ax.legend()
    return fig


def fig_rolling_sharpe(best_oos: pd.DataFrame, window: int = 126) -> plt.Figure:
    strat_ret, _ = sp._oos_strategy_returns(best_oos)
    rolling = (
        strat_ret.rolling(window).mean()
        / strat_ret.rolling(window).std()
        * np.sqrt(sp.TRADING_DAYS)
    )
    fig, ax = plt.subplots()
    ax.plot(rolling, color=STRATEGY_COLOR)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_title(f"Rolling {window}-Day Annualized Sharpe (net)")
    ax.set_ylabel("Sharpe")
    return fig


def fig_cost_sensitivity(best_oos: pd.DataFrame) -> plt.Figure:
    costs = list(sp.COST_SENSITIVITY_BPS)
    sharpes = [sp.backtest(best_oos, cost_bps=c)["strategy_sharpe"] for c in costs]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(costs, sharpes, "o-", color=STRATEGY_COLOR)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_title("Transaction-Cost Sensitivity")
    ax.set_xlabel("Per-side cost (bps)")
    ax.set_ylabel("Net annualized Sharpe")
    return fig


def fig_permutation_importance(perm: pd.DataFrame) -> plt.Figure:
    ordered = perm.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(ordered) + 1.5))
    ax.barh(ordered.index, ordered["importance_mean"],
            xerr=ordered["importance_std"], color=STRATEGY_COLOR, alpha=0.85)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_title("Permutation Importance — holdout AUC drop (mean ± std)")
    ax.set_xlabel("AUC degradation when feature is shuffled")
    return fig


def fig_correlation_heatmap(
    dataset: pd.DataFrame, feature_columns: List[str]
) -> plt.Figure:
    corr = dataset[feature_columns].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.set_title("Feature Correlation Matrix")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Report assembly
# ----------------------------------------------------------------------------
def _png_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _verdict(significance: Dict[str, float],
             holdout: Optional[Dict[str, float]]) -> Tuple[str, str]:
    """Auto-generated executive verdict, driven by the numbers only.

    The bar: DSR >= 0.95 (edge survives its own selection process), a
    bootstrap CI excluding zero, and non-negative holdout performance. This
    prevents the report from ever narrating optimism its statistics don't
    support.
    """
    dsr = significance.get("dsr", float("nan"))
    ci_lo = significance.get("ci_lo", float("nan"))
    holdout_sharpe = holdout.get("strategy_sharpe", float("nan")) if holdout else float("nan")

    significant = (
        np.isfinite(dsr) and dsr >= 0.95
        and np.isfinite(ci_lo) and ci_lo > 0
        and np.isfinite(holdout_sharpe) and holdout_sharpe > 0
    )
    if significant:
        return (
            "POTENTIAL EDGE — SUBJECT TO FURTHER VALIDATION",
            "The selected model clears the deflated-Sharpe bar, the bootstrap "
            "confidence interval excludes zero, and the selection-free holdout "
            "is positive. Treat with continued suspicion: extend the holdout, "
            "test related instruments, and re-verify on new data before any "
            "capital decision.",
        )
    return (
        "NO STATISTICALLY SIGNIFICANT EDGE",
        "After execution lag, transaction costs, selection-bias deflation and "
        "a selection-free holdout, the measured performance is not "
        "distinguishable from zero. This is the expected result for daily "
        "direction prediction of a liquid instrument, and the pipeline is "
        "reporting it honestly. The value of this experiment is the validated "
        "process; the next unit of progress must come from better data or a "
        "reformulated research question, not more models.",
    )


def _metrics_rows(metrics: Dict[str, float], spec: List[Tuple[str, str, str]]) -> str:
    rows = []
    for key, label, fmt in spec:
        value = metrics.get(key, float("nan"))
        try:
            text = format(value, fmt)
        except (TypeError, ValueError):
            text = str(value)
        rows.append(f"<tr><td>{label}</td><td class='num'>{text}</td></tr>")
    return "\n".join(rows)


def generate_reports(
    ticker: str,
    results: Dict[str, Dict[str, float]],
    best_name: str,
    best_oos: pd.DataFrame,
    dataset: pd.DataFrame,
    feature_columns: List[str],
    config: Dict[str, object],
    significance: Dict[str, float],
    holdout_metrics: Optional[Dict[str, float]] = None,
    holdout_period: Optional[Tuple[pd.Timestamp, pd.Timestamp]] = None,
    perm_importance: Optional[pd.DataFrame] = None,
    out_root: Optional[Path] = None,
) -> Path:
    """Build the full report bundle. Returns the output directory.

    ``out_root`` overrides the default ``reports/`` directory (used by tests).
    """
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = Path(out_root) if out_root else Path(__file__).resolve().parent / "reports"
    out_dir = base / f"{ticker}_{stamp}"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    best_oos = best_oos.sort_index()
    bt = sp.backtest(best_oos)
    cls = sp.classification_metrics(best_oos)

    # --- Figures -------------------------------------------------------------
    figures: List[Tuple[str, plt.Figure]] = [
        ("equity_curve", fig_equity_curve(best_oos)),
        ("drawdown", fig_drawdown(best_oos)),
        ("rolling_sharpe", fig_rolling_sharpe(best_oos)),
        ("cost_sensitivity", fig_cost_sensitivity(best_oos)),
        ("roc_curve", fig_roc(best_oos)),
        ("precision_recall", fig_precision_recall(best_oos)),
        ("calibration", fig_calibration(best_oos)),
        ("confusion_matrix", fig_confusion(best_oos)),
        ("probability_distribution", fig_probability_distribution(best_oos)),
        ("correlation_heatmap", fig_correlation_heatmap(dataset, feature_columns)),
    ]
    if perm_importance is not None and len(perm_importance):
        figures.append(("permutation_importance",
                        fig_permutation_importance(perm_importance)))

    encoded: Dict[str, str] = {}
    for name, fig in figures:
        fig.savefig(fig_dir / f"{name}.png", bbox_inches="tight")
        encoded[name] = _png_base64(fig)

    # --- Comparison table ------------------------------------------------------
    table_cols = [
        "accuracy", "roc_auc", "fold_auc_mean", "fold_auc_std", "brier",
        "strategy_sharpe", "strategy_sharpe_se", "strategy_psr",
        "strategy_ann_return", "strategy_max_drawdown",
    ]
    comparison = (
        pd.DataFrame(results).T
        .reindex(columns=table_cols)
        .sort_values("fold_auc_mean", ascending=False)
    )
    comparison.to_csv(out_dir / "model_comparison.csv")

    verdict_title, verdict_text = _verdict(significance, holdout_metrics)

    # --- HTML ------------------------------------------------------------------
    fin_spec = [
        ("strategy_sharpe", "Sharpe ratio (net, annualized)", "+.4f"),
        ("strategy_sharpe_se", "Sharpe standard error (Lo 2002)", ".4f"),
        ("strategy_psr", "Probabilistic Sharpe Ratio P(SR&gt;0)", ".4f"),
        ("strategy_sortino", "Sortino ratio", "+.4f"),
        ("strategy_calmar", "Calmar ratio", "+.4f"),
        ("strategy_ann_return", "Annualized return", "+.4%"),
        ("strategy_ann_vol", "Annualized volatility", ".4%"),
        ("strategy_max_drawdown", "Maximum drawdown", ".4%"),
        ("hit_rate", "Hit rate (executed positions)", ".4f"),
        ("avg_turnover", "Average daily turnover", ".4f"),
        ("avg_exposure", "Average gross exposure", ".4f"),
        ("ret_skew", "Return skewness", "+.3f"),
        ("ret_kurtosis", "Return excess kurtosis", "+.3f"),
        ("buy_hold_sharpe", "Buy &amp; hold Sharpe", "+.4f"),
        ("buy_hold_max_drawdown", "Buy &amp; hold max drawdown", ".4%"),
    ]
    cls_spec = [
        ("accuracy", "Accuracy", ".4f"),
        ("precision", "Precision", ".4f"),
        ("recall", "Recall", ".4f"),
        ("f1", "F1 score", ".4f"),
        ("roc_auc", "ROC AUC (pooled OOS)", ".4f"),
        ("brier", "Brier score", ".4f"),
    ]
    sig_spec = [
        ("psr", "Probabilistic Sharpe Ratio, P(SR &gt; 0)", ".4f"),
        ("dsr", "Deflated Sharpe Ratio (best-of-N corrected)", ".4f"),
        ("ci_lo", "Bootstrap 95% CI, lower (annualized SR)", "+.4f"),
        ("ci_hi", "Bootstrap 95% CI, upper (annualized SR)", "+.4f"),
        ("n_trials", "Model trials in selection", ".0f"),
    ]

    holdout_html = "<p>No holdout evaluated (insufficient history).</p>"
    if holdout_metrics:
        period = ""
        if holdout_period:
            period = (f"<tr><td>Period</td><td class='num'>"
                      f"{holdout_period[0].date()} &rarr; {holdout_period[1].date()}"
                      f"</td></tr>")
        hold_spec = [
            ("strategy_sharpe", "Sharpe (net, lagged)", "+.4f"),
            ("strategy_psr", "PSR P(SR &gt; 0)", ".4f"),
            ("strategy_cum_return", "Cumulative return", "+.4%"),
            ("buy_hold_cum_return", "Buy &amp; hold cumulative return", "+.4%"),
            ("strategy_max_drawdown", "Maximum drawdown", ".4%"),
            ("n_days", "Days", ".0f"),
        ]
        holdout_html = (
            "<table>" + period + _metrics_rows(holdout_metrics, hold_spec) + "</table>"
            "<p class='note'>The holdout was never used for validation, threshold "
            "tuning or model selection — it is the least-biased estimate in this "
            "report and overrides the (selection-inflated) comparison table.</p>"
        )

    config_rows = "\n".join(
        f"<tr><td>{key}</td><td class='num'>{value}</td></tr>"
        for key, value in config.items()
    )

    def img(name: str, caption: str) -> str:
        if name not in encoded:
            return ""
        return (f"<figure><img src='data:image/png;base64,{encoded[name]}' "
                f"alt='{caption}'/><figcaption>{caption}</figcaption></figure>")

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Research Report — {ticker} — {stamp}</title>
<style>
  body {{ font-family: Georgia, 'Times New Roman', serif; max-width: 960px;
         margin: 2em auto; padding: 0 1em; color: #1a1a1a; line-height: 1.55; }}
  h1, h2 {{ font-family: Helvetica, Arial, sans-serif; }}
  h1 {{ border-bottom: 3px solid #1f77b4; padding-bottom: 0.3em; }}
  h2 {{ border-bottom: 1px solid #ccc; padding-bottom: 0.2em; margin-top: 2em; }}
  table {{ border-collapse: collapse; margin: 1em 0; width: 100%; }}
  th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left;
            font-size: 0.92em; }}
  th {{ background: #f0f4f8; font-family: Helvetica, Arial, sans-serif; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  figure {{ margin: 1.5em 0; text-align: center; }}
  img {{ max-width: 100%; border: 1px solid #eee; }}
  figcaption {{ font-size: 0.85em; color: #555; margin-top: 0.4em; }}
  .verdict {{ background: #f8f4ec; border-left: 5px solid #d62728;
             padding: 0.8em 1.2em; margin: 1.5em 0; }}
  .note {{ font-size: 0.88em; color: #555; }}
</style></head><body>

<h1>Quantitative Research Report</h1>
<p><strong>{ticker}</strong> — next-day directional prediction, walk-forward research pipeline<br>
Generated {datetime.now().strftime("%Y-%m-%d %H:%M")} | Selected model: <strong>{best_name}</strong></p>

<h2>1. Executive Summary</h2>
<div class="verdict"><strong>{verdict_title}</strong><p>{verdict_text}</p></div>

<h2>2. Dataset</h2>
<table>
<tr><td>Ticker</td><td class="num">{ticker}</td></tr>
<tr><td>Date range</td><td class="num">{dataset.index.min().date()} &rarr; {dataset.index.max().date()}</td></tr>
<tr><td>Observations (after feature warm-up)</td><td class="num">{len(dataset):,}</td></tr>
<tr><td>Features</td><td class="num">{len(feature_columns)}</td></tr>
<tr><td>Feature list</td><td class="num">{", ".join(feature_columns)}</td></tr>
<tr><td>Models evaluated</td><td class="num">{", ".join(results)}</td></tr>
</table>

<h2>3. Model Comparison (walk-forward out-of-sample)</h2>
{comparison.to_html(float_format=lambda v: f"{v:0.4f}", classes="comparison")}
<p class="note">Ranked by cross-fold mean AUC. These numbers include selection
bias (best-of-N on shared folds); see the holdout section for the corrected view.</p>

<h2>4. Selected Model — Classification Metrics</h2>
<table>{_metrics_rows(cls, cls_spec)}</table>

<h2>5. Selected Model — Financial Metrics (net of costs, {config.get("execution_lag_days", 1)}-day execution lag)</h2>
<table>{_metrics_rows(bt, fin_spec)}</table>

<h2>6. Statistical Significance</h2>
<table>{_metrics_rows(significance, sig_spec)}</table>
<p class="note">DSR &ge; 0.95 is the conventional bar for an edge that survives
its own selection process (Bailey &amp; L&oacute;pez de Prado 2014). A bootstrap CI
containing zero means the walk-forward Sharpe is indistinguishable from no edge.</p>

<h2>7. Final Holdout (selection-free)</h2>
{holdout_html}

<h2>8. Performance Charts</h2>
{img("equity_curve", "Equity curve: strategy (net of costs, lagged execution) vs buy & hold.")}
{img("drawdown", "Strategy drawdown over the walk-forward OOS period.")}
{img("rolling_sharpe", "Rolling 126-day annualized Sharpe: exposes regime dependence a pooled Sharpe hides.")}

<h2>9. Transaction Cost Analysis</h2>
{img("cost_sensitivity", "Net Sharpe as a function of per-side cost. The slope is the capacity story: a strategy that dies between 1 and 5 bps has no institutional capacity.")}

<h2>10. Classification Diagnostics</h2>
{img("roc_curve", "ROC curve on pooled walk-forward OOS predictions.")}
{img("precision_recall", "Precision-recall against the always-up baseline.")}
{img("calibration", "Reliability curve: threshold rules are only meaningful if P(up) is calibrated, not merely rank-ordered.")}
{img("confusion_matrix", "Confusion matrix at the 0.5 threshold (raw classifier, before the trading rule).")}
{img("probability_distribution", "Predicted-probability distributions by realized outcome; overlapping distributions illustrate the low signal-to-noise regime.")}

<h2>11. Feature Analysis</h2>
{img("correlation_heatmap", "Feature correlation matrix; correlated blocks (SMA family, vol family) explain why impurity importances were replaced with permutation importances.")}
{img("permutation_importance", "Permutation importance on the holdout: AUC degradation when each feature is shuffled. Bars within one std of zero are indistinguishable from noise.")}

<h2>12. Configuration</h2>
<table>{config_rows}</table>

<h2>13. Suggested Next Research Steps</h2>
<ol>
<li><strong>Reformulate the target</strong> — volatility-scaled returns or triple-barrier
labels with meta-labeling (L&oacute;pez de Prado 2018, ch. 3); binary next-day direction on a
liquid instrument is the hardest possible question to answer with public data.</li>
<li><strong>Upgrade the information set</strong> — options surface (implied skew, term
structure beyond VIX3M/VIX), positioning data, intraday microstructure. The methodology
is no longer the binding constraint; the information content of the features is.</li>
<li><strong>Cross-sectional reformulation</strong> — relative direction across a universe
of instruments is statistically easier than absolute direction of one.</li>
<li><strong>Extend the holdout protocol</strong> — schedule periodic re-evaluation on
genuinely new data; DSR-gate any change to features or models.</li>
</ol>

<p class="note">Generated automatically by reporting.py. All statistics computed by the
same pricing functions as the console output; the report cannot disagree with the run.</p>
</body></html>
"""
    (out_dir / "report.html").write_text(html, encoding="utf-8")

    # --- PDF -------------------------------------------------------------------
    pdf_path = out_dir / "report.pdf"
    with PdfPages(pdf_path) as pdf:
        title_fig = plt.figure(figsize=(8.5, 11))
        title_fig.text(0.5, 0.92, "Quantitative Research Report",
                       ha="center", size=20, weight="bold")
        title_fig.text(0.5, 0.87, f"{ticker} — next-day directional prediction",
                       ha="center", size=13)
        title_fig.text(0.5, 0.83,
                       f"Generated {datetime.now():%Y-%m-%d %H:%M}  |  "
                       f"Selected model: {best_name}",
                       ha="center", size=10, color="#555555")
        summary_lines = [
            f"VERDICT: {verdict_title}",
            "",
            f"Data: {dataset.index.min().date()} -> {dataset.index.max().date()}"
            f"  ({len(dataset):,} obs, {len(feature_columns)} features)",
            f"Models evaluated: {', '.join(results)}",
            "",
            f"Walk-forward Sharpe (net): {bt['strategy_sharpe']:+.3f}"
            f"  (SE ~{bt['strategy_sharpe_se']:.2f})",
            f"PSR: {significance.get('psr', float('nan')):.3f}"
            f"   DSR: {significance.get('dsr', float('nan')):.3f}",
            f"Bootstrap 95% CI: [{significance.get('ci_lo', float('nan')):+.3f}, "
            f"{significance.get('ci_hi', float('nan')):+.3f}]",
            f"ROC AUC: {cls['roc_auc']:.4f}   Brier: {cls['brier']:.4f}",
        ]
        if holdout_metrics:
            summary_lines += [
                "",
                f"Holdout Sharpe (selection-free): "
                f"{holdout_metrics['strategy_sharpe']:+.3f}",
                f"Holdout cum. return: {holdout_metrics['strategy_cum_return']:+.2%}"
                f"  vs buy&hold {holdout_metrics['buy_hold_cum_return']:+.2%}",
            ]
        title_fig.text(0.1, 0.72, "\n".join(summary_lines), size=10.5,
                       va="top", family="monospace")
        title_fig.text(0.1, 0.30, verdict_text, size=9.5, va="top", wrap=True)
        pdf.savefig(title_fig)
        plt.close(title_fig)

        for _, fig in figures:
            pdf.savefig(fig, bbox_inches="tight")

    for _, fig in figures:
        plt.close(fig)

    return out_dir
