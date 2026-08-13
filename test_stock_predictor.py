#!/usr/bin/env python3
"""Unit tests for the statistically-critical parts of stock_predictor.py.

In quantitative research code, bugs rarely crash — they silently IMPROVE the
reported metrics (an off-by-one in the target shift or a sign error in costs
manufactures alpha). These tests pin down the properties the pipeline's
validity rests on:

  * cost / turnover arithmetic
  * position mapping and execution-lag mechanics
  * target alignment (t vs t+1)
  * feature CAUSALITY: every feature at time t must be invariant to deleting
    all data after t — the single property whose violation is look-ahead bias
  * data-validation gate behaviour
  * sanity of the statistical-inference helpers (PSR, bootstrap CI)

All tests are offline (synthetic data, no network). Run with:

    python -m unittest -v test_stock_predictor
"""

import unittest

import numpy as np
import pandas as pd

import stock_predictor as sp


def synthetic_ohlcv(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Deterministic synthetic daily OHLCV frame shaped like yfinance output."""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0003, 0.01, n)
    close = 100.0 * np.exp(np.cumsum(ret))
    open_ = close * (1.0 + rng.normal(0.0, 0.002, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.002, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.002, n)))
    volume = rng.integers(1_000_000, 5_000_000, n).astype(float)
    idx = pd.bdate_range("2015-01-02", periods=n)
    return pd.DataFrame(
        {"price": close, "Open": open_, "High": high, "Low": low, "Volume": volume},
        index=idx,
    )


class TestStrategyArithmetic(unittest.TestCase):
    def test_costs_charged_on_turnover_including_entry(self):
        position = np.array([1.0, 1.0, -1.0])
        fwd = np.array([0.01, 0.02, 0.03])
        # 100 bps per side: turnover = [1, 0, 2] -> cost = [0.01, 0.0, 0.02]
        net = sp._strategy_returns(position, fwd, cost_bps=100.0)
        np.testing.assert_allclose(net, [0.0, 0.02, -0.05])

    def test_zero_cost_is_position_times_return(self):
        position = np.array([1.0, -1.0])
        fwd = np.array([0.01, 0.01])
        np.testing.assert_allclose(
            sp._strategy_returns(position, fwd, cost_bps=0.0), [0.01, -0.01]
        )

    def test_positions_scalar_threshold(self):
        proba = np.array([0.6, 0.4])
        np.testing.assert_allclose(
            sp._positions_from_proba(proba, 0.5, long_short=True), [1.0, -1.0]
        )
        np.testing.assert_allclose(
            sp._positions_from_proba(proba, 0.5, long_short=False), [1.0, 0.0]
        )

    def test_positions_per_row_threshold(self):
        proba = np.array([0.6, 0.4])
        thr = np.array([0.7, 0.3])
        np.testing.assert_allclose(
            sp._positions_from_proba(proba, thr, long_short=True), [-1.0, 1.0]
        )

    def test_execution_lag_shifts_and_pads_flat(self):
        position = np.array([1.0, -1.0, 1.0])
        np.testing.assert_allclose(
            sp._apply_execution_lag(position, 1), [0.0, 1.0, -1.0]
        )
        # lag 0 is the identity
        np.testing.assert_allclose(sp._apply_execution_lag(position, 0), position)

    def test_optimized_threshold_stays_in_grid(self):
        rng = np.random.default_rng(1)
        proba = rng.uniform(0.3, 0.7, 300)
        fwd = rng.normal(0.0, 0.01, 300)
        thr = sp._optimize_threshold(proba, fwd, long_short=True, cost_bps=1.0)
        self.assertTrue(
            thr == 0.5 or (sp.THRESHOLD_GRID.min() <= thr <= sp.THRESHOLD_GRID.max())
        )


class TestTargetAndFeatures(unittest.TestCase):
    def test_target_references_next_day(self):
        df = synthetic_ohlcv()
        dataset, _ = sp.build_features(df)
        price = df["price"]
        for date in dataset.index[:-1][::50]:
            pos = df.index.get_loc(date)
            expected = int(price.iloc[pos + 1] > price.iloc[pos])
            self.assertEqual(dataset.loc[date, sp.TARGET_COLUMN], expected)
            self.assertAlmostEqual(
                dataset.loc[date, sp.FWD_RETURN_COLUMN],
                np.log(price.iloc[pos + 1] / price.iloc[pos]),
            )

    def test_last_day_has_no_label_and_is_dropped(self):
        df = synthetic_ohlcv()
        dataset, _ = sp.build_features(df)
        self.assertNotIn(df.index[-1], dataset.index)

    def test_features_are_causal(self):
        """THE leakage test: feature values at t must not change when all data
        after t is deleted. Any failure here is look-ahead bias.

        Both windows are long enough that every feature (vol_regime has a
        272-day warm-up) survives the 50% coverage gate, so the column lists
        are comparable.
        """
        df = synthetic_ohlcv(n=900)
        full, cols_full = sp.build_features(df)
        trunc, cols_trunc = sp.build_features(df.iloc[:700])
        self.assertEqual(cols_full, cols_trunc)
        common = trunc.index.intersection(full.index)
        self.assertGreater(len(common), 50)
        for col in cols_full:
            np.testing.assert_allclose(
                trunc.loc[common, col].values,
                full.loc[common, col].values,
                err_msg=f"Feature '{col}' changed when future data was removed "
                        "-> look-ahead bias.",
            )

    def test_rsi_bounds_and_all_gain_limit(self):
        rising = pd.Series(np.linspace(100, 200, 60))
        rsi = sp._rsi(rising).dropna()
        self.assertTrue(((rsi >= 0) & (rsi <= 100)).all())
        self.assertAlmostEqual(rsi.iloc[-1], 100.0)


class TestDataValidation(unittest.TestCase):
    def test_duplicates_and_nonpositive_prices_removed(self):
        idx = pd.to_datetime(
            ["2020-01-02", "2020-01-03", "2020-01-03", "2020-01-06"]
        )
        df = pd.DataFrame({"price": [100.0, 101.0, 102.0, -5.0]}, index=idx)
        clean = sp.validate_price_data(df, "TEST")
        self.assertFalse(clean.index.has_duplicates)
        self.assertTrue((clean["price"] > 0).all())
        # duplicate keeps the LAST print of the day
        self.assertEqual(clean.loc[pd.Timestamp("2020-01-03"), "price"], 102.0)


class TestInference(unittest.TestCase):
    def test_psr_is_probability_and_centered_for_zero_edge(self):
        rng = np.random.default_rng(2)
        r = rng.normal(0.0, 0.01, 1000)
        psr = sp._psr_value(r)
        self.assertTrue(0.0 <= psr <= 1.0)
        self.assertTrue(0.05 < psr < 0.95)  # no edge -> not confidently positive

    def test_psr_detects_strong_edge(self):
        rng = np.random.default_rng(3)
        r = rng.normal(0.002, 0.01, 1000)  # daily Sharpe 0.2: enormous
        self.assertGreater(sp._psr_value(r), 0.99)

    def test_bootstrap_ci_is_ordered_and_finite(self):
        rng = np.random.default_rng(4)
        r = rng.normal(0.0005, 0.01, 500)
        lo, hi = sp._bootstrap_sharpe_ci(r)
        self.assertTrue(np.isfinite(lo) and np.isfinite(hi))
        self.assertLessEqual(lo, hi)

    def test_dsr_needs_multiple_trials(self):
        rng = np.random.default_rng(5)
        r = rng.normal(0.0005, 0.01, 500)
        self.assertTrue(np.isnan(sp._deflated_sharpe_ratio(r, [0.01])))
        dsr = sp._deflated_sharpe_ratio(r, [0.01, 0.02, -0.01])
        self.assertTrue(np.isnan(dsr) or 0.0 <= dsr <= 1.0)


class TestBacktestMechanics(unittest.TestCase):
    def _oos_frame(self, proba, fwd, threshold=0.5):
        idx = pd.bdate_range("2021-01-04", periods=len(proba))
        return pd.DataFrame(
            {
                "y_true": (np.asarray(fwd) > 0).astype(int),
                "proba": proba,
                "pred": (np.asarray(proba) >= 0.5).astype(int),
                "threshold": threshold,
                sp.FWD_RETURN_COLUMN: fwd,
            },
            index=idx,
        )

    def test_lagged_position_earns_next_rows_return(self):
        # Signal says long on day 0 only; with lag 1 the position exists on
        # day 1 and earns day 1's forward return (no vol column -> no scaling).
        oos = self._oos_frame([0.9, 0.1, 0.1], [0.05, 0.02, -0.01])
        ret, position = sp._oos_strategy_returns(
            oos, cost_bps=0.0, long_short=False, execution_lag=1
        )
        np.testing.assert_allclose(position, [0.0, 1.0, 0.0])
        np.testing.assert_allclose(ret.values, [0.0, 0.02, 0.0])

    def test_backtest_returns_expected_keys(self):
        rng = np.random.default_rng(6)
        oos = self._oos_frame(
            rng.uniform(0.3, 0.7, 300), rng.normal(0.0, 0.01, 300)
        )
        bt = sp.backtest(oos)
        for key in (
            "strategy_sharpe", "strategy_psr", "strategy_sharpe_se",
            "avg_turnover", "avg_exposure", "hit_rate", "n_days",
        ):
            self.assertIn(key, bt)
        self.assertEqual(bt["n_days"], 300)


class TestReporting(unittest.TestCase):
    def test_report_generation_smoke(self):
        """End-to-end report build on synthetic data: files must exist."""
        import tempfile
        try:
            import reporting
        except Exception:  # pragma: no cover - matplotlib not installed
            self.skipTest("matplotlib/reporting unavailable")

        rng = np.random.default_rng(7)
        n = 300
        idx = pd.bdate_range("2020-01-02", periods=n)
        proba = rng.uniform(0.3, 0.7, n)
        fwd = rng.normal(0.0003, 0.01, n)
        oos = pd.DataFrame(
            {
                "y_true": (fwd > 0).astype(int),
                "proba": proba,
                "pred": (proba >= 0.5).astype(int),
                "threshold": 0.5,
                sp.FWD_RETURN_COLUMN: fwd,
            },
            index=idx,
        )
        dataset, cols = sp.build_features(synthetic_ohlcv(n=600))
        results = {"ModelA": {**sp.backtest(oos), **sp.classification_metrics(oos)}}

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = reporting.generate_reports(
                ticker="TEST",
                results=results,
                best_name="ModelA",
                best_oos=oos,
                dataset=dataset,
                feature_columns=cols,
                config={"execution_lag_days": 1},
                significance={"psr": 0.5, "dsr": 0.4, "ci_lo": -1.0,
                              "ci_hi": 1.0, "n_trials": 1},
                out_root=tmp,
            )
            self.assertTrue((out_dir / "report.html").exists())
            self.assertTrue((out_dir / "report.pdf").exists())
            self.assertTrue((out_dir / "model_comparison.csv").exists())
            self.assertTrue(any((out_dir / "figures").glob("*.png")))


if __name__ == "__main__":
    unittest.main()
