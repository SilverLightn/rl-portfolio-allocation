import unittest

import numpy as np
import pandas as pd

from allocation import backtest, prepare_market, statistics


class AllocationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2000-01-03", periods=270)
        self.returns = pd.DataFrame(rng.normal(0.0002, 0.01, (len(dates), 12)), index=dates)

    def test_signal_is_known_before_entry(self):
        market = prepare_market(self.returns)
        week = 8
        changed = self.returns.copy()
        changed.iloc[market.starts[week] - 1:] += 0.2
        updated = prepare_market(changed)
        np.testing.assert_array_equal(market.features[week], updated.features[week])
        np.testing.assert_array_equal(market.weights[week], updated.weights[week])

    def test_entry_cost_changes_wealth(self):
        market = prepare_market(self.returns * 0)
        weeks = np.arange(2)
        run = backtest(market, weeks, 10, lambda week, previous: 0)
        self.assertAlmostEqual(run["net_return"].iloc[0], -0.001)
        self.assertAlmostEqual(run["turnover"].sum(), 1.0)
        self.assertAlmostEqual(statistics(run)["max_drawdown"], -0.001)

    def test_wealth_matches_hold_between_rebalances(self):
        market = prepare_market(self.returns)
        weekly = backtest(market, [1], 0, lambda week, previous: 1)
        actual = (1 + weekly["net_return"]).prod()
        expected = np.dot(market.weights[1, 1], market.gross[1])
        self.assertAlmostEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
