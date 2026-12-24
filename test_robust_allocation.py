import unittest

import numpy as np
import pandas as pd

from allocation import backtest, prepare_market
from robust_allocation import build_targets, evaluate_targets, minimum_variance


class RobustAllocationTests(unittest.TestCase):
    def test_equal_variances_choose_uniform(self):
        w = minimum_variance(np.eye(12) * .001, np.zeros(12))
        np.testing.assert_allclose(w, np.full(12, 1/12), atol=1e-7)

    def test_cost_discourages_reallocation(self):
        previous = np.full(12, 1/12)
        cov = np.diag(np.linspace(.00001, .001, 12))
        cheap = minimum_variance(cov, previous, 0)
        costly = minimum_variance(cov, previous, 25)
        self.assertLess(np.abs(costly - previous).sum(), np.abs(cheap - previous).sum())
        self.assertAlmostEqual(costly.sum(), 1)
        self.assertLessEqual(costly.max(), .25 + 1e-8)

    def test_future_returns_do_not_change_first_target(self):
        rng = np.random.default_rng(42)
        returns = pd.DataFrame(rng.normal(0, .01, (300, 12)),
                               index=pd.bdate_range("2000-01-03", periods=300))
        market = prepare_market(returns)
        week = 25
        changed = returns.copy()
        changed.iloc[market.starts[week]-1:] += .2
        w = build_targets(market, [week], .5, 10)[week]
        later = build_targets(prepare_market(changed), [week], .5, 10)[week]
        np.testing.assert_allclose(w, later)

    def test_simulator_matches_original(self):
        rng = np.random.default_rng(0)
        market = prepare_market(pd.DataFrame(rng.normal(0, .01, (300, 12)),
                                index=pd.bdate_range("2000-01-03", periods=300)))
        weeks = np.arange(10, 20)
        targets = {int(w): market.weights[w, 1] for w in weeks}
        original = backtest(market, weeks, 10, lambda week, prev: 1)
        actual = evaluate_targets(market, weeks, targets, 10)
        np.testing.assert_allclose(original.net_return, actual.net_return)
        np.testing.assert_allclose(original.turnover, actual.turnover)


if __name__ == "__main__":
    unittest.main()
