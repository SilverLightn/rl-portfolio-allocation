"""Fixed-rule, covariance-shrinkage portfolio benchmark, including trading costs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from allocation import (ACTIONS, backtest, bootstrap_mean_difference, load_returns,
                        prepare_market, statistics)

LOOKBACK = 126
CAP = .25
SHRINKAGE = .5
RISK_AVERSION = 5.
ASSUMED_COST_BPS = 10.


def covariance(history, shrinkage):
    sample = np.cov(history, rowvar=False, ddof=1)
    return (1 - shrinkage) * sample + shrinkage * np.diag(np.diag(sample))


def minimum_variance(cov, previous, cost_bps=0., cap=CAP):
    """Minimize 5-session mean-variance risk plus an L1 trading-cost term.

    The expected return is constant across assets (and cancels under sum(w)=1).
    Auxiliary variables t bound |w - previous|; the problem is convex.
    """
    n = len(previous)
    if n * cap < 1:
        raise ValueError("Infeasible weight cap")
    cost = cost_bps / 10_000
    Q = RISK_AVERSION * 5 * cov
    scale = max(float(np.max(np.diag(Q))), cost, 1e-10)
    Q = Q / scale
    cost = cost / scale
    # t upper bound 1 is sufficient because all holdings and targets are [0,1].
    initial = np.full(n, 1 / n)
    x0 = np.r_[initial, np.abs(initial - previous)]
    unit = np.r_[np.ones(n), np.zeros(n)]
    eye = np.eye(n)
    inequalities = np.vstack([np.c_[-eye, eye], np.c_[eye, eye]])
    rhs = np.r_[-previous, previous]
    result = minimize(
        lambda x: .5 * x[:n] @ Q @ x[:n] + cost * x[n:].sum(),
        x0,
        jac=lambda x: np.r_[Q @ x[:n], np.full(n, cost)],
        bounds=[(0., cap)] * n + [(0., 1.)] * n,
        constraints=[{"type": "eq", "fun": lambda x: unit @ x - 1,
                      "jac": lambda x: unit},
                     {"type": "ineq", "fun": lambda x: inequalities @ x - rhs,
                      "jac": lambda x: inequalities}],
        method="SLSQP",
        options={"ftol": 1e-11, "maxiter": 300},
    )
    if not result.success:
        raise RuntimeError(f"Allocation optimizer failed: {result.message}")
    w = result.x[:n]
    if abs(w.sum() - 1) > 1e-7 or (w < -1e-7).any() or (w > cap + 1e-7).any():
        raise RuntimeError("Optimizer returned infeasible weights")
    return w


def build_targets(market, weeks, shrinkage, cost_bps):
    targets = {}
    previous = np.zeros(market.returns.shape[1])
    values = market.returns.to_numpy()
    for week in weeks:
        end = market.starts[week] - 1
        # The last included return is at start-2, exactly like original signals.
        history = values[end - LOOKBACK:end]
        if len(history) != LOOKBACK:
            raise ValueError("Insufficient covariance history")
        w = minimum_variance(covariance(history, shrinkage), previous, cost_bps)
        targets[int(week)] = w
        previous = w * market.gross[week]
        previous /= previous.sum()
    return targets


def evaluate_targets(market, weeks, targets, cost_bps):
    dates, returns, volume = [], [], []
    weights = np.zeros(market.returns.shape[1])
    values = market.returns.to_numpy()
    for week in weeks:
        target = targets[int(week)].copy()
        traded = abs(target - weights).sum()
        multiplier = 1 - cost_bps * traded / 10_000
        weights = target
        for day in range(market.starts[week], market.stops[week]):
            growth = 1 + np.dot(weights, values[day])
            weights *= (1 + values[day]) / growth
            returns.append(multiplier * growth - 1)
            volume.append(traded if day == market.starts[week] else 0)
            dates.append(market.returns.index[day])
            multiplier = 1.
    return pd.DataFrame({"net_return": returns, "turnover": volume},
                        index=pd.DatetimeIndex(dates, name="date"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/industry_daily.zip"))
    parser.add_argument("--output", type=Path, default=Path("results/robust"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    returns, digest = load_returns(args.data, end_date="2026-09-30")
    market = prepare_market(returns)
    rows, intervals, windows = [], [], []
    for period, first, last in [
        ("prior_holdout", "2018-01-01", "2024-12-31"),
        ("extension", "2025-01-01", "2026-09-30"),
    ]:
        weeks = market.weeks(first, last)
        targets = {
            "sample_minvar": build_targets(market, weeks, 0., 0.),
            "shrinkage_minvar": build_targets(market, weeks, SHRINKAGE, 0.),
            "cost_aware_shrinkage": build_targets(market, weeks, SHRINKAGE, ASSUMED_COST_BPS),
        }
        windows.append({"period": period, "first": str(returns.index[market.starts[weeks[0]]].date()),
                        "last": str(returns.index[market.stops[weeks[-1]]-1].date()),
                        "weeks": len(weeks)})
        for cost in (0, 10, 25):
            runs = {name: backtest(market, weeks, cost, lambda week, prev, i=i: i)
                    for i, name in enumerate(ACTIONS)}
            runs.update({name: evaluate_targets(market, weeks, weights, cost)
                         for name, weights in targets.items()})
            for name, run in runs.items():
                rows.append({"period": period, "policy": name, "cost_bps": cost,
                             "days": len(run), **statistics(run)})
            if cost == 10:
                for name in targets:
                    lo, hi = bootstrap_mean_difference(runs[name].net_return,
                                                       runs["equal_weight"].net_return)
                    intervals.append({"period": period, "policy": name,
                                      "annualized_mean_return_diff_lo": float(lo),
                                      "annualized_mean_return_diff_hi": float(hi)})
    report = pd.DataFrame(rows)
    report.to_csv(args.output / "metrics.csv", index=False, float_format="%.8f")
    pd.DataFrame(intervals).to_csv(args.output / "intervals.csv", index=False, float_format="%.8f")
    meta = {"data_sha256": digest, "windows": windows, "lookback": LOOKBACK,
            "cap": CAP, "shrinkage_to_diagonal": SHRINKAGE, "risk_aversion": RISK_AVERSION,
            "assumed_cost_bps": ASSUMED_COST_BPS, "execution_lag": 2,
            "note": "fixed parameters, retrospective extension; no claim of prospective holdout"}
    (args.output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(report.query("cost_bps == 10").to_string(index=False))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
