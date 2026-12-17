import argparse
import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from allocation import (
    ACTIONS, backtest, bootstrap_mean_difference, fit_q, load_returns,
    prepare_market, regime, statistics,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate weekly allocation policies")
    parser.add_argument("--data", type=Path, default=Path("data/industry_daily.zip"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    returns, digest = load_returns(args.data)
    market = prepare_market(returns)
    train = market.weeks("1990-01-01", "2012-12-31")
    validation = market.weeks("2013-01-01", "2017-12-31")
    test = market.weeks("2018-01-01", "2024-12-31")
    cutoff = float(np.median(market.features[train, 1]))
    states = regime(market.features, cutoff)
    # A Q update includes the following market state. Keep it in training.
    transitions = train[:-1]
    base_cost = 10

    def make_policy(table):
        def choose(week, previous):
            return np.argmax(table[states[week], previous])
        return choose

    tuning, policies = [], []
    for gamma, penalty in product((0., 0.5, 0.9), (0., 2., 8.)):
        table = fit_q(market, transitions, states, base_cost, gamma, penalty)
        policy = make_policy(table)
        score = statistics(backtest(market, validation, base_cost, policy))
        tuning.append({"gamma": gamma, "risk_penalty": penalty, **score})
        policies.append(policy)
    selected = int(np.argmax([row["sharpe_rf_0"] for row in tuning]))
    rl_policy = policies[selected]
    sequential = max((i for i, row in enumerate(tuning) if row["gamma"] > 0),
                     key=lambda i: tuning[i]["sharpe_rf_0"])
    sequential_policy = policies[sequential]

    comparison = []
    evaluated = {}
    for cost in (0, 10, 25):
        fixed = {name: backtest(market, test, cost, lambda week, prev, i=i: i)
                 for i, name in enumerate(ACTIONS)}
        fixed["validation_selected_q"] = backtest(market, test, cost, rl_policy)
        fixed["sequential_q"] = backtest(market, test, cost, sequential_policy)
        for name, run in fixed.items():
            comparison.append({"policy": name, "cost_bps": cost, **statistics(run)})
        evaluated[cost] = fixed

    held_out = evaluated[base_cost]
    daily = pd.DataFrame({name: run["net_return"] for name, run in held_out.items()})
    daily.to_csv(args.output / "test_daily_returns.csv", float_format="%.10f")
    pd.DataFrame(tuning).to_csv(args.output / "validation.csv", index=False, float_format="%.8f")
    pd.DataFrame(comparison).to_csv(args.output / "test_metrics.csv", index=False, float_format="%.8f")
    lo, hi = bootstrap_mean_difference(daily["validation_selected_q"], daily["equal_weight"])
    meta = {
        "data_sha256": digest,
        "training_weeks": len(train),
        "validation_weeks": len(validation),
        "test_weeks": len(test),
        "test_first": str(daily.index.min().date()),
        "test_last": str(daily.index.max().date()),
        "test_days": len(daily),
        "selected_gamma": tuning[selected]["gamma"],
        "selected_risk_penalty": tuning[selected]["risk_penalty"],
        "sequential_gamma": tuning[sequential]["gamma"],
        "sequential_risk_penalty": tuning[sequential]["risk_penalty"],
        "base_cost_bps": base_cost,
        "validation_selected_q_annualized_mean_return_difference_vs_equal_weight_ci95": [float(lo), float(hi)],
        "test_allocation_days": {name: held_out[name]["allocation"].value_counts().to_dict()
                                 for name in ("validation_selected_q", "sequential_q")},
    }
    (args.output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")

    fig, axis = plt.subplots(figsize=(9, 4))
    (1 + daily).cumprod().plot(ax=axis, linewidth=1.5)
    axis.set(title="Held-out allocation results at 10 bps per dollar traded",
             ylabel="Growth of $1", xlabel="")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output / "equity.png", dpi=150)
    plt.close(fig)
    print(pd.DataFrame(comparison).query("cost_bps == 10").to_string(index=False))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
