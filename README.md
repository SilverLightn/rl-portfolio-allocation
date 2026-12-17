# Can an RL allocator beat equal weight?

At 10 bp per dollar traded, the validation-selected policy earned a **0.630** Sharpe ratio versus **0.675** for equal weight on 1,761 held-out trading days. It chose inverse volatility every week of the test. The validation run also selected a zero discount, which helps explain why the learned policy behaved like a fixed rule.

Each week the agent chooses equal weight, inverse volatility, or the four industries with the strongest trailing momentum. Its state uses the sign of the trailing market return, a volatility bucket, and its previous action. The benchmark uses daily value-weighted returns for 12 US industry portfolios from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). Code and write-up prepared with AI assistance.

## Run

```bash
python -m pip install -r requirements.txt
python main.py
python -m unittest -q
```

The script downloads the original archive into `data/`, reads its value-weighted section, and writes the source SHA-256 to `results/run.json`. Use `--data path/to/archive.zip` to rerun against the same source vintage and `--output path/to/results` to keep experiments separate. The table below used the 202610 CRSP vintage.

## Experiment

| Stage | Period | Use |
|---|---|---|
| Train | 1990–2012 | Estimate state transitions and fit the Q function |
| Validate | 2013–2017 | Choose discount and risk penalty at 10 bps |
| Test | 2018–2024 | 1,761 daily observations and 366 weekly decisions |

Signals use returns dated two sessions before the first return in each weekly hold. That leaves a full close-to-close interval between the most recent signal input and the first booked return. Holdings drift with realized returns between rebalances. Transaction costs are proportional to total dollars bought and sold, including the initial investment. All policies use the same simulator and costs.

Fitted Q iteration averages Bellman targets over historical weeks in the same state. The training replay can evaluate all three weight templates for a week because portfolio choices do not affect the observed market returns in this model. The comparison includes the validation winner and the best validation policy restricted to a positive discount. Both are frozen for the test window and for the 0/10/25-bps cost scenarios.

## Test results at 10 bps

| Policy | Annualized return | Sharpe (zero risk-free rate) | Max drawdown | Annual turnover |
|---|---:|---:|---:|---:|
| Equal weight | 11.79% | 0.675 | −36.94% | 0.87× |
| Inverse volatility | 10.34% | 0.630 | −35.38% | 1.60× |
| Top-four momentum | 12.78% | 0.698 | −33.51% | 19.85× |
| Validation-selected Q | 10.34% | 0.630 | −35.38% | 1.60× |
| Best positive-discount Q on validation | 10.41% | 0.633 | −35.38% | 1.78× |

The validation winner chose a zero discount and held the inverse-volatility template on all 1,761 test days. The positive-discount policy used inverse volatility on 1,721 days and equal weight on 40 days. Neither improved on equal weight by test Sharpe. Momentum led at 10 bps and fell to 0.550 Sharpe at 25 bps, below equal weight at 0.669. The annualized mean-return difference between the validation-selected policy and equal weight had a 20-day moving-block bootstrap interval of roughly −3.26 to +0.14 percentage points.

![Growth of one dollar for the holdout policies](results/equity.png)

This is evidence about a small state and action space with one historical holdout. The research portfolios are return series rather than directly tradable assets. The cost model uses a fixed spread-like charge and assumes price-taking execution. It omits market impact, capacity, and financing. The industry returns can be revised by the data publisher.
