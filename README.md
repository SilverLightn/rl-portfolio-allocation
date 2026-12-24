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

## Does cost-aware covariance shrinkage improve the risk/turnover trade-off?

A separate December 2026 experiment compares capped long-only minimum-variance portfolios to the original fixed rules. It uses 126 available daily returns, lagged two sessions, and a 25% per-industry cap. Three versions use the sample covariance, 50% shrinkage toward its diagonal, and shrinkage plus an explicit proportional trading-cost penalty. The last optimizes five-session quadratic risk (risk aversion 5) plus 10 bps per dollar traded against the drifted portfolio. These fixed design parameters were not selected on either evaluation window. The optimizer is convex and checked for feasibility.

```bash
python robust_allocation.py
python -m unittest -q
```

All policies are evaluated with identical execution lag and daily compounded P&L, at 0, 10 and 25 bps. The cost-aware policy's assumed cost stays 10 bps in every scenario. The comparison uses weekly groups wholly within each window, excluding the week that crosses the year boundary between 2024 and 2025; the last partial group ends on September 30, 2026. Each window begins with cash independently. The 2025–September 2026 extension is retrospective, not a prospective test.

### Net results at 10 bps

| Policy | 2018–24 Sharpe | 2025–Sep26 Sharpe | 2025–Sep26 max DD | 2025–Sep26 annual turnover |
|---|---:|---:|---:|---:|
| Equal weight | .684 | .777 | −16.35% | 1.45× |
| Inverse volatility | .638 | .706 | −14.86% | 2.26× |
| Top-four momentum | .717 | .467 | −18.64% | 22.27× |
| Sample minimum variance | .505 | .542 | −12.69% | 5.83× |
| Shrunk minimum variance | .564 | .517 | −12.56% | 4.02× |
| Cost-aware shrinkage | .538 | .729 | −11.71% | .60× |

On 435 extension days, the cost-aware optimizer had lower drawdown and substantially lower turnover than the unpenalized sample-covariance optimizer, but equal weight still had the highest Sharpe. The historical comparison on 1,759 days likewise favored simpler rules by Sharpe. A lower drawdown is not evidence of superior risk-adjusted return. The [full sensitivity table](results/robust/metrics.csv), [paired block-bootstrap annualized mean-return intervals](results/robust/intervals.csv), and [source hash and settings](results/robust/run.json) are committed for reproducibility. These research industry portfolios remain non-tradable series with an assumed spread-like cost; current-vintage returns may be revised.
