from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


DATA_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/12_Industry_Portfolios_daily_CSV.zip"
ACTIONS = ("equal_weight", "inverse_volatility", "momentum_top_four")


@dataclass
class Market:
    returns: pd.DataFrame
    starts: np.ndarray
    stops: np.ndarray
    weights: np.ndarray
    features: np.ndarray
    gross: np.ndarray

    def weeks(self, first, last):
        dates = self.returns.index
        return np.flatnonzero(
            (dates[self.starts] >= pd.Timestamp(first))
            & (dates[self.stops - 1] <= pd.Timestamp(last))
        )


def load_returns(path, end_date="2024-12-31"):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DATA_URL, timeout=60) as response:
            data = response.read()
        # Validate before putting a downloaded file into the cache.
        with ZipFile(BytesIO(data)) as archive:
            if archive.testzip() is not None:
                raise ValueError("Invalid daily industry portfolio archive")
        path.write_bytes(data)
    raw = path.read_bytes()
    with ZipFile(BytesIO(raw)) as archive:
        source = archive.read(archive.namelist()[0]).decode("utf-8-sig").replace("\r", "")
    value_weighted = source.split("Average Value Weighted Returns -- Daily", 1)[1]
    value_weighted = value_weighted.strip().split("\n\n", 1)[0]
    rows = value_weighted.splitlines()
    csv_lines = [rows[0], *(line for line in rows[1:] if line.split(",")[0].strip().isdigit())]
    frame = pd.read_csv(StringIO("\n".join(csv_lines)), index_col=0)
    frame.index = pd.to_datetime(frame.index.astype(str), format="%Y%m%d")
    frame.index.name = "date"
    frame.columns = frame.columns.str.strip()
    frame = frame.replace([-99.99, -999], np.nan).astype(float).div(100)
    frame = frame.sort_index().loc["1989-01-01":end_date]
    if frame.shape[1] != 12 or frame.isna().any().any() or frame.index.has_duplicates:
        raise ValueError("Expected 12 complete daily return series")
    return frame, sha256(raw).hexdigest()


def prepare_market(returns):
    # The return on day t starts at the preceding close. The signal uses
    # returns through t-2, so the order can be set before that close.
    known = returns.shift(2)
    momentum = np.log1p(known).rolling(60).sum()
    vol = known.rolling(60).std()
    market_return = known.mean(axis=1)
    trend = np.log1p(market_return).rolling(60).sum()
    market_vol = market_return.rolling(20).std()

    period = returns.index.to_period("W-FRI")
    starts = np.r_[0, np.flatnonzero(period[1:] != period[:-1]) + 1]
    stops = np.r_[starts[1:], len(returns)]
    ready = trend.iloc[starts].notna().to_numpy()
    starts, stops = starts[ready], stops[ready]

    inv_vol = 1 / vol.iloc[starts].clip(lower=1e-8).to_numpy()
    inv_vol /= inv_vol.sum(axis=1, keepdims=True)
    ranks = np.argsort(momentum.iloc[starts].to_numpy(), axis=1, kind="stable")[:, -4:]
    momentum_weights = np.zeros_like(inv_vol)
    np.put_along_axis(momentum_weights, ranks, 0.25, axis=1)
    weights = np.stack(
        [np.full_like(inv_vol, 1 / returns.shape[1]), inv_vol, momentum_weights], axis=1
    )
    features = np.column_stack([trend.iloc[starts], market_vol.iloc[starts]])
    values = returns.to_numpy()
    gross = np.stack([(1 + values[a:b]).prod(axis=0) for a, b in zip(starts, stops)])
    return Market(returns, starts, stops, weights, features, gross)


def regime(features, vol_cutoff):
    return 2 * (features[:, 0] > 0) + (features[:, 1] > vol_cutoff).astype(int)


def transition_rewards(market, weeks, cost_bps, risk_penalty):
    current = market.weights[weeks]
    previous = market.weights[weeks - 1] * market.gross[weeks - 1, None, :]
    previous /= previous.sum(axis=2, keepdims=True)
    turnover = np.abs(current[:, None, :, :] - previous[:, :, None, :]).sum(axis=3)
    end_value = np.einsum("tka,ta->tk", current, market.gross[weeks])
    net = end_value[:, None, :] * (1 - cost_bps / 10_000 * turnover)
    return np.log(net) - risk_penalty * np.square(net - 1)


def fit_q(market, train, market_regime, cost_bps, gamma, risk_penalty, iterations=75):
    """Fit a tabular policy by averaging Bellman targets in historical states."""
    actions = len(ACTIONS)
    rewards = transition_rewards(market, train, cost_bps, risk_penalty)
    states = market_regime[train]
    next_states = market_regime[train + 1]
    q = np.zeros((4, actions, actions))
    for _ in range(iterations):
        expected = q[next_states].max(axis=2)
        targets = rewards + gamma * expected[:, None, :]
        next_q = q.copy()
        for state in range(len(q)):
            selected = states == state
            if selected.any():
                next_q[state] = targets[selected].mean(axis=0)
        if np.max(np.abs(q - next_q)) < 1e-10:
            return next_q
        q = next_q
    return q


def backtest(market, weeks, cost_bps, choose):
    dates, returns, volume, actions = [], [], [], []
    weights = np.zeros(market.returns.shape[1])
    previous_action = 0
    values = market.returns.to_numpy()
    for week in weeks:
        action = int(choose(week, previous_action))
        target = market.weights[week, action].copy()
        traded = np.abs(target - weights).sum()
        multiplier = 1 - cost_bps * traded / 10_000
        weights = target
        for day in range(market.starts[week], market.stops[week]):
            growth = 1 + np.dot(weights, values[day])
            weights *= (1 + values[day]) / growth
            returns.append(multiplier * growth - 1)
            volume.append(traded if day == market.starts[week] else 0)
            dates.append(market.returns.index[day])
            actions.append(ACTIONS[action])
            multiplier = 1
        previous_action = action
    return pd.DataFrame({"net_return": returns, "turnover": volume, "allocation": actions},
                        index=pd.DatetimeIndex(dates, name="date"))


def statistics(backtest_frame):
    net = backtest_frame["net_return"].to_numpy()
    wealth = np.r_[1, np.cumprod(1 + net)]
    years = len(net) / 252
    std = net.std(ddof=1)
    return {
        "annualized_return": wealth[-1] ** (1 / years) - 1,
        "annualized_volatility": std * np.sqrt(252),
        "sharpe_rf_0": net.mean() / std * np.sqrt(252) if std > 0 else np.nan,
        "max_drawdown": (wealth / np.maximum.accumulate(wealth) - 1).min(),
        "annual_turnover": backtest_frame["turnover"].sum() / years,
    }


def bootstrap_mean_difference(candidate, baseline, block_length=20, repetitions=2000):
    difference = (candidate - baseline).to_numpy()
    n = len(difference)
    rng = np.random.default_rng(42)
    starts = rng.integers(0, n - block_length + 1,
                          size=(repetitions, int(np.ceil(n / block_length))))
    samples = (starts[:, :, None] + np.arange(block_length)).reshape(repetitions, -1)[:, :n]
    return np.quantile(252 * difference[samples].mean(axis=1), [0.025, 0.975])
