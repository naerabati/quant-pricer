"""
Backtests a simple moving-average crossover strategy against a price series.

The bundled dataset (data/sample_prices.csv) is SYNTHETIC: a geometric
Brownian motion path generated with a fixed seed, not real market data. It
exists so the backtest is reproducible and dependency-free (no external
market-data API). Swap in a real OHLC CSV with a `close` column to backtest
against actual history.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_prices.csv"


@dataclass
class BacktestResult:
    total_return_pct: float
    buy_hold_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    num_trades: int


def generate_synthetic_prices(
    num_days: int = 756, s0: float = 100.0, mu: float = 0.08, sigma: float = 0.25, seed: int = 42
) -> pd.DataFrame:
    """756 trading days ~= 3 years. GBM with daily steps."""
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    z = rng.standard_normal(num_days)
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    prices = s0 * np.exp(np.cumsum(log_returns))
    dates = pd.bdate_range(start="2023-01-02", periods=num_days)
    return pd.DataFrame({"date": dates, "close": prices})


def load_prices() -> pd.DataFrame:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH, parse_dates=["date"])
    return generate_synthetic_prices()


def run_moving_average_backtest(
    prices: pd.DataFrame,
    short_window: int = 10,
    long_window: int = 30,
    initial_capital: float = 10_000.0,
) -> BacktestResult:
    if short_window >= long_window:
        raise ValueError("short_window must be < long_window")
    if len(prices) <= long_window:
        raise ValueError("not enough price history for the given window sizes")

    df = prices.copy()
    df["short_ma"] = df["close"].rolling(short_window).mean()
    df["long_ma"] = df["close"].rolling(long_window).mean()

    # Signal: 1 (long) when short MA above long MA, else 0 (flat).
    # Shifted by one day so today's signal is acted on tomorrow (no lookahead).
    df["signal"] = (df["short_ma"] > df["long_ma"]).astype(int)
    df["position"] = df["signal"].shift(1).fillna(0)

    df["daily_return"] = df["close"].pct_change().fillna(0)
    df["strategy_return"] = df["position"] * df["daily_return"]

    df["equity"] = initial_capital * (1 + df["strategy_return"]).cumprod()
    df["buy_hold_equity"] = initial_capital * (1 + df["daily_return"]).cumprod()

    total_return_pct = (df["equity"].iloc[-1] / initial_capital - 1) * 100
    buy_hold_return_pct = (df["buy_hold_equity"].iloc[-1] / initial_capital - 1) * 100

    daily_strategy_returns = df["strategy_return"]
    sharpe_ratio = _annualized_sharpe(daily_strategy_returns)

    running_max = df["equity"].cummax()
    drawdown = (df["equity"] - running_max) / running_max
    max_drawdown_pct = float(drawdown.min() * 100)

    num_trades = int((df["position"].diff().fillna(0) != 0).sum())

    return BacktestResult(
        total_return_pct=round(float(total_return_pct), 2),
        buy_hold_return_pct=round(float(buy_hold_return_pct), 2),
        sharpe_ratio=round(sharpe_ratio, 3),
        max_drawdown_pct=round(max_drawdown_pct, 2),
        num_trades=num_trades,
    )


def _annualized_sharpe(daily_returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    excess = daily_returns - risk_free_rate / 252
    std = excess.std()
    if std == 0 or np.isnan(std):
        return 0.0
    return float(excess.mean() / std * np.sqrt(252))
