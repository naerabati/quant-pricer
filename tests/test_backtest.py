import numpy as np
import pandas as pd
import pytest

from app.backtest import generate_synthetic_prices, run_moving_average_backtest


def test_generate_synthetic_prices_is_reproducible_with_fixed_seed():
    df_a = generate_synthetic_prices(seed=1)
    df_b = generate_synthetic_prices(seed=1)
    pd.testing.assert_frame_equal(df_a, df_b)


def test_generate_synthetic_prices_differs_across_seeds():
    df_a = generate_synthetic_prices(seed=1)
    df_b = generate_synthetic_prices(seed=2)
    assert not df_a["close"].equals(df_b["close"])


def test_backtest_raises_when_short_window_not_less_than_long_window():
    prices = generate_synthetic_prices(num_days=100)
    with pytest.raises(ValueError):
        run_moving_average_backtest(prices, short_window=30, long_window=10)


def test_backtest_raises_when_insufficient_history():
    prices = generate_synthetic_prices(num_days=20)
    with pytest.raises(ValueError):
        run_moving_average_backtest(prices, short_window=10, long_window=30)


def test_backtest_buy_and_hold_return_matches_raw_price_change():
    prices = generate_synthetic_prices(num_days=300, seed=5)
    result = run_moving_average_backtest(prices, short_window=5, long_window=20)
    expected_bh_return = (prices["close"].iloc[-1] / prices["close"].iloc[0] - 1) * 100
    assert result.buy_hold_return_pct == pytest.approx(expected_bh_return, abs=0.1)


def test_backtest_on_strictly_uptrending_series_stays_long_and_beats_flat():
    # Monotonically increasing prices: crossover strategy should end up long
    # almost the whole time and post a large positive return.
    dates = pd.bdate_range(start="2023-01-02", periods=100)
    prices = pd.DataFrame({"date": dates, "close": np.linspace(100, 200, 100)})
    result = run_moving_average_backtest(prices, short_window=5, long_window=20)
    assert result.total_return_pct > 0


def test_backtest_on_flat_series_has_zero_return_and_no_trades():
    dates = pd.bdate_range(start="2023-01-02", periods=100)
    prices = pd.DataFrame({"date": dates, "close": np.full(100, 100.0)})
    result = run_moving_average_backtest(prices, short_window=5, long_window=20)
    assert result.total_return_pct == pytest.approx(0.0, abs=1e-6)
    assert result.num_trades == 0


def test_max_drawdown_is_never_positive():
    prices = generate_synthetic_prices(num_days=400, seed=9)
    result = run_moving_average_backtest(prices, short_window=10, long_window=30)
    assert result.max_drawdown_pct <= 0


def test_sharpe_ratio_is_finite():
    prices = generate_synthetic_prices(num_days=400, seed=3)
    result = run_moving_average_backtest(prices, short_window=10, long_window=30)
    assert np.isfinite(result.sharpe_ratio)
