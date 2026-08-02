from __future__ import annotations

from fastapi import Depends, FastAPI, HTTPException

from app.backtest import load_prices, run_moving_average_backtest
from app.cache import CacheBackend, build_cache_from_env, cache_key
from app.models import (
    BacktestRequest,
    BacktestResponse,
    Greeks,
    MonteCarloRequest,
    MonteCarloResponse,
    PricingRequest,
    PricingResponse,
)
from app.pricer import black_scholes_greeks, black_scholes_price, monte_carlo_price

app = FastAPI(
    title="Quant Pricer",
    description="Black-Scholes + Monte Carlo option pricing with a moving-average backtester.",
    version="0.1.0",
)

_cache = build_cache_from_env()


def get_cache() -> CacheBackend:
    return _cache


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/price/black-scholes", response_model=PricingResponse)
def price_black_scholes(req: PricingRequest, cache: CacheBackend = Depends(get_cache)):
    key = cache_key("bs", req.model_dump(mode="json"))
    cached = cache.get(key)
    if cached is not None:
        return PricingResponse(**cached, cached=True)

    price = black_scholes_price(
        req.spot, req.strike, req.time_to_expiry, req.risk_free_rate, req.volatility, req.option_type
    )
    greeks = black_scholes_greeks(
        req.spot, req.strike, req.time_to_expiry, req.risk_free_rate, req.volatility, req.option_type
    )

    result = {
        "price": round(price, 4),
        "greeks": Greeks(**greeks.__dict__).model_dump(),
        "method": "black-scholes",
    }
    cache.set(key, result, ttl_seconds=300)
    return PricingResponse(**result, cached=False)


@app.post("/price/monte-carlo", response_model=MonteCarloResponse)
def price_monte_carlo(req: MonteCarloRequest, cache: CacheBackend = Depends(get_cache)):
    key = cache_key("mc", req.model_dump(mode="json"))
    cached = cache.get(key)
    if cached is not None:
        return MonteCarloResponse(**cached, cached=True)

    price, se = monte_carlo_price(
        req.spot,
        req.strike,
        req.time_to_expiry,
        req.risk_free_rate,
        req.volatility,
        req.option_type,
        num_paths=req.num_paths,
        seed=req.seed,
    )

    result = {
        "price": round(price, 4),
        "standard_error": round(se, 6),
        "num_paths": req.num_paths,
        "method": "monte-carlo",
    }
    # Only cache if a seed was given -- otherwise repeated calls should keep sampling.
    if req.seed is not None:
        cache.set(key, result, ttl_seconds=300)
    return MonteCarloResponse(**result, cached=False)


@app.post("/backtest/moving-average", response_model=BacktestResponse)
def backtest_moving_average(req: BacktestRequest):
    prices = load_prices()
    try:
        result = run_moving_average_backtest(
            prices,
            short_window=req.short_window,
            long_window=req.long_window,
            initial_capital=req.initial_capital,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return BacktestResponse(
        total_return_pct=result.total_return_pct,
        buy_hold_return_pct=result.buy_hold_return_pct,
        sharpe_ratio=result.sharpe_ratio,
        max_drawdown_pct=result.max_drawdown_pct,
        num_trades=result.num_trades,
        data_source="synthetic (GBM, seed=42) -- replace data/sample_prices.csv with real OHLC data to backtest actual history",
    )
