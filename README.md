# Quant Pricer

A FastAPI service for pricing European options (Black-Scholes analytic +
Monte Carlo simulation) with Redis-backed caching, plus a moving-average
crossover backtester.

## Why this exists

Most portfolio "finance" projects are a Jupyter notebook. This is the same
quantitative content (Black-Scholes, Monte Carlo, backtesting, Sharpe/drawdown)
wrapped as an actual service: a REST API, a caching layer with a real
cache-hit path, containerized, with tests that check numerical correctness
against known references — not just "does it run."

## Architecture

```
Client ──▶ FastAPI (app/main.py)
              │
              ├─▶ app/pricer.py    Black-Scholes (closed-form) + Monte Carlo (GBM simulation)
              ├─▶ app/cache.py     Redis in prod, in-memory in tests -- same interface
              └─▶ app/backtest.py  Moving-average crossover vs buy-and-hold

Docker Compose: api (FastAPI/uvicorn) + redis (7-alpine)
```

## Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness check |
| `POST /price/black-scholes` | Closed-form price + Greeks (delta, gamma, vega, theta, rho) |
| `POST /price/monte-carlo` | GBM Monte Carlo price with antithetic variates + standard error |
| `POST /backtest/moving-average` | Backtests a short/long MA crossover strategy |

Full request/response schemas are in `app/models.py`, or hit `/docs` once
running for interactive Swagger UI.

## Data note

`data/sample_prices.csv` is **synthetic** — a geometric Brownian motion path
generated with a fixed seed (`app/backtest.py:generate_synthetic_prices`),
not real market data. This keeps the backtest reproducible and dependency-free
(no market-data API key required). To backtest real history, replace the CSV
with an OHLC file that has `date` and `close` columns.

## Caching behavior

- Black-Scholes results are cached by a hash of their input parameters
  (price is a pure function of inputs, so identical requests hit cache).
- Monte Carlo results are only cached when a `seed` is supplied — unseeded
  calls are expected to vary run to run, so caching them would be wrong.
- Redis is used in Docker; tests force `CACHE_BACKEND=memory` so the suite
  doesn't need a running Redis instance.

## Running it

**Locally:**
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# http://localhost:8000/docs
```

**With Docker (API + Redis):**
```bash
docker compose up --build
```

**Tests (30 tests, no Docker/Redis required):**
```bash
pytest -v
```

## Example request

```bash
curl -X POST http://localhost:8000/price/black-scholes \
  -H "Content-Type: application/json" \
  -d '{"spot": 100, "strike": 100, "time_to_expiry": 1, "risk_free_rate": 0.05, "volatility": 0.2, "option_type": "call"}'
```

## Known limitations / roadmap

- European options only (no early exercise / American options).
- No live market data feed — pricing takes explicit parameters, backtest uses
  synthetic history.
- Monte Carlo variance reduction is limited to antithetic variates; control
  variates using the Black-Scholes price as a control would tighten the
  standard error further.
