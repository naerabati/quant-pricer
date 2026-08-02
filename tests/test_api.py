import os

os.environ["CACHE_BACKEND"] = "memory"  # force in-memory cache for tests

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_check():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_black_scholes_endpoint_returns_price_and_greeks():
    payload = {
        "spot": 100,
        "strike": 100,
        "time_to_expiry": 1,
        "risk_free_rate": 0.05,
        "volatility": 0.2,
        "option_type": "call",
    }
    resp = client.post("/price/black-scholes", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["price"] == pytest.approx(10.4506, abs=1e-2)
    assert "delta" in body["greeks"]
    assert body["cached"] is False


def test_black_scholes_endpoint_second_identical_call_is_cached():
    payload = {
        "spot": 105,
        "strike": 100,
        "time_to_expiry": 0.5,
        "risk_free_rate": 0.03,
        "volatility": 0.25,
        "option_type": "put",
    }
    first = client.post("/price/black-scholes", json=payload)
    second = client.post("/price/black-scholes", json=payload)
    assert first.json()["cached"] is False
    assert second.json()["cached"] is True
    assert first.json()["price"] == second.json()["price"]


def test_black_scholes_endpoint_rejects_negative_spot():
    payload = {
        "spot": -10,
        "strike": 100,
        "time_to_expiry": 1,
        "risk_free_rate": 0.05,
        "volatility": 0.2,
        "option_type": "call",
    }
    resp = client.post("/price/black-scholes", json=payload)
    assert resp.status_code == 422


def test_monte_carlo_endpoint_returns_price_and_standard_error():
    payload = {
        "spot": 100,
        "strike": 100,
        "time_to_expiry": 1,
        "risk_free_rate": 0.05,
        "volatility": 0.2,
        "option_type": "call",
        "num_paths": 10000,
        "seed": 42,
    }
    resp = client.post("/price/monte-carlo", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["num_paths"] == 10000
    assert body["standard_error"] > 0


def test_monte_carlo_endpoint_caches_when_seeded():
    payload = {
        "spot": 90,
        "strike": 100,
        "time_to_expiry": 1,
        "risk_free_rate": 0.05,
        "volatility": 0.2,
        "option_type": "call",
        "num_paths": 5000,
        "seed": 99,
    }
    first = client.post("/price/monte-carlo", json=payload)
    second = client.post("/price/monte-carlo", json=payload)
    assert first.json()["cached"] is False
    assert second.json()["cached"] is True


def test_backtest_endpoint_returns_metrics():
    resp = client.post(
        "/backtest/moving-average",
        json={"short_window": 10, "long_window": 30, "initial_capital": 10000},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "sharpe_ratio" in body
    assert "synthetic" in body["data_source"]


def test_backtest_endpoint_rejects_invalid_window_combo():
    resp = client.post(
        "/backtest/moving-average",
        json={"short_window": 30, "long_window": 10, "initial_capital": 10000},
    )
    assert resp.status_code == 400
