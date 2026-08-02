"""
Analytic (Black-Scholes) and Monte Carlo European option pricers.

Notation follows Hull's "Options, Futures, and Other Derivatives":
    S = spot price, K = strike, T = time to expiry (years),
    r = risk-free rate, sigma = annualized volatility.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, log, sqrt

import numpy as np
from scipy.stats import norm

from app.models import OptionType


@dataclass
class GreeksResult:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float) -> tuple[float, float]:
    d1 = (log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    return d1, d2


def black_scholes_price(
    S: float, K: float, T: float, r: float, sigma: float, option_type: OptionType
) -> float:
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    if option_type == OptionType.call:
        return S * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)
    return K * exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def black_scholes_greeks(
    S: float, K: float, T: float, r: float, sigma: float, option_type: OptionType
) -> GreeksResult:
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    pdf_d1 = norm.pdf(d1)

    gamma = pdf_d1 / (S * sigma * sqrt(T))
    vega = S * pdf_d1 * sqrt(T) / 100  # per 1% vol move

    if option_type == OptionType.call:
        delta = norm.cdf(d1)
        theta = (
            -(S * pdf_d1 * sigma) / (2 * sqrt(T)) - r * K * exp(-r * T) * norm.cdf(d2)
        ) / 365  # per calendar day
        rho = K * T * exp(-r * T) * norm.cdf(d2) / 100  # per 1% rate move
    else:
        delta = norm.cdf(d1) - 1
        theta = (
            -(S * pdf_d1 * sigma) / (2 * sqrt(T)) + r * K * exp(-r * T) * norm.cdf(-d2)
        ) / 365
        rho = -K * T * exp(-r * T) * norm.cdf(-d2) / 100

    return GreeksResult(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def monte_carlo_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: OptionType,
    num_paths: int = 50_000,
    seed: int | None = None,
) -> tuple[float, float]:
    """Prices a European option via terminal-value Monte Carlo simulation.

    Returns (price, standard_error). Uses antithetic variates to cut variance
    roughly in half for the same path budget.
    """
    rng = np.random.default_rng(seed)
    half = num_paths // 2
    z = rng.standard_normal(half)
    z = np.concatenate([z, -z])  # antithetic pairing

    drift = (r - 0.5 * sigma**2) * T
    diffusion = sigma * sqrt(T) * z
    terminal_prices = S * np.exp(drift + diffusion)

    if option_type == OptionType.call:
        payoffs = np.maximum(terminal_prices - K, 0.0)
    else:
        payoffs = np.maximum(K - terminal_prices, 0.0)

    discounted = np.exp(-r * T) * payoffs
    price = float(np.mean(discounted))
    standard_error = float(np.std(discounted, ddof=1) / sqrt(len(discounted)))
    return price, standard_error
