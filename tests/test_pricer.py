import math

import pytest

from app.models import OptionType
from app.pricer import black_scholes_greeks, black_scholes_price, monte_carlo_price

# Reference values cross-checked against standard Black-Scholes examples
# (Hull, "Options, Futures, and Other Derivatives"): S=100, K=100, T=1,
# r=0.05, sigma=0.2 -> call ~ 10.4506, put ~ 5.5735.
S, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.2


def test_black_scholes_call_matches_known_reference():
    price = black_scholes_price(S, K, T, R, SIGMA, OptionType.call)
    assert price == pytest.approx(10.4506, abs=1e-3)


def test_black_scholes_put_matches_known_reference():
    price = black_scholes_price(S, K, T, R, SIGMA, OptionType.put)
    assert price == pytest.approx(5.5735, abs=1e-3)


def test_put_call_parity_holds():
    call = black_scholes_price(S, K, T, R, SIGMA, OptionType.call)
    put = black_scholes_price(S, K, T, R, SIGMA, OptionType.put)
    # C - P = S - K * e^(-rT)
    lhs = call - put
    rhs = S - K * math.exp(-R * T)
    assert lhs == pytest.approx(rhs, abs=1e-6)


def test_deep_itm_call_approaches_intrinsic_value():
    price = black_scholes_price(S=200, K=100, T=T, r=R, sigma=SIGMA, option_type=OptionType.call)
    intrinsic = 200 - 100 * math.exp(-R * T)
    assert price == pytest.approx(intrinsic, abs=1.0)


def test_deep_otm_put_is_near_zero():
    price = black_scholes_price(S=200, K=50, T=T, r=R, sigma=SIGMA, option_type=OptionType.put)
    assert price < 0.5


def test_call_delta_is_between_0_and_1():
    greeks = black_scholes_greeks(S, K, T, R, SIGMA, OptionType.call)
    assert 0 < greeks.delta < 1


def test_put_delta_is_between_minus1_and_0():
    greeks = black_scholes_greeks(S, K, T, R, SIGMA, OptionType.put)
    assert -1 < greeks.delta < 0


def test_gamma_is_identical_for_call_and_put():
    call_greeks = black_scholes_greeks(S, K, T, R, SIGMA, OptionType.call)
    put_greeks = black_scholes_greeks(S, K, T, R, SIGMA, OptionType.put)
    assert call_greeks.gamma == pytest.approx(put_greeks.gamma, abs=1e-9)


def test_vega_is_positive_and_identical_for_call_and_put():
    call_greeks = black_scholes_greeks(S, K, T, R, SIGMA, OptionType.call)
    put_greeks = black_scholes_greeks(S, K, T, R, SIGMA, OptionType.put)
    assert call_greeks.vega > 0
    assert call_greeks.vega == pytest.approx(put_greeks.vega, abs=1e-9)


def test_monte_carlo_converges_to_black_scholes_price():
    analytic = black_scholes_price(S, K, T, R, SIGMA, OptionType.call)
    mc_price, se = monte_carlo_price(S, K, T, R, SIGMA, OptionType.call, num_paths=200_000, seed=7)
    # within 4 standard errors -- should hold with extremely high probability
    assert abs(mc_price - analytic) < 4 * se


def test_monte_carlo_is_reproducible_with_a_fixed_seed():
    price_a, _ = monte_carlo_price(S, K, T, R, SIGMA, OptionType.call, num_paths=10_000, seed=123)
    price_b, _ = monte_carlo_price(S, K, T, R, SIGMA, OptionType.call, num_paths=10_000, seed=123)
    assert price_a == price_b


def test_monte_carlo_without_seed_varies():
    price_a, _ = monte_carlo_price(S, K, T, R, SIGMA, OptionType.call, num_paths=5_000, seed=None)
    price_b, _ = monte_carlo_price(S, K, T, R, SIGMA, OptionType.call, num_paths=5_000, seed=None)
    # Extremely unlikely to be bit-identical with independent random draws
    assert price_a != price_b


def test_monte_carlo_put_call_parity_approximately_holds():
    call_price, _ = monte_carlo_price(S, K, T, R, SIGMA, OptionType.call, num_paths=200_000, seed=1)
    put_price, _ = monte_carlo_price(S, K, T, R, SIGMA, OptionType.put, num_paths=200_000, seed=1)
    lhs = call_price - put_price
    rhs = S - K * math.exp(-R * T)
    assert lhs == pytest.approx(rhs, abs=0.1)
