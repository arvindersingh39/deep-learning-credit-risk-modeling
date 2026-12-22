"""The exact pricer against independent benchmarks: Merton (1974), Monte Carlo and basic economics."""

import numpy as np
import pytest
from scipy.stats import norm

from crm.pricing import MATURITIES, spreads_series, term_structure

FIRM = dict(sigma_a=0.20, lam=0.20, mu_J=-0.20, sigma_J=0.15)


def test_without_jumps_the_model_is_merton_1974() -> None:
    L, T, sa = 0.7, MATURITIES, 0.25
    d1 = (np.log(1 / L) + 0.5 * sa**2 * T) / (sa * np.sqrt(T))
    debt = norm.cdf(-d1) + L * norm.cdf(d1 - sa * np.sqrt(T))
    got = spreads_series(L, T, sa, 0.0, -0.2, 0.15)
    np.testing.assert_allclose(got, -np.log(debt / L) / T, rtol=1e-9)


@pytest.mark.parametrize("T", [1.0, 5.0, 10.0])
def test_with_jumps_the_series_matches_monte_carlo(T: float) -> None:
    rng, n, L = np.random.default_rng(0), 1_000_000, 0.6
    sa, lam, mu, sj = FIRM.values()
    k = np.exp(mu + 0.5 * sj**2) - 1
    jumps = rng.poisson(lam * T, n)
    log_a = ((-lam * k - 0.5 * sa**2) * T + sa * np.sqrt(T) * rng.standard_normal(n)
             + mu * jumps + sj * np.sqrt(jumps) * rng.standard_normal(n))
    payoff = np.minimum(np.exp(log_a), L) / L
    se = payoff.std() / np.sqrt(n)
    exact = np.exp(-spreads_series(L, T, **FIRM) * T)
    assert abs(payoff.mean() - exact) < 4 * se


def test_spreads_rise_with_leverage_and_volatility() -> None:
    levered = spreads_series(np.linspace(0.2, 0.95, 30), 5.0, **FIRM)
    assert np.all(levered > 0) and np.all(np.diff(levered) > 0)
    volatile = spreads_series(0.5, 5.0, np.linspace(0.1, 0.5, 30), 0.2, -0.2, 0.15)
    assert np.all(np.diff(volatile) > 0)


def test_term_structure_has_one_spread_per_maturity() -> None:
    theta = [[0.5, 0.2, 0.2, -0.2, 0.15], [0.8, 0.3, 0.1, -0.1, 0.20]]
    s = term_structure(theta)
    assert s.shape == (2, len(MATURITIES))
    assert s[1, 2] == pytest.approx(spreads_series(0.8, 5.0, 0.3, 0.1, -0.1, 0.20))
