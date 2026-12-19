"""Exact Merton (1976) credit spreads, shared by notebooks 03-05.

Notebook 02 derives and validates these; here they are reused as the reference pricer.
Conventions: A_0 = 1, r = q = 0, face value of debt D = L.
"""

import numpy as np
from scipy import special, stats

MATURITIES = np.array([1.0, 3.0, 5.0, 7.0, 10.0])


def spreads_series(L, T, sigma_a, lam, mu_J, sigma_J, tol=1e-16, n_max=400):
    """Credit spread s(T) from Merton's series: a Poisson-weighted sum of Black-Scholes puts."""
    L, T, sa, la, mu, sj = np.broadcast_arrays(
        *(np.asarray(v, float) for v in (L, T, sigma_a, lam, mu_J, sigma_J))
    )
    D = L
    k = np.exp(mu + 0.5 * sj**2) - 1
    lt = la * (1 + k) * T
    put = np.zeros_like(D)
    for n in range(n_max):
        w = stats.poisson.pmf(n, lt)
        sn = np.sqrt(sa**2 + n * sj**2 / T)
        rn = -la * k + n * np.log1p(k) / T
        d1 = (np.log(1 / D) + (rn + 0.5 * sn**2) * T) / (sn * np.sqrt(T))
        d2 = d1 - sn * np.sqrt(T)
        put += w * (D * np.exp(-rn * T) * special.ndtr(-d2) - special.ndtr(-d1))
        if np.all(stats.poisson.sf(n, lt) < tol):
            break
    put = np.clip(put, 0.0, D * (1 - 1e-15))
    return -np.log1p(-put / D) / T


def term_structure(theta):
    """Spreads at the five maturities for parameter rows theta (n x 5: L, sigma_a, lam, mu_J, sigma_J)."""
    theta = np.atleast_2d(np.asarray(theta, float))
    n = len(theta)
    rep = np.repeat(theta, len(MATURITIES), axis=0)
    T = np.tile(MATURITIES, n)
    s = spreads_series(rep[:, 0], T, rep[:, 1], rep[:, 2], rep[:, 3], rep[:, 4])
    return s.reshape(n, len(MATURITIES))
