"""When does the HDP-CPP place a segment boundary? (docs/11, Sect. 11.4, Theorem 12)

Two neighbouring groups of bins carry N1 and N2 observations of noise variance sigma^2 around the values a and
a + Delta.  With cluster means ~ N(m0, sigma^2 / k0) the Bayes factor of two clusters against one is

    BF = sqrt( k0 (k0 + N) / ((k0 + N1)(k0 + N2)) ) exp(z^2 / 2),   z^2 = N_h Delta^2 / sigma^2 ,

N = N1 + N2 and N_h = N1 N2 / N, up to terms of order k0.  A boundary costs the *price*

    c = 1/2 log( (k0 + N1)(k0 + N2) / (k0 (k0 + N)) ) - log(prior odds)

and is kept when z^2 / 2 > c; over the noise of the data this happens with probability

    Phi(delta - z_c) + Phi(-delta - z_c),   delta = |Delta| sqrt(N_h) / sigma,   z_c = sqrt(2 c).

In the HDP-CPP every cluster also has its own variance ~ IG(a0, b0).  The second variance adds the price

    c_v = phi(N1) + phi(N2) - phi(N) - phi(0),   phi(n) = (a0 + n/2) log(b0 + n sigma^2 / 2) - log Gamma(a0 + n/2),

(the evidence at the expected sums of squares), about 1/2 log(N_h / 2) + a constant for large groups.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln
from scipy.stats import norm


def price(N1, N2, k0: float, log_prior_odds: float = 0.0):
    """Nats of evidence a boundary has to bring."""
    N1, N2 = np.asarray(N1, dtype=np.float64), np.asarray(N2, dtype=np.float64)
    return 0.5 * np.log((k0 + N1) * (k0 + N2) / (k0 * (k0 + N1 + N2))) - log_prior_odds


def variance_price(N1, N2, sigma: float, a0: float, b0: float):
    """Nats that the variance of the second cluster costs, at the expected sums of squares."""
    def phi(n):
        an = a0 + 0.5 * np.asarray(n, dtype=np.float64)
        return an * np.log(b0 + 0.5 * np.asarray(n, dtype=np.float64) * sigma ** 2) - gammaln(an)
    N1, N2 = np.asarray(N1, dtype=np.float64), np.asarray(N2, dtype=np.float64)
    return phi(N1) + phi(N2) - phi(N1 + N2) - phi(0.0)


def log_bayes_factor(d_hat, N1, N2, sigma: float, k0: float):
    """log BF for an observed difference d_hat of the two group means (terms of order k0 dropped)."""
    Nh = np.asarray(N1, float) * np.asarray(N2, float) / (np.asarray(N1, float) + np.asarray(N2, float))
    return 0.5 * Nh * np.asarray(d_hat, dtype=np.float64) ** 2 / sigma ** 2 - price(N1, N2, k0)


def log_bayes_factor_exact(y1: np.ndarray, y2: np.ndarray, sigma: float, k0: float, m0: float = 0.0) -> float:
    """The Bayes factor with every term (known sigma)."""
    def ev(y):
        n, s = y.size, float(y.sum())
        kn = k0 + n
        mn = (k0 * m0 + s) / kn
        return 0.5 * np.log(k0 / kn) - (float((y * y).sum()) + k0 * m0 ** 2 - kn * mn ** 2) / (2.0 * sigma ** 2)
    return ev(y1) + ev(y2) - ev(np.concatenate([y1, y2]))


def detection_probability(delta_over_sigma, N1, N2, k0: float, log_prior_odds: float = 0.0):
    """P(boundary kept) over the noise of the data."""
    N1, N2 = np.asarray(N1, dtype=np.float64), np.asarray(N2, dtype=np.float64)
    d = np.abs(np.asarray(delta_over_sigma, dtype=np.float64)) * np.sqrt(N1 * N2 / (N1 + N2))
    zc = np.sqrt(np.maximum(2.0 * price(N1, N2, k0, log_prior_odds), 0.0))
    return norm.cdf(d - zc) + norm.cdf(-d - zc)


def smallest_detectable(N1, N2, k0: float, log_prior_odds: float = 0.0):
    """Delta / sigma detected with probability 1/2 (to the accuracy of the second normal tail)."""
    N1, N2 = np.asarray(N1, dtype=np.float64), np.asarray(N2, dtype=np.float64)
    return np.sqrt(2.0 * np.maximum(price(N1, N2, k0, log_prior_odds), 0.0) * (N1 + N2) / (N1 * N2))
