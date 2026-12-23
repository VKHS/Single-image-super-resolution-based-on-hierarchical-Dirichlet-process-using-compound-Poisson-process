"""Compound Poisson laws: the Poisson limit, decompounding, tilting, the normal limit (docs/11, Sects. 11.1-11.2).

Theorem 1   d_TV(sum of independent Bernoulli(p_i), Poisson(sum p_i)) <= (1 - e^-lam) / lam * sum p_i^2
            (Le Cam's coupling gives sum p_i^2; Barbour and Hall 1984 the factor and a lower bound).
Theorem 3   A lattice compound Poisson law determines its rate and marks: with G(z) = sum_s g_s z^s,
            log G(z) = -lam + sum_s h_s z^s, h_s = lam f_s.  The inverse Panjer recursion computes h from g, and
            for frequencies of n observations

                Var(h_s) = (1/n) sum_{j <= s} w_{s-j}^2 g_j ,   sum_k w_k z^k = 1 / G(z),
                Var(lam) = (e^lam - 1) / n .

Theorem 4   Exponential tilting maps a CPP to a CPP: rate lam M(theta), marks e^{theta d} f(d) / M(theta); it gives
            the Chernoff bound, the saddlepoint tail and an importance sampler of bounded relative error.
Theorem 5   Y is asymptotically normal as lam grows; the largest error of the distribution function is
            |kappa_3| / (6 kappa_2^{3/2} sqrt(2 pi)) to first order (continuous marks).
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import brentq

from ..poisson.compound import panjer


def tv(p: np.ndarray, q: np.ndarray) -> float:
    n = max(p.size, q.size)
    return 0.5 * float(np.abs(np.pad(p, (0, n - p.size)) - np.pad(q, (0, n - q.size))).sum())


# ------------------------------------------------------------------------ Theorem 1
def poisson_binomial(p: np.ndarray) -> np.ndarray:
    """pmf of a sum of independent Bernoulli(p_i)."""
    out = np.ones(1)
    for q in np.asarray(p, dtype=np.float64):
        out = np.convolve(out, [1.0 - q, q])
    return out


def poisson_limit(p: np.ndarray) -> dict:
    """Exact total variation to Poisson(sum p) with the bounds of Theorem 1."""
    p = np.asarray(p, dtype=np.float64)
    lam, s2 = float(p.sum()), float((p * p).sum())
    g = poisson_binomial(p)
    k = np.arange(max(g.size, int(lam + 14 * np.sqrt(lam) + 30)))
    q = stats.poisson.pmf(k, lam)
    return {"lam": lam, "tv": tv(g, q) + 0.5 * float(stats.poisson.sf(k[-1], lam)), "le_cam": s2,
            "stein_chen": -np.expm1(-lam) / lam * s2, "lower": min(1.0, 1.0 / lam) * s2 / 32.0,
            "prohorov": s2 / lam / np.sqrt(2.0 * np.pi * np.e)}


# ------------------------------------------------------------------------ Theorem 3
def reciprocal_series(g: np.ndarray) -> np.ndarray:
    """w with (sum w_k z^k)(sum g_k z^k) = 1."""
    w = np.zeros(g.size)
    w[0] = 1.0 / g[0]
    for s in range(1, g.size):
        w[s] = -np.dot(g[1:s + 1], w[s - 1::-1]) / g[0]
    return w


def decompound(g: np.ndarray) -> tuple[float, np.ndarray]:
    """(lam, h) with h_s = lam f_s, s = 0..: the inverse of the Panjer recursion (marks on 1, 2, ..)."""
    g = np.asarray(g, dtype=np.float64)
    h = np.zeros(g.size)
    j = np.arange(g.size, dtype=np.float64)
    for s in range(1, g.size):
        h[s] = (g[s] - np.dot(j[1:s] * h[1:s], g[s - 1:0:-1]) / s) / g[0]
    return float(-np.log(g[0])), h


def decompound_sd(g: np.ndarray, n: int) -> tuple[float, np.ndarray]:
    """Standard errors of (lam, h) estimated from the frequencies of n observations."""
    w = reciprocal_series(g)
    return float(np.sqrt((1.0 / g[0] - 1.0) / n)), np.sqrt(np.convolve(w ** 2, g)[:g.size] / n)


# ------------------------------------------------------------------------ Theorem 4
def tilt(lam: float, f: np.ndarray, theta: float) -> tuple[float, np.ndarray]:
    """Rate and mark pmf of the CPP tilted by e^{theta y}."""
    e = np.asarray(f) * np.exp(theta * np.arange(len(f)))
    M = float(e.sum())
    return lam * M, e / M


def _cgf(lam, f, th):
    d = np.arange(len(f))
    e = np.asarray(f) * np.exp(th * d)
    return lam * (e.sum() - 1.0), lam * (e @ d), lam * (e @ d ** 2)


def tail(lam: float, f: np.ndarray, y: int, draws: int, rng: np.random.Generator) -> dict:
    """P(Y >= y): exact (Panjer), Chernoff bound, Lugannani-Rice saddlepoint, tilted importance sampling."""
    f = np.asarray(f, dtype=np.float64)
    d = np.arange(f.size)
    mean = lam * float(f @ d)
    top = 0.98 * _max_theta(f)
    th = brentq(lambda t: _cgf(lam, f, t)[1] - y, 0.0, top)
    K, _, K2 = _cgf(lam, f, th)
    exact = 1.0 - float(panjer(lam, f, y - 1).sum()) if y < 4000 else np.nan
    # lattice saddlepoint with the second continuity correction of Daniels
    th2 = brentq(lambda t: _cgf(lam, f, t)[1] - (y - 0.5), 0.0, top)
    K_, _, K2_ = _cgf(lam, f, th2)
    w, u = np.sqrt(2.0 * (th2 * (y - 0.5) - K_)), 2.0 * np.sinh(0.5 * th2) * np.sqrt(K2_)
    lr = stats.norm.sf(w) + stats.norm.pdf(w) * (1.0 / u - 1.0 / w)
    lt, ft = tilt(lam, f, th)
    N = rng.poisson(lt, draws)
    S = np.bincount(np.repeat(np.arange(draws), N), weights=rng.choice(f.size, size=int(N.sum()), p=ft).astype(float),
                    minlength=draws)
    W = np.where(S >= y, np.exp(-th * S + K), 0.0)
    return {"y": y, "mean": mean, "theta": th, "exact": exact, "chernoff": float(np.exp(K - th * y)), "saddlepoint": float(lr),
            "importance": float(W.mean()), "importance_se": float(W.std(ddof=1) / np.sqrt(draws)),
            "crude_relative_se": float(np.sqrt((1.0 / exact - 1.0) / draws)) if exact > 0 else np.nan}


def _max_theta(f: np.ndarray) -> float:
    """Largest usable tilt on the stored support (the pmf has been truncated at 1e-17)."""
    d = np.flatnonzero(f > 0)
    if d.size < 3:
        return 20.0
    return max(-np.log(f[d[-1]] / f[d[-2]]) / (d[-1] - d[-2]), 1e-3) if f[d[-1]] < 1e-12 else 20.0


# ------------------------------------------------------------------------ Theorem 5
def normal_error(k2: float, k3: float) -> float:
    """First-order sup |F - Phi|: |kappa_3| / (6 kappa_2^{3/2} sqrt(2 pi))."""
    return abs(k3) / (6.0 * k2 ** 1.5 * np.sqrt(2.0 * np.pi))


def cumulant_offset(k1: float, k2: float, k3: float) -> float:
    """The matched offset of Theorem 6 from the first three cumulants of a flat field (no read noise):
    c* = 7 k2 / (8 k1) - k3 / (2 k2)."""
    return 0.875 * k2 / k1 - 0.5 * k3 / k2
