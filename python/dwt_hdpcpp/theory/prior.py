"""What the compound Poisson prior says about the coefficients (docs/11, Theorems 7-9 and 18).

Theorem 7   A Haar coefficient of a CPP path is shot noise: with L = 2^j samples per block, jumps of rate lam
            per sample and Psi_m = min(m, L - m) / sqrt(L), m = 1..L-1,

                P(coefficient = 0) = e^{-lam (L - 1)}            (continuous marks)
                cumulant_r = (+-1)^r lam E[D^r] sum_m Psi_m^r ,  sum_m Psi_m^2 = (L^2 + 2) / 12 ,

            a spike at zero plus a wide component: the two-state (red / blue) mixture of Eq. (2).
            In the plane, a block of L x L pixels of a Poisson line mosaic is constant with probability
            exp(-4 tau (L - 1) / pi).
Theorem 8   Under the prior the coefficients t -> mu_{z_t} form a random mosaic on the line: their covariance is
            v_H P(z_s = z_t) with v_H = b0 / ((a0 - 1) k0); in the stationary regime with many states

                Corr(h) = E(d - h)_+ / E d ,

            a finite-range covariance for Poisson steps, (1 - p)^h for geometric steps (the HDP-HMM).
Theorem 9   With lam_k ~ Gamma(a, b) the steps of a cluster visited once are 1 + NB(a, b / (1 + b)): for the
            method's a = 1 a geometric law.  Only clusters visited at least twice tell the step laws apart, and
            the evidence grows by the Kullback-Leibler divergence per segment.
Theorem 18  The truncation: n labels drawn from beta ~ Dir(gamma/K, .., gamma/K) form a partition with blocks
            n_1..n_m whose probability is the Chinese-restaurant one times
            prod_{i<m} (1 - i/K) prod_i prod_{j<n_i} (1 + gamma/(j K)).
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from ..poisson import renewal


# ------------------------------------------------------------------------ Theorem 7
def haar_profile(level: int) -> np.ndarray:
    """Psi_m, m = 1..2^j - 1: response of the level-j Haar coefficient to a unit jump before sample m."""
    L = 2 ** level
    m = np.arange(1, L)
    return np.minimum(m, L - m) / np.sqrt(L)


def haar_cpp(lam: float, moments, level: int) -> dict:
    """Atom, variance and excess kurtosis of a level-j Haar coefficient of a CPP path (zero-mean marks)."""
    P = haar_profile(level)
    m2, m4 = moments
    var = lam * m2 * float((P ** 2).sum())
    return {"atom": float(np.exp(-lam * P.size)), "variance": var,
            "excess_kurtosis": lam * m4 * float((P ** 4).sum()) / var ** 2}


def mosaic_block_constant(tau: float, level: int) -> float:
    """P(all 2^j x 2^j pixel centres of a block lie in one cell of a Poisson line mosaic)."""
    return float(np.exp(-4.0 * tau * (2 ** level - 1) / np.pi))


# ------------------------------------------------------------------------ Theorem 8
def prior_variance(cfg) -> float:
    """v_H = E sigma^2 / k0 of the cluster means under the NIG base measure (a0 > 1)."""
    return cfg.b0 / ((cfg.a0 - 1.0) * cfg.k0)


def mosaic_correlation(p: np.ndarray, hmax: int) -> np.ndarray:
    """Corr(h) = E(d - h)_+ / E d, h = 0..hmax, for the step law p(d), d = 0, 1, .."""
    d = np.arange(p.size, dtype=np.float64)
    return np.array([np.sum(np.maximum(d - h, 0.0) * p) for h in range(hmax + 1)]) / np.sum(d * p)


def same_state_probability(p: np.ndarray, T: int, K: int) -> np.ndarray:
    """P(z_s = z_t), s, t = 0..T-1, of a chain that starts a segment at bin 0, has steps of law p and moves to
    one of the K - 1 other states with equal probability at every boundary."""
    pp = np.zeros(T + 1)
    pp[:min(p.size, T + 1)] = p[:T + 1]
    u = renewal.renewal_density(p, T)
    out = np.eye(T)
    for s in range(T - 1):
        q = np.array([np.sum(u[s::-1] * np.array([pp[a + r] if a + r <= T else 0.0 for a in range(s + 1)]))
                      for r in range(T - s)])                    # next boundary at s + r
        q[0] = 0.0
        cum = np.cumsum(q)                                       # P(at least one boundary by s + r)
        prob, m = 1.0 - cum, 1                                   # N = 0
        qm = q
        while qm.sum() > 1e-16 and m < T:
            nxt = np.zeros_like(qm)
            for r in range(1, qm.size):
                nxt[r] = np.dot(qm[:r], pp[r:0:-1])
            ret = 1.0 / K + (1.0 - 1.0 / K) * (-1.0 / (K - 1.0)) ** m
            prob = prob + ret * (np.cumsum(qm) - np.cumsum(nxt))
            qm, m = nxt, m + 1
        out[s, s:] = prob
        out[s:, s] = prob
    return out


# ------------------------------------------------------------------------ Theorem 9
def marginal_step(a: float, b: float, dmax: int) -> np.ndarray:
    """Law of a step with its rate integrated out, d = 1 + NB(a, b / (1 + b)), on 0..dmax."""
    p = stats.nbinom.pmf(np.arange(dmax + 1) - 1, a, b / (1.0 + b))
    p[0] = 0.0
    return p


def kl(p: np.ndarray, q: np.ndarray) -> float:
    k = p > 0
    return float(np.sum(p[k] * np.log(p[k] / np.maximum(q[k], 1e-300))))


def closest_step(p: np.ndarray, family: str, r: float = 4.0) -> tuple[float, float]:
    """(lambda, KL per segment) of the member of a step family closest to the law p."""
    dmax = p.size - 1
    f = lambda t: kl(p, renewal.step_pmf(family, float(np.exp(t)), dmax, r))
    m = float(np.sum(np.arange(p.size) * p)) - 1.0
    res = minimize_scalar(f, bounds=(np.log(m) - 2.0, np.log(m) + 2.0), method="bounded", options={"xatol": 1e-8})
    return float(np.exp(res.x)), float(res.fun)


def rate_information(family: str, lam: float, r: float = 4.0) -> float:
    """Fisher information on lambda in one uncensored step: 1 / Var(d) for the three families."""
    return 1.0 / renewal.step_variance(family, lam, r)


# ------------------------------------------------------------------------ Theorem 18
def integer_partitions(n: int, top: int | None = None):
    """Block sizes n_1 >= n_2 >= ... of every partition type of n."""
    if n == 0:
        yield ()
        return
    for first in range(min(n, top or n), 0, -1):
        for rest in integer_partitions(n - first, first):
            yield (first,) + rest


def truncation(n: int, gamma: float, K: int) -> dict:
    """Total variation distance between the weak limit with K atoms and the Dirichlet process on n labels.

    ``tv`` is exact (sum over all partition types), ``first_order`` is
    E |gamma sum_i H_{n_i - 1} - m (m - 1) / 2| / (2 K), ``ratio`` maps a type to P_K / P_infinity.
    """
    tv = first = total = 0.0
    ratio = {}
    H = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, n + 1))])
    lg = np.concatenate([[0.0], np.cumsum(np.log1p(gamma / (K * np.arange(1, n + 1))))])
    for b in integer_partitions(n):
        m, b_ = len(b), np.array(b)
        log_count = gammaln(n + 1) - gammaln(b_ + 1).sum() - sum(gammaln(c + 1) for c in Counter(b).values())
        p = np.exp(log_count + m * np.log(gamma) + gammaln(b_).sum() - gammaln(gamma + n) + gammaln(gamma))
        r = 0.0 if m > K else float(np.exp(np.sum(np.log1p(-np.arange(m) / K)) + lg[b_ - 1].sum()))
        ratio[b] = r
        total += p
        tv += 0.5 * p * abs(r - 1.0)
        first += 0.5 * p * abs(gamma * H[b_ - 1].sum() - 0.5 * m * (m - 1)) / K
    return {"tv": tv, "first_order": first, "mass": total, "ratio": ratio}
