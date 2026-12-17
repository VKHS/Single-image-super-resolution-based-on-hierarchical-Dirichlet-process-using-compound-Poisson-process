"""Discrete renewal processes: the steps of the HDP-CPP along the coefficients (scenario S10 of docs/10).

The segment boundaries of the HDP-CPP form a discrete renewal process on the
frequency bins: steps d_1, d_2, .. i.i.d. on 1, 2, ..  Three step laws with the
same mean 1 + lambda are compared:

    poisson    d = 1 + Poisson(lambda)          the CPP step of the article
    geometric  P(d) = p (1 - p)^{d-1}, p = 1/(1 + lambda)   memoryless: the HMM
    negbin     d = 1 + NB(r, r / (r + lambda))  r = 1 geometric, r -> infinity Poisson

The hazard h(d) = P(D = d) / P(D >= d) is the probability that a segment that has
lasted d - 1 bins ends at bin d: constant for the geometric step (no memory),
increasing for the Poisson step (segments have a typical width), in between for
the negative binomial.  The renewal density u(t) - the probability that a segment
starts at bin t - solves u(0) = 1, u(t) = sum_{d=1}^{t} p(d) u(t - d) and tends to
1 / E[d] (the elementary renewal theorem); the variance of the number of
segments grows as T Var[d] / E[d]^3, so the Poisson step (Var d = lambda) gives a
more regular segmentation than the geometric one (Var d = lambda (1 + lambda)).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def step_pmf(family: str, lam: float, dmax: int, r: float = 4.0) -> np.ndarray:
    """P(d) for d = 0..dmax (P(0) = 0)."""
    d = np.arange(dmax + 1)
    if family == "poisson":
        p = stats.poisson.pmf(d - 1, lam)
    elif family == "geometric":
        p = stats.geom.pmf(d, 1.0 / (1.0 + lam))
    elif family == "negbin":
        p = stats.nbinom.pmf(d - 1, r, r / (r + lam))
    else:
        raise ValueError(family)
    p[0] = 0.0
    return p


def step_variance(family: str, lam: float, r: float = 4.0) -> float:
    return {"poisson": lam, "geometric": lam * (1.0 + lam), "negbin": lam + lam * lam / r}[family]


def hazard(p: np.ndarray) -> np.ndarray:
    S = np.cumsum(p[::-1])[::-1]                  # P(D >= d)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(S > 1e-300, p / S, np.nan)


def renewal_density(p: np.ndarray, T: int) -> np.ndarray:
    """u(t) = P(a renewal at t), t = 0..T, u(0) = 1."""
    u = np.zeros(T + 1)
    u[0] = 1.0
    pp = np.zeros(T + 1)
    pp[:min(p.size, T + 1)] = p[:T + 1]
    for t in range(1, T + 1):
        u[t] = np.dot(pp[1:t + 1], u[t - 1::-1])
    return u


def segment_count_law(p: np.ndarray, T: int) -> np.ndarray:
    """Law of the number of segments that cover bins 0..T-1 (the last one may be censored).

    q[t, m] = P(m complete segments end exactly at t); P(M = m) = sum_t q[t, m - 1] P(D > T - t)
    with the last segment started at t and running past T - 1.
    """
    pp = np.zeros(T + 1)
    pp[:min(p.size, T + 1)] = p[:T + 1]
    S = 1.0 - np.concatenate([[0.0], np.cumsum(pp[1:])])      # S[k] = P(D > k)
    q = np.zeros((T + 1, T + 1))
    q[0, 0] = 1.0
    for t in range(1, T + 1):
        for m in range(1, t + 1):
            q[t, m] = np.dot(pp[1:t + 1], q[t - 1::-1, m - 1])
    law = np.zeros(T + 1)
    for t in range(T):
        for m in range(T):
            law[m + 1] += q[t, m] * S[T - t - 1] if T - t - 1 >= 0 else 0.0
    return law


def sample_segments(p: np.ndarray, T: int, rng: np.random.Generator) -> np.ndarray:
    """Start bins of the segments of one renewal path on 0..T-1."""
    pp = p / p.sum()
    starts, t = [], 0
    while t < T:
        starts.append(t)
        t += int(rng.choice(pp.size, p=pp))
    return np.array(starts)
