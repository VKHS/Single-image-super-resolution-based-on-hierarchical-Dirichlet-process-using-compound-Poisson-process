"""The Hawkes self-exciting process (scenario S9 of docs/10).

    lambda(t) = mu + sum_{tau_i < t} phi(t - tau_i),   phi(s) = n beta e^{-beta s}   (Hawkes 1971)

n = int phi < 1 is the branching ratio.  Two simulations:

* Ogata's thinning (Ogata 1981): with an exponential kernel the intensity only
  decays between events, so its value just after the last event bounds it until
  the next candidate;
* the cluster (branching) representation: immigrants form an HPP of rate mu and
  every event has Poisson(n) children after Exp(beta) delays.

Every immigrant starts a cluster whose size C has the Borel law

    P(C = k) = e^{-n k} (n k)^{k-1} / k!,   E C = 1 / (1 - n),   Var C = n / (1 - n)^3,

so on a window long compared with 1/beta the count is a compound Poisson count
with Borel marks: stationary rate mu / (1 - n) and Fano factor E C^2 / E C =
1 / (1 - n)^2.  For the exponential kernel the covariance density of the counts is

    c(tau) = Lambda n beta (2 - n) / (2 (1 - n)) e^{-beta (1 - n) |tau|},   Lambda = mu / (1 - n),

hence Var N(T) = Lambda T + 2 Lambda kappa (T / theta - (1 - e^{-theta T}) / theta^2) with
kappa = n beta (2 - n) / (2 (1 - n)) and theta = beta (1 - n).
In a single-photon detector the children are afterpulses: every detection can
trigger further counts, and a pixel's count is the CPP of primary detections
with Borel cluster sizes.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def hawkes_ogata(mu: float, n: float, beta: float, T: float, rng: np.random.Generator) -> np.ndarray:
    """Event times on [0, T] by Ogata's thinning (exponential kernel, empty history)."""
    t, excite = 0.0, 0.0                 # excite = sum_i n beta e^{-beta (t - tau_i)} at time t
    out = []
    while True:
        lam_bar = mu + excite
        w = rng.exponential(1.0 / lam_bar)
        t += w
        if t > T:
            break
        excite *= np.exp(-beta * w)
        if rng.random() * lam_bar <= mu + excite:
            out.append(t)
            excite += n * beta
    return np.array(out)


def hawkes_branching(mu: float, n: float, beta: float, T: float, rng: np.random.Generator,
                     return_generation: bool = False):
    """Event times on [0, T] from the cluster representation (immigrants and their offspring)."""
    gen = np.sort(rng.uniform(0.0, T, rng.poisson(mu * T)))
    times, level = [gen], [np.zeros(gen.size, dtype=np.int64)]
    g = 0
    while gen.size:
        g += 1
        k = rng.poisson(n, gen.size)
        child = np.repeat(gen, k) + rng.exponential(1.0 / beta, int(k.sum()))
        gen = child[child <= T]
        times.append(gen)
        level.append(np.full(gen.size, g))
    t = np.concatenate(times)
    order = np.argsort(t)
    return (t[order], np.concatenate(level)[order]) if return_generation else t[order]


def hawkes_intensity(times: np.ndarray, mu: float, n: float, beta: float, grid: np.ndarray) -> np.ndarray:
    lam = np.full(grid.size, mu)
    for tau in times:
        m = grid > tau
        lam[m] += n * beta * np.exp(-beta * (grid[m] - tau))
    return lam


def stationary_rate(mu: float, n: float) -> float:
    return mu / (1.0 - n)


def count_variance(mu: float, n: float, beta: float, T: float) -> float:
    """Var N(T) of the stationary Hawkes process with an exponential kernel."""
    L = stationary_rate(mu, n)
    kappa = n * beta * (2.0 - n) / (2.0 * (1.0 - n))
    th = beta * (1.0 - n)
    return L * T + 2.0 * L * kappa * (T / th - (1.0 - np.exp(-th * T)) / th ** 2)


def borel_pmf(k: np.ndarray, n: float) -> np.ndarray:
    k = np.asarray(k, dtype=np.float64)
    with np.errstate(divide="ignore"):
        return np.where(k >= 1, np.exp(-n * k + (k - 1) * np.log(n * k) - gammaln(k + 1)), 0.0)


def borel_cluster_sizes(n: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """Total progeny (the ancestor included) of Galton-Watson trees with Poisson(n) offspring."""
    total = np.ones(size, dtype=np.int64)
    cur = np.ones(size, dtype=np.int64)
    while cur.any():
        cur = rng.poisson(n * cur)
        total += cur
    return total


def afterpulse_counts(primary_mean, n: float, rng: np.random.Generator) -> np.ndarray:
    """Counts of a pixel whose primary detections (Poisson) each start a Borel cluster of afterpulses."""
    N = rng.poisson(np.asarray(primary_mean, dtype=np.float64))
    total = N.copy()
    cur = N.copy()
    while cur.any():
        cur = rng.poisson(n * cur)
        total = total + cur
    return total.astype(np.float64)
