"""The Levy view: from the compound Poisson process to the Dirichlet process (scenario S8 of docs/10).

A Levy process with finite Levy measure nu is a compound Poisson process: jumps
arrive at rate nu(R) and have the law nu / nu(R).  The gamma process Gamma(t) has
the infinite Levy measure

    nu(dx) = a x^{-1} e^{-b x} dx ,  x > 0 ,      Gamma(t) ~ Gamma(shape a t, rate b),

so it is the limit of compound Poisson processes: the jumps larger than eps form
a CPP of rate a E1(b eps) (E1 the exponential integral) and the missing small
jumps have mean a t (1 - e^{-b eps}) / b -> 0.  The Ferguson-Klass series draws
the jumps of [0, t] in decreasing order: J_i = N^{-1}(Gamma_i), with N(x) =
a t E1(b x) the tail mass and Gamma_1 < Gamma_2 < .. the arrivals of a unit-rate
Poisson process; truncating at J_i > eps is exactly that CPP.

Normalising the jumps gives the Dirichlet process (Ferguson 1973):

    G = sum_i (J_i / sum_j J_j) delta_{theta_i},  theta_i ~ H  =>  G ~ DP(a, H),

the same law as stick-breaking (Sethuraman 1994) - with ranked weights the
Poisson-Dirichlet law PD(a).  Two closed forms check the construction:
E sum_i w_i^2 = 1 / (1 + a), and for a = 1 the expected largest weight is the
Golomb-Dickman constant 0.62433.  The weak-limit prior of the HDP-CPP,
beta ~ Dir(gamma/K, .., gamma/K), is the normalised gamma process observed on K
cells (beta_k = G_k / sum G, G_k ~ Gamma(gamma/K, 1)), with
E sum_k beta_k^2 = (gamma/K + 1) / (gamma + 1) -> 1 / (1 + gamma).
Both halves of the HDP-CPP are therefore Poisson constructions: the cluster
weights (a normalised CPP limit) and the cluster boundaries (Poisson steps).
"""

from __future__ import annotations

import numpy as np
from scipy.special import exp1

GOLOMB_DICKMAN = 0.6243299885435508


def exp1_inv(y: np.ndarray, iters: int = 60) -> np.ndarray:
    """x with E1(x) = y (y > 0), Newton's method in log x."""
    y = np.asarray(y, dtype=np.float64)
    x = np.where(y > 1.0, np.exp(-y - np.euler_gamma), np.maximum(-np.log(np.maximum(y, 1e-300)), 1e-3))
    lx = np.log(x)
    for _ in range(iters):
        x = np.exp(lx)
        # dE1/dlog x = -e^{-x}
        step = (exp1(x) - y) / np.exp(-x)
        lx = lx + np.clip(step, -5.0, 5.0)
    return np.exp(lx)


def gamma_process_jumps(a: float, b: float, t: float, eps: float, rng: np.random.Generator):
    """Jumps > eps of a gamma process on [0, t] (Ferguson-Klass) -> (times, sizes, decreasing)."""
    mass = a * t * exp1(b * eps)
    n = rng.poisson(mass)
    G = np.sort(rng.uniform(0.0, mass, n))            # arrivals of a unit-rate process below the mass
    J = exp1_inv(G / (a * t)) / b
    return rng.uniform(0.0, t, n), J


def gamma_process_value(a: float, b: float, t: float, eps: float, rng: np.random.Generator,
                        size: int, drift: bool = True) -> np.ndarray:
    """Gamma(t) from the CPP of jumps > eps (plus the mean of the small jumps when ``drift``)."""
    out = np.empty(size)
    small = a * t * (1.0 - np.exp(-b * eps)) / b if drift else 0.0
    for i in range(size):
        out[i] = gamma_process_jumps(a, b, t, eps, rng)[1].sum() + small
    return out


def cpp_rate(a: float, b: float, eps: float) -> float:
    """Rate of the jumps larger than eps: a E1(b eps)."""
    return float(a * exp1(b * eps))


def dp_weights_normalised_gamma(alpha: float, rng: np.random.Generator, eps: float = 1e-8) -> np.ndarray:
    """Ranked weights of a DP(alpha) from the normalised jumps of a gamma process (b = 1, t = 1)."""
    J = gamma_process_jumps(alpha, 1.0, 1.0, eps, rng)[1]
    return J / J.sum()


def dp_weights_stick_breaking(alpha: float, rng: np.random.Generator, tol: float = 1e-10) -> np.ndarray:
    """Weights of a DP(alpha) by stick breaking until the remaining stick is below tol."""
    w, rest = [], 1.0
    while rest > tol:
        v = rng.beta(1.0, alpha)
        w.append(rest * v)
        rest *= 1.0 - v
    return np.array(w)


def dirichlet_weak_limit(gamma: float, K: int, rng: np.random.Generator) -> np.ndarray:
    """beta ~ Dir(gamma/K, .., gamma/K) as normalised gamma increments of K cells."""
    G = rng.gamma(gamma / K, 1.0, K)
    return G / G.sum()


def expected_sum_sq_dp(alpha: float) -> float:
    return 1.0 / (1.0 + alpha)


def expected_sum_sq_weak_limit(gamma: float, K: int) -> float:
    return (gamma / K + 1.0) / (gamma + 1.0)


def expected_clusters_crp(alpha: float, n: int) -> float:
    """Expected number of occupied clusters after n customers of the Chinese restaurant process."""
    return float(np.sum(alpha / (alpha + np.arange(n))))


def crp_clusters(alpha: float, n: int, rng: np.random.Generator) -> int:
    """Number of tables after seating n customers (table i+1 opens with probability alpha / (alpha + i))."""
    return int(np.sum(rng.random(n) < alpha / (alpha + np.arange(n))))
