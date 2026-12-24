"""Shared machinery of the weak-limit hierarchical Dirichlet process.

* Normal-inverse-gamma (NIG) evidences and posterior draws (Gaussian clusters);
* Chinese-restaurant-table (CRT) counts of the Chinese restaurant franchise;
* auxiliary-variable updates of the concentrations alpha and gamma
  (Teh, Jordan, Beal and Blei, JASA 2006; Escobar and West 1995).

The weak-limit truncation keeps K atoms:

    beta ~ Dir(gamma/K, .., gamma/K),        pi_g ~ Dir(alpha beta)  for every group g,

which converges to the HDP, G0 ~ DP(gamma, H), G_g | G0 ~ DP(alpha, G0), as K grows.
"""

from __future__ import annotations

import math

import numpy as np

LOG2PI = math.log(2.0 * math.pi)


def nig_posterior(n, sw, swy, swyy, m0, k0, a0, b0):
    """Posterior (kn, mn, an, bn) of y_i ~ N(mu, sigma2 / w_i) under NIG(m0, k0, a0, b0).

    Vectorised over clusters: every argument may be an array.
    """
    kn = k0 + sw
    mn = (k0 * m0 + swy) / kn
    an = a0 + 0.5 * n
    bn = b0 + 0.5 * np.maximum(k0 * m0 * m0 + swyy - kn * mn * mn, 0.0)
    return kn, mn, an, bn


def nig_log_evidence(n, sw, swy, swyy, slogw, m0, k0, a0, b0):
    """log p(y_1..y_n) with mean and variance integrated out (weighted observations)."""
    n = np.asarray(n, dtype=np.float64)
    kn, mn, an, bn = nig_posterior(n, sw, swy, swyy, m0, k0, a0, b0)
    from scipy.special import gammaln
    out = (0.5 * slogw - 0.5 * n * LOG2PI + 0.5 * np.log(k0 / kn) + a0 * np.log(b0)
           - an * np.log(bn) + gammaln(an) - gammaln(a0))
    return np.where(n > 0, out, 0.0)


def sample_nig(rng: np.random.Generator, n, sw, swy, swyy, m0, k0, a0, b0):
    """Draw (mu_k, sigma2_k) for every cluster from its NIG posterior."""
    kn, mn, an, bn = nig_posterior(np.asarray(n, float), np.asarray(sw, float), np.asarray(swy, float),
                                   np.asarray(swyy, float), m0, k0, a0, b0)
    sig2 = bn / rng.gamma(an)
    mu = mn + np.sqrt(sig2 / kn) * rng.standard_normal(np.shape(mn))
    return mu, sig2


CRT_EXACT = 2000


def crt(rng: np.random.Generator, counts: np.ndarray, conc: np.ndarray) -> np.ndarray:
    """Chinese-restaurant-table counts m_jk ~ CRT(n_jk, alpha beta_k), vectorised.

    m = sum_{i=1}^{n} Bernoulli(c / (c + i - 1)).  The first ``CRT_EXACT``
    customers of a restaurant are drawn exactly; the remaining Bernoulli
    probabilities are below c / CRT_EXACT, and their sum is drawn as
    Poisson(c (psi(c + n) - psi(c + CRT_EXACT))) (needed when the auxiliary
    self-transition counts of the semi-Markov sampler are large).
    """
    from scipy.special import digamma
    counts = np.asarray(counts, dtype=np.float64)
    shape = counts.shape
    full = counts.ravel()
    c = np.broadcast_to(np.asarray(conc, dtype=np.float64), shape).ravel()
    reps = np.minimum(full, CRT_EXACT).astype(np.int64)
    total = int(reps.sum())
    m = np.zeros(full.size)
    if total > 0:
        cvec = np.maximum(np.repeat(c, reps), 1e-300)
        starts = np.repeat(np.cumsum(reps) - reps, reps)
        ivec = np.arange(total) - starts
        p = cvec / (cvec + ivec)
        owner = np.repeat(np.arange(reps.size), reps)
        m = np.bincount(owner, weights=(rng.random(total) < p).astype(np.float64), minlength=reps.size)
    big = full > CRT_EXACT
    if np.any(big):
        cb = np.maximum(c[big], 1e-12)
        lam = cb * (digamma(cb + full[big]) - digamma(cb + CRT_EXACT))
        m[big] += rng.poisson(np.maximum(lam, 0.0))
    return m.reshape(shape)


LARGE = 1e9     # A state with a tiny weight gets tables by the billion, up to 1e200.  The accept-reject tests of the usual
#                 generators then subtract huge numbers that are nearly equal, and rounding decides: another processor or
#                 mathematical library would draw another chain.  Beyond LARGE the two functions below need no such test.


def gamma_variate(rng: np.random.Generator, a) -> np.ndarray:
    """Gamma(a, 1) variates.  Beyond ``LARGE`` the proposal d (1 + z / sqrt(9 d))^3, d = a - 1/3, of Marsaglia and Tsang
    (2000), which their test accepts in all but one of 36 a cases, is taken as it is."""
    a = np.asarray(a, dtype=np.float64)
    big = a > LARGE
    out = rng.gamma(np.where(big, 1.0, a))
    if np.any(big):
        d = np.where(big, a, 1.0) - 1.0 / 3.0
        out = np.where(big, d * (1.0 + rng.standard_normal(a.shape) / np.sqrt(9.0 * d)) ** 3, out)
    return out


def log_gamma_variate(rng: np.random.Generator, a) -> np.ndarray:
    """Logarithm of a Gamma(a, 1) variate, G(a) = G(a + 1) U^(1/a).

    For a shape a << 1 the variate itself underflows (its median is about 2^(-1/a)); its logarithm does not.
    """
    a = np.maximum(np.asarray(a, dtype=np.float64), 1e-290)
    return np.log(gamma_variate(rng, a + 1.0)) + np.log1p(-rng.random(a.shape)) / a


def dirichlet_log(rng: np.random.Generator, conc: np.ndarray) -> np.ndarray:
    """Dirichlet draw from log-gamma variates: exact for any concentration > 0."""
    g = log_gamma_variate(rng, conc)
    p = np.exp(g - g.max())
    return p / p.sum()


def neg_log_beta(rng: np.random.Generator, a: float, b: float) -> float:
    """-log w for w ~ Beta(a, b), without underflow for small a or large b."""
    x, y = float(log_gamma_variate(rng, a)), float(log_gamma_variate(rng, b))
    return float(np.logaddexp(x, y) - x)


def poisson_variate(rng: np.random.Generator, mu) -> np.ndarray:
    """Poisson variates of any mean (as floats); beyond ``LARGE`` the normal limit with the correction for the skewness."""
    mu = np.asarray(mu, dtype=np.float64)
    big = mu > LARGE
    out = np.asarray(rng.poisson(np.where(big, 0.0, mu)), dtype=np.float64)
    if np.any(big):
        z = rng.standard_normal(mu.shape)
        out = np.where(big, np.floor(mu + np.sqrt(mu) * z + (z * z - 1.0) / 6.0 + 0.5), out)
    return out


def sample_alpha(rng: np.random.Generator, alpha: float, n_rest: np.ndarray, m_total: float,
                 a: float = 1.0, b: float = 1.0) -> float:
    """alpha | table counts, one auxiliary pair (w_r, s_r) per non-empty restaurant."""
    sum_logw, sum_s = 0.0, 0.0
    for nr in np.asarray(n_rest, dtype=np.float64):
        if nr > 0:
            w = rng.beta(alpha + 1.0, nr)
            sum_logw += math.log(max(w, 1e-300))
            sum_s += 1.0 if rng.random() < nr / (nr + alpha) else 0.0
    return float(rng.gamma(max(a + m_total - sum_s, 1e-3)) / (b - sum_logw))


def sample_gamma(rng: np.random.Generator, gamma: float, m_total: float, k_bar: float,
                 a: float = 1.0, b: float = 1.0) -> float:
    """gamma | number of dishes k_bar and tables m_total (Escobar-West mixture)."""
    if m_total <= 0:
        return float(rng.gamma(a) / b)
    eta = rng.beta(gamma + 1.0, m_total)
    rate = b - math.log(max(eta, 1e-300))
    odds = (a + k_bar - 1.0) / (m_total * rate)
    pi_eta = odds / (1.0 + odds)
    shape = a + k_bar - (0.0 if rng.random() < pi_eta else 1.0)
    return float(rng.gamma(max(shape, 1e-3)) / rate)


def sample_gamma_weak_limit(rng: np.random.Generator, gamma: float, m_k: np.ndarray, a: float = 1.0,
                            b: float = 1.0) -> float:
    """gamma | table counts m_k of the K atoms under beta ~ Dir(gamma/K, .., gamma/K), beta integrated out.

    The likelihood Gamma(gamma) / Gamma(gamma + M) prod_k Gamma(gamma/K + m_k) / Gamma(gamma/K) is that of
    second-level tables m'_k ~ CRT(m_k, gamma/K) and of w ~ Beta(gamma, M): given both it is proportional to
    gamma^(sum m'_k) w^gamma, so gamma ~ Gamma(a + sum m'_k, b - log w).  (Release 1.0 used the number of
    occupied atoms in place of sum m'_k, which is the limit K -> infinity.)
    """
    m_k = np.asarray(m_k, dtype=np.float64)
    tables = float(crt(rng, m_k, np.full(m_k.shape, gamma / m_k.size)).sum())
    return float(rng.gamma(a + tables) / (b + neg_log_beta(rng, gamma, float(m_k.sum()))))


def dirichlet(rng: np.random.Generator, conc: np.ndarray) -> np.ndarray:
    """Dirichlet draw that tolerates tiny concentrations."""
    g = rng.gamma(np.maximum(np.asarray(conc, dtype=np.float64), 1e-12))
    s = g.sum()
    if s <= 0 or not np.isfinite(s):
        g = np.zeros_like(g)
        g[int(np.argmax(conc))] = 1.0
        return g
    return g / s


def logsumexp(a: np.ndarray, axis=None) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    return np.squeeze(out, axis=axis) if axis is not None else out.item()


def sample_log_categorical(rng: np.random.Generator, logp: np.ndarray) -> int:
    p = np.exp(logp - np.max(logp))
    p /= p.sum()
    return int(np.searchsorted(np.cumsum(p), rng.random() * 1.0, side="right").clip(0, p.size - 1))


def sample_rows_log_categorical(rng: np.random.Generator, logp: np.ndarray) -> np.ndarray:
    """One categorical draw per row of a (N, K) matrix of log-probabilities."""
    p = np.exp(logp - logp.max(axis=1, keepdims=True))
    c = np.cumsum(p, axis=1)
    u = rng.random(p.shape[0])[:, None] * c[:, -1:]
    return np.minimum((c < u).sum(axis=1), p.shape[1] - 1)
