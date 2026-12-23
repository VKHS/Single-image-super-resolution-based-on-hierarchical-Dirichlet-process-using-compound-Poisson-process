"""The exact posterior of the HDP-CPP for short sequences, by enumeration (docs/11, Sect. 11.4, Theorem 10).

With every parameter integrated out, a path (segments with states) has the posterior weight

    E_beta[ beta_{z_1} prod_j prod_{k != j} (alpha beta_k)^(n_jk) / (alpha (1 - beta_j))^(n_j.) ]      transitions
    * prod_k NIG evidence of the observations of cluster k                                            emissions
    * prod_k evidence of the steps of cluster k (last segment censored)                               steps

((x)^(n) the rising factorial, beta ~ Dir(gamma/K, .., gamma/K)).  The expectation over beta is a (K - 1)-fold
Gauss-Jacobi quadrature in the stick-breaking coordinates and the concentrations alpha, gamma are integrated by
generalised Gauss-Laguerre quadrature, so for T <= 8 bins and K <= 4 states the posterior is known to about
1e-4 or better: the reference for the samplers (docs/12, E3).
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np
from scipy.special import betaln, gammaln, logsumexp, roots_genlaguerre, roots_jacobi
from scipy.stats import nbinom

from ..hdp import nig_log_evidence, nig_posterior


# ------------------------------------------------------------------------ enumeration
@lru_cache(maxsize=16)
def segmentations(T: int) -> tuple:
    """Start bins of the segments, for every subset of the T - 1 possible boundaries."""
    return tuple((0,) + tuple(t for t in range(1, T) if mask >> (t - 1) & 1) for mask in range(1 << (T - 1)))


@lru_cache(maxsize=64)
def label_patterns(m: int, K: int) -> tuple:
    """State sequences of m segments up to relabelling (first occurrences in order), neighbours different."""
    out = [(0,)]
    for _ in range(m - 1):
        out = [p + (k,) for p in out for k in range(min(max(p) + 2, K)) if k != p[-1]]
    return tuple(out)


# ------------------------------------------------------------------------ the three factors
def _beta_nodes(K: int, gamma: float, n: int):
    """Nodes (Q, K) and weights of beta ~ Dir(gamma/K, .., gamma/K)."""
    c = gamma / K
    xs, ws = [], []
    for i in range(K - 1):
        a, b = c, (K - 1 - i) * c
        x, w = roots_jacobi(n, b - 1.0, a - 1.0)
        xs.append(0.5 * (x + 1.0))
        ws.append(w / w.sum())
    B, W = [], []
    for idx in product(range(n), repeat=K - 1):
        rest, b, w = 1.0, [], 1.0
        for i, q in enumerate(idx):
            b.append(rest * xs[i][q])
            rest *= 1.0 - xs[i][q]
            w *= ws[i][q]
        B.append(b + [rest])
        W.append(w)
    return np.asarray(B), np.asarray(W)


def _transition_weight(pattern, K: int, alpha: float, B: np.ndarray, W: np.ndarray) -> float:
    n = np.zeros((K, K), dtype=int)
    for a, b in zip(pattern[:-1], pattern[1:]):
        n[a, b] += 1
    v = B[:, pattern[0]].copy()
    for j in range(K):
        nj = int(n[j].sum())
        if nj == 0:
            continue
        others = B.sum(axis=1) - B[:, j]
        for k in range(K):
            for q in range(n[j, k]):
                v *= alpha * B[:, k] + q
        for q in range(nj):
            v /= alpha * others + q
    return float(W @ v)


def _step_evidence(cfg, steps: list, censored: int | None) -> float:
    """log evidence of the steps n = d - 1 of one cluster; ``censored``: n of the right-censored last segment."""
    n = np.asarray(steps, dtype=np.float64)
    m, tot = n.size, float(n.sum())
    if cfg.duration == "poisson":
        a, b = cfg.a_lam, cfg.b_lam
        out = a * np.log(b) - gammaln(a) + gammaln(a + tot) - (a + tot) * np.log(b + m) - gammaln(n + 1).sum()
        if censored:
            out += nbinom.logsf(censored - 1, a + tot, (b + m) / (b + m + 1.0))
        return float(out)
    if cfg.duration == "geometric":
        return float(betaln(1.0 + m, 1.0 + tot + (censored or 0)))
    r = cfg.nb_shape
    lc = lambda q: gammaln(q + r) - gammaln(r) - gammaln(q + 1.0)
    out = lc(n).sum() + betaln(1.0 + r * m, 1.0 + tot)
    if censored:
        q = np.arange(censored, dtype=np.float64)
        below = np.exp(lc(q) + betaln(1.0 + r * (m + 1), 1.0 + tot + q) - betaln(1.0 + r * m, 1.0 + tot)).sum()
        out += np.log(max(1.0 - below, 1e-300))
    return float(out)


# ------------------------------------------------------------------------ the posterior
def posterior(cfg, st, nodes: int = 24, outer: int = 16) -> dict:
    """Exact posterior of the path under ``cfg`` (an ``HDPCPPConfig``) and the node statistics ``st``.

    Returns the boundary probabilities, the co-assignment matrix, E[mu_{z_t}], the law of the number of segments,
    E[alpha], E[gamma] and the log evidence.
    """
    T, K = st.T, cfg.K
    if cfg.resample_hyper:
        xa, wa = roots_genlaguerre(outer, cfg.a_alpha - 1.0)
        xg, wg = roots_genlaguerre(outer, cfg.a_gamma - 1.0)
        A, wa = xa / cfg.b_alpha, wa / wa.sum()
        G, wg = xg / cfg.b_gamma, wg / wg.sum()
    else:
        A, wa, G, wg = np.array([cfg.alpha]), np.ones(1), np.array([cfg.gamma]), np.ones(1)
    beta_nodes = [_beta_nodes(K, float(g), nodes) for g in G]
    trans: dict = {}

    def transition(pattern):
        if pattern not in trans:                             # (outer grid of alpha, gamma)
            trans[pattern] = np.array([[_transition_weight(pattern, K, float(a), *bn) for bn in beta_nodes] for a in A])
        return trans[pattern]

    cum = {k: np.concatenate([[0.0], np.cumsum(getattr(st, k))]) for k in ("n", "sw", "swy", "swyy", "slogw")}
    logw, bnd, z_all, mean, nseg, ea, eg = [], [], [], [], [], [], []
    ww = wa[:, None] * wg[None, :]
    for starts in segmentations(T):
        ends = starts[1:] + (T,)
        m = len(starts)
        for pat in label_patterns(m, K):
            S = max(pat) + 1
            lw, mu = 0.0, np.empty(S)
            for k in range(S):
                own = [i for i in range(m) if pat[i] == k]
                q = {c: sum(cum[c][ends[i]] - cum[c][starts[i]] for i in own) for c in cum}
                lw += float(nig_log_evidence(q["n"], q["sw"], q["swy"], q["swyy"], q["slogw"], cfg.m0, cfg.k0, cfg.a0,
                                             cfg.b0))
                mu[k] = nig_posterior(q["n"], q["sw"], q["swy"], q["swyy"], cfg.m0, cfg.k0, cfg.a0, cfg.b0)[1]
                steps = [ends[i] - starts[i] - 1 for i in own if i != m - 1]
                lw += _step_evidence(cfg, steps, ends[-1] - starts[-1] - 1 if pat[-1] == k else None)
            H = transition(pat) * ww
            tot = float(H.sum())
            # labels of the S clusters: K (K - 1) .. (K - S + 1) equivalent paths
            lw += np.log(tot) + sum(np.log(K - i) for i in range(S))
            z = np.empty(T, dtype=np.int64)
            for a, b, k in zip(starts, ends, pat):
                z[a:b] = k
            logw.append(lw)
            b = np.zeros(T)
            b[list(starts[1:])] = 1.0
            bnd.append(b)
            z_all.append(z)
            mean.append(mu[z])
            nseg.append(m)
            ea.append(float((H.sum(1) @ A) / tot))
            eg.append(float((H.sum(0) @ G) / tot))
    logw = np.asarray(logw)
    le = float(logsumexp(logw))
    p = np.exp(logw - le)
    Z = np.asarray(z_all)
    same = (Z[:, :, None] == Z[:, None, :]).astype(np.float64)
    return {"boundary": p @ np.asarray(bnd), "coassign": np.tensordot(p, same, axes=(0, 0)), "mean": p @ np.asarray(mean),
            "segments": np.bincount(np.asarray(nseg), weights=p, minlength=T + 1), "alpha": float(p @ np.asarray(ea)),
            "gamma": float(p @ np.asarray(eg)), "log_evidence": le, "paths": len(p), "weights": p, "z": Z}
