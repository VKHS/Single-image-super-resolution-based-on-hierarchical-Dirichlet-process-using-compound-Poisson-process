"""HDP-CPP: hierarchical Dirichlet process whose clusters are placed by a compound Poisson process.

This is the intra-scale model of the article (Sects. 2, Figs. 3, 5-7, Eqs. (2)-(13)):
the frequency-domain coefficients of the wavelet filter, read along the
frequency index ``t``, are tied to clusters, and "the Poisson steps of CPP's
lambda_k represent the distances between HMM states".

Generative model (weak-limit truncation with K atoms)
-----------------------------------------------------
    beta ~ Dir(gamma/K, .., gamma/K)                                  G0 ~ DP(gamma, H)
    pibar_j ~ Dir(alpha beta),  j = 1..K                              G_j | G0 ~ DP(alpha, G0), Eq. (6)
    pi_j = pibar_j with the self-transition removed, renormalised    (a new segment changes state)
    z^(1) ~ pi_0 = Dir(alpha beta);  z^(i+1) | z^(i) = j ~ pi_j        state of segment i
    d_i | z^(i) = k ~ 1 + Poisson(lambda_k),  lambda_k ~ Gamma(a_l, b_l)   segment length (CPP step)
    (mu_k, sigma2_k) ~ NIG(m0, k0, a0, b0)                            base measure H
    y_{jt} | z_t = k ~ N(mu_k, sigma2_k / w_{jt})                      every LR-HR pair j observes node t

so that the amplitude profile ``t -> mu_{z_t}`` is a compound Poisson path

    Y(t) = Y(0) + sum_{i=1}^{N(t)} D_i ,    D_i = mu_{z^(i+1)} - mu_{z^(i)} ,

N(t) counting the segment boundaries (a renewal process with Poisson steps)
and D_i the Gaussian jumps between cluster means - the CPP of the article,
``Y(n) = sum_{i=1}^{N(n)} D_i``.  It is a hierarchical Dirichlet process
hidden semi-Markov model with Poisson durations (Johnson and Willsky, JMLR
2013).  ``duration="geometric"`` replaces the Poisson steps by geometric ones;
the model is then an HDP-HMM (the intra-scale model of the earlier article),
which the ablation study uses for comparison.  ``duration="negbin"`` uses
negative-binomial steps d = 1 + NB(r_k, p_k) with mean 1 + lambda_k: shape
r = 1 is the geometric (HMM) step and r -> infinity the Poisson (CPP) step, so
the family connects the two models; with ``nb_learn_shape`` the shape r_k of
every cluster is sampled from a grid with p_k integrated out, and the data
choose between memoryless and CPP-like steps (docs/10_poisson_family.md,
Sects. 10.10 and 10.12).

Blocked Gibbs sweep (one "complete iteration", Fig. 2 training steps 8-9)
--------------------------------------------------------------------------
1. segmentation (all z_t and d_i jointly): backward messages of the
   explicit-duration model, forward sampling of segments            - clusters
2. emission parameters (mu_k, sigma2_k) from their NIG posteriors   - mixture parameters (mu, sigma)
3. CPP rates lambda_k | durations (Gamma-Poisson conjugacy; the
   right-censored last segment completed by a truncated draw)        - lambda rate of CPP
4. table counts of the Chinese restaurant franchise, then gamma and alpha
   with the weights integrated out                                   - hyper-parameters (alpha, G)
5. beta, pi_0 and pi_j                                               - G (the group measures)

Step 4 is exact for the weak-limit model (docs/11, Theorem 11).  A segment never returns to its own state, so row j
of the transitions has the likelihood Gamma(alpha (1 - beta_j)) / Gamma(alpha (1 - beta_j) + n_j) prod_k ..; with

    w_j ~ Beta(alpha (1 - beta_j), n_j),   L_j = -log w_j,   m_jj ~ Poisson(alpha beta_j L_j),
    m_jk ~ CRT(n_jk, alpha beta_k),  k != j,

(m_jj are the tables of the self-transitions that the semi-Markov chain skips) the conditionals are

    gamma ~ Gamma(a + sum_k m'_k, b + L_0),   m'_k ~ CRT(m_.k, gamma / K),   L_0 = -log Beta(gamma, m_..),
    beta  ~ Dir(gamma / K + m_.k),            alpha ~ Gamma(a + sum_jk m_jk, b + sum_j L_j) .

The weights are redrawn after the concentrations: a quantity that was integrated out has to be redrawn before
anything is conditioned on it (van Dyk and Park, 2008).

``exact_hyper=False`` keeps the update of release 1.0 - auxiliary counts of the skipped self-transitions with odds
clamped to 1e9, the number of occupied atoms for gamma, weights first and concentrations last - with which the
bundled models were trained.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import betainc, betaln, gammainc, gammaln
from scipy.stats import nbinom, poisson

from .hdp import (crt, dirichlet, dirichlet_log, gamma_variate, logsumexp, neg_log_beta, nig_posterior, poisson_variate,
                  sample_alpha, sample_gamma, sample_gamma_weak_limit, sample_log_categorical, sample_nig)

LOG2PI = float(np.log(2.0 * np.pi))


@dataclass
class HDPCPPConfig:
    K: int = 12                   # weak-limit truncation level
    alpha: float = 1.0            # group concentration (initial value)
    gamma: float = 1.0            # top-level concentration (initial value)
    m0: float = 0.5               # NIG base measure of the cluster means (normalised amplitudes)
    k0: float = 1e-3
    a0: float = 2.0
    b0: float = 4e-4
    a_lam: float = 1.0            # Gamma(a, b) prior of the CPP rates
    b_lam: float = 0.5
    a_alpha: float = 1.0
    b_alpha: float = 1.0
    a_gamma: float = 1.0
    b_gamma: float = 1.0
    duration: str = "poisson"     # "poisson" (HDP-CPP), "geometric" (HDP-HMM) or "negbin"
    nb_shape: float = 4.0         # shape r of the negative-binomial steps (1: geometric, -> inf: Poisson)
    nb_learn_shape: bool = False  # sample r_k from nb_shape_grid, p_k integrated out
    nb_shape_grid: tuple = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
    resample_hyper: bool = True
    exact_hyper: bool = True      # exact update of alpha, gamma and the weights (docs/11, Theorem 11);
    #                               False: the update of release 1.0


@dataclass
class HDPCPPState:
    beta: np.ndarray
    pi0: np.ndarray
    pibar: np.ndarray             # (K, K) group weights; exact_hyper: the law of the next state, zero diagonal
    mu: np.ndarray
    sig2: np.ndarray
    lam: np.ndarray               # CPP rates (mean segment length 1 + lambda)
    alpha: float
    gamma: float
    r: np.ndarray | None = None   # shapes of the negative-binomial steps (duration="negbin")

    @property
    def Pi(self) -> np.ndarray:
        P = self.pibar.copy()
        np.fill_diagonal(P, 0.0)
        s = P.sum(axis=1, keepdims=True)
        K = P.shape[0]
        P = np.where(s > 0, P / np.where(s > 0, s, 1.0), (1.0 - np.eye(K)) / max(K - 1, 1))
        return P

    def copy(self) -> "HDPCPPState":
        return HDPCPPState(self.beta.copy(), self.pi0.copy(), self.pibar.copy(), self.mu.copy(),
                           self.sig2.copy(), self.lam.copy(), self.alpha, self.gamma,
                           None if self.r is None else self.r.copy())


@dataclass
class SweepLog:
    n_states: list = field(default_factory=list)
    n_segments: list = field(default_factory=list)
    loglik: list = field(default_factory=list)
    alpha: list = field(default_factory=list)
    gamma: list = field(default_factory=list)


@dataclass
class NodeStats:
    """Sufficient statistics of the observations of every node (frequency bin)."""
    n: np.ndarray        # number of observations
    sw: np.ndarray       # sum of precision weights
    swy: np.ndarray
    swyy: np.ndarray
    slogw: np.ndarray

    @classmethod
    def from_data(cls, Y: np.ndarray, W: np.ndarray | None = None) -> "NodeStats":
        Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
        W = np.ones_like(Y) if W is None else np.atleast_2d(np.asarray(W, dtype=np.float64))
        on = W > 0                                       # weight 0: a missing observation
        return cls(on.sum(0).astype(np.float64), W.sum(0), (W * Y).sum(0),
                   (W * Y * Y).sum(0), np.log(np.where(on, W, 1.0)).sum(0))

    @property
    def T(self) -> int:
        return self.n.size


def segments_from_path(z: np.ndarray) -> list[tuple[int, int, int, bool]]:
    """Consecutive runs of a state path -> [(start, length, state, censored)]."""
    z = np.asarray(z)
    segs, t, T = [], 0, z.size
    while t < T:
        d = 1
        while t + d < T and z[t + d] == z[t]:
            d += 1
        segs.append((t, d, int(z[t]), t + d == T))
        t += d
    return segs


def path_from_segments(segs, T: int) -> np.ndarray:
    z = np.empty(T, dtype=np.int64)
    for (t, d, k, _c) in segs:
        z[t:t + d] = k
    return z


class HDPCPP:
    """Weak-limit HDP-CPP sampled with the blocked Gibbs sampler."""

    def __init__(self, cfg: HDPCPPConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        K = cfg.K
        self.state = HDPCPPState(
            beta=np.full(K, 1.0 / K), pi0=np.full(K, 1.0 / K),
            pibar=np.full((K, K), 1.0 / K), mu=np.full(K, cfg.m0),
            sig2=np.full(K, cfg.b0 / max(cfg.a0 - 1.0, 1e-3)),
            lam=np.full(K, cfg.a_lam / cfg.b_lam), alpha=cfg.alpha, gamma=cfg.gamma,
            r=np.full(K, float(cfg.nb_shape)))
        self.log = SweepLog()

    # ----------------------------------------------------------------- likelihoods
    def node_loglik(self, st: NodeStats) -> np.ndarray:
        """log p(y_{.t} | z_t = k) for every node and state -> (T, K)."""
        s = self.state
        mu, sig2 = s.mu[None, :], s.sig2[None, :]
        quad = st.swyy[:, None] - 2.0 * mu * st.swy[:, None] + mu * mu * st.sw[:, None]
        return (-0.5 * st.n[:, None] * (LOG2PI + np.log(sig2)) + 0.5 * st.slogw[:, None]
                - quad / (2.0 * sig2))

    def nb_p(self) -> np.ndarray:
        """Success probabilities p_k = r_k / (r_k + lambda_k) of the negative-binomial steps."""
        return self.state.r / (self.state.r + self.state.lam)

    def duration_tables(self, T: int):
        """log p_k(d) and log P(D_k >= d) for d = 0..T -> two (T+1, K) arrays."""
        lam = self.state.lam
        d = np.arange(T + 1, dtype=np.float64)[:, None]
        if self.cfg.duration == "negbin":
            r = self.state.r[None, :]
            p = self.nb_p()[None, :]
            n = d - 1.0
            nn = np.maximum(n, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                logp = np.where(n >= 0, gammaln(nn + r) - gammaln(r) - gammaln(nn + 1.0) + r * np.log(p)
                                + nn * np.log1p(-p), -np.inf)
                surv = np.where(n >= 1, betainc(np.maximum(n, 1.0), r, 1.0 - p), 1.0)
                logS = np.where(d >= 1, np.log(np.maximum(surv, 1e-300)), -np.inf)
        elif self.cfg.duration == "poisson":
            n = d - 1.0
            with np.errstate(divide="ignore", invalid="ignore"):
                logp = np.where(n >= 0, n * np.log(lam)[None, :] - lam[None, :] - gammaln(np.maximum(n, 0) + 1.0),
                                -np.inf)
                surv = np.where(n >= 1, gammainc(np.maximum(n, 1.0), lam[None, :]), 1.0)
                logS = np.where(d >= 1, np.log(np.maximum(surv, 1e-300)), -np.inf)
        else:
            p = 1.0 / (1.0 + lam)[None, :]
            with np.errstate(divide="ignore"):
                logp = np.where(d >= 1, np.log(p) + (d - 1.0) * np.log1p(-p), -np.inf)
                logS = np.where(d >= 1, (d - 1.0) * np.log1p(-p), -np.inf)
        return logp, logS

    # ---------------------------------------------------------------- segmentation
    def backward(self, ell: np.ndarray):
        """Messages of the explicit-duration model.

        Bstar[t, k] = log p(y_{t:T} | a segment in state k starts at t)
        B[t, k]     = log p(y_{t:T} | the segment that ended at t - 1 was in state k)
        """
        T, K = ell.shape
        Lc = np.vstack([np.zeros((1, K)), np.cumsum(ell, axis=0)])
        logp, logS = self.duration_tables(T)
        with np.errstate(divide="ignore"):
            logPi = np.log(self.state.Pi)
        B = np.zeros((T + 1, K))
        Bstar = np.full((T, K), -np.inf)
        for t in range(T - 1, -1, -1):
            D = T - t
            dur = logp[1:D + 1].copy()
            dur[D - 1] = logS[D]
            Bstar[t] = logsumexp(dur + (Lc[t + 1:T + 1] - Lc[t]) + B[t + 1:T + 1], axis=0)
            if t > 0:
                B[t] = logsumexp(logPi + Bstar[t][None, :], axis=1)
        return Lc, logp, logS, Bstar, B

    def sample_segments(self, ell: np.ndarray):
        T, K = ell.shape
        Lc, logp, logS, Bstar, B = self.backward(ell)
        with np.errstate(divide="ignore"):
            logPi = np.log(self.state.Pi)
            logpi0 = np.log(self.state.pi0)
        segs, t, prev = [], 0, -1
        while t < T:
            lp = (logpi0 if prev < 0 else logPi[prev]) + Bstar[t]
            k = sample_log_categorical(self.rng, lp)
            D = T - t
            dur = logp[1:D + 1, k].copy()
            dur[D - 1] = logS[D, k]
            lpd = dur + (Lc[t + 1:T + 1, k] - Lc[t, k]) + B[t + 1:T + 1, k]
            d = sample_log_categorical(self.rng, lpd) + 1
            segs.append((t, d, k, t + d == T))
            t += d
            prev = k
        return segs

    # ------------------------------------------------------------------- updates
    def _complete_duration(self, d_obs: int, k: int) -> int:
        """Total length of a right-censored segment, drawn given that it is >= d_obs."""
        lam = self.state.lam[k]
        if self.cfg.duration in ("poisson", "negbin"):
            law = poisson(lam) if self.cfg.duration == "poisson" else nbinom(self.state.r[k], self.nb_p()[k])
            n0 = d_obs - 1
            lo = law.cdf(n0 - 1) if n0 > 0 else 0.0
            u = lo + (1.0 - lo) * self.rng.random()
            n = int(law.ppf(min(u, 1.0 - 1e-12)))
            return max(n, n0) + 1
        p = 1.0 / (1.0 + lam)
        return d_obs + int(self.rng.geometric(p)) - 1

    def sample_params(self, st: NodeStats, segs) -> None:
        cfg, s, rng = self.cfg, self.state, self.rng
        K = cfg.K
        z = path_from_segments(segs, st.T)
        # mixture parameters (mu_k, sigma2_k)
        n = np.bincount(z, weights=st.n, minlength=K)
        sw = np.bincount(z, weights=st.sw, minlength=K)
        swy = np.bincount(z, weights=st.swy, minlength=K)
        swyy = np.bincount(z, weights=st.swyy, minlength=K)
        s.mu, s.sig2 = sample_nig(rng, n, sw, swy, swyy, cfg.m0, cfg.k0, cfg.a0, cfg.b0)
        # CPP rates
        nseg = np.zeros(K)
        sumn = np.zeros(K)
        steps = [[] for _ in range(K)]
        for (t, d, k, cens) in segs:
            dd = self._complete_duration(d, k) if cens else d
            nseg[k] += 1.0
            sumn[k] += dd - 1.0
            steps[k].append(dd - 1.0)
        if cfg.duration == "poisson":
            s.lam = rng.gamma(cfg.a_lam + sumn) / (cfg.b_lam + nseg)
        elif cfg.duration == "negbin":
            if cfg.nb_learn_shape:
                s.r = self._sample_nb_shapes(steps, nseg, sumn)
            p = rng.beta(1.0 + s.r * nseg, 1.0 + sumn)
            s.lam = s.r * (1.0 - p) / np.maximum(p, 1e-12)
        else:
            p = rng.beta(1.0 + nseg, 1.0 + sumn)
            s.lam = (1.0 - p) / np.maximum(p, 1e-12)
        s.lam = np.maximum(s.lam, 1e-6)
        # transitions; row 0 of the counts is the initial state
        counts = np.zeros((K + 1, K))
        counts[0, segs[0][2]] = 1.0
        for a, b in zip(segs[:-1], segs[1:]):
            counts[1 + a[2], b[2]] += 1.0
        if cfg.exact_hyper:
            self._sample_weights(counts)
        else:
            self._sample_weights_v1(counts)

    def _sample_weights(self, counts: np.ndarray) -> None:
        """Tables, gamma, alpha, then beta, pi_0 and pi_j (exact, docs/11, Theorem 11)."""
        cfg, s, rng, K = self.cfg, self.state, self.rng, self.cfg.K
        first, n = counts[0], counts[1:]
        dep = n.sum(axis=1)
        L = np.zeros(K)
        for j in np.flatnonzero(dep > 0):
            L[j] = neg_log_beta(rng, s.alpha * float(np.delete(s.beta, j).sum()), dep[j])
        m = crt(rng, n, s.alpha * s.beta[None, :])               # n has a zero diagonal
        m[np.diag_indices(K)] = poisson_variate(rng, s.alpha * s.beta * L)
        tables = first + m.sum(axis=0)                           # the first segment opens one table of its state
        if cfg.resample_hyper:
            s.gamma = sample_gamma_weak_limit(rng, s.gamma, tables, cfg.a_gamma, cfg.b_gamma)
            s.alpha = float(gamma_variate(rng, cfg.a_alpha + m.sum()) / (cfg.b_alpha + L.sum()))
        s.beta = dirichlet_log(rng, s.gamma / K + tables)
        s.pi0 = dirichlet_log(rng, s.alpha * s.beta + first)
        s.pibar = np.zeros((K, K))
        for j in range(K):
            other = np.arange(K) != j
            if K > 1:
                s.pibar[j, other] = dirichlet_log(rng, (s.alpha * s.beta + n[j])[other])

    def _sample_weights_v1(self, counts: np.ndarray) -> None:
        """The update of release 1.0: weights first, concentrations last (kept to reproduce the bundled models)."""
        cfg, s, rng, K = self.cfg, self.state, self.rng, self.cfg.K
        n0, ntr = counts[0], counts[1:]
        dep = ntr.sum(axis=1)
        rho = np.zeros(K)
        for j in np.flatnonzero(dep > 0):
            pjj = min(max(s.pibar[j, j], 1e-12), 1.0 - 1e-9)
            rho[j] = rng.negative_binomial(int(dep[j]), 1.0 - pjj)
        aug = ntr + np.diag(rho)
        counts = np.vstack([n0[None, :], aug])
        m = crt(rng, counts, s.alpha * s.beta[None, :])
        s.beta = dirichlet(rng, s.gamma / K + m.sum(axis=0))
        s.pi0 = dirichlet(rng, s.alpha * s.beta + n0)
        for j in range(K):
            s.pibar[j] = dirichlet(rng, s.alpha * s.beta + aug[j])
        if cfg.resample_hyper:
            s.alpha = sample_alpha(rng, s.alpha, counts.sum(axis=1), float(m.sum()), cfg.a_alpha, cfg.b_alpha)
            s.gamma = sample_gamma(rng, s.gamma, float(m.sum()), float(np.count_nonzero(m.sum(axis=0) > 0)),
                                   cfg.a_gamma, cfg.b_gamma)

    def _sample_nb_shapes(self, steps, nseg, sumn) -> np.ndarray:
        """r_k | steps of cluster k on the grid, with p_k ~ Beta(1, 1) integrated out.

            p(r | n_1..n_m) ∝ prod_i C(n_i + r - 1, n_i) B(1 + r m, 1 + sum_i n_i)
        """
        grid = np.asarray(self.cfg.nb_shape_grid, dtype=np.float64)
        out = np.empty(len(steps))
        for k, nk in enumerate(steps):
            nk = np.asarray(nk, dtype=np.float64)
            lw = (gammaln(nk[None, :] + grid[:, None]) - gammaln(grid[:, None])
                  - gammaln(nk[None, :] + 1.0)).sum(axis=1) if nk.size else np.zeros(grid.size)
            lw = lw + betaln(1.0 + grid * nseg[k], 1.0 + sumn[k])
            out[k] = grid[sample_log_categorical(self.rng, lw)]
        return out

    def sweep(self, st: NodeStats):
        """One blocked Gibbs sweep; returns the sampled segments."""
        ell = self.node_loglik(st)
        segs = self.sample_segments(ell)
        z = path_from_segments(segs, st.T)
        self.log.loglik.append(float(ell[np.arange(st.T), z].sum()))
        self.sample_params(st, segs)
        self.log.n_states.append(int(np.unique(z).size))
        self.log.n_segments.append(len(segs))
        self.log.alpha.append(self.state.alpha)
        self.log.gamma.append(self.state.gamma)
        return segs

    # ------------------------------------------------------------ initialisation
    def init_from_path(self, st: NodeStats, z: np.ndarray) -> None:
        """Deterministic initialisation from a hard path (posterior means, smoothed counts)."""
        cfg, s = self.cfg, self.state
        K = cfg.K
        z = np.asarray(z, dtype=np.int64)
        n = np.bincount(z, weights=st.n, minlength=K)
        sw = np.bincount(z, weights=st.sw, minlength=K)
        swy = np.bincount(z, weights=st.swy, minlength=K)
        swyy = np.bincount(z, weights=st.swyy, minlength=K)
        kn, mn, an, bn = nig_posterior(n, sw, swy, swyy, cfg.m0, cfg.k0, cfg.a0, cfg.b0)
        used = n > 0
        s.mu = np.where(used, mn, cfg.m0)
        s.sig2 = np.where(used, bn / np.maximum(an - 1.0, 1e-3), cfg.b0 / max(cfg.a0 - 1.0, 1e-3))
        segs = segments_from_path(z)
        nseg = np.bincount([g[2] for g in segs], minlength=K).astype(float)
        sumn = np.bincount([g[2] for g in segs], weights=[g[1] - 1.0 for g in segs], minlength=K)
        s.lam = np.where(nseg > 0, (cfg.a_lam + sumn) / (cfg.b_lam + nseg), cfg.a_lam / cfg.b_lam)
        ntr = np.ones((K, K))
        for a, b in zip(segs[:-1], segs[1:]):
            ntr[a[2], b[2]] += 1.0
        np.fill_diagonal(ntr, 1.0)
        s.pibar = ntr / ntr.sum(axis=1, keepdims=True)
        n0 = np.ones(K)
        n0[segs[0][2]] += 1.0
        s.pi0 = n0 / n0.sum()
        occ = np.bincount(z, minlength=K).astype(float)
        s.beta = (occ + s.gamma / K) / (occ + s.gamma / K).sum()

    def crp_seat(self, y: np.ndarray, Y_seed: np.ndarray, z_seed: np.ndarray) -> np.ndarray:
        """Seat new observations one at a time with the CRP conditionals, Eqs. (10)-(13).

            P(z_i = k | z_-i) ∝ n_k / (n + alpha) N(y_i; m_k, v_k)     existing cluster
            P(z_i = new | z_-i) ∝ alpha / (n + alpha) N(y_i; m0, v0)    added cluster

        with the conjugate posterior mean m_k = (k0 m0 + n_k ybar_k) / (k0 + n_k);
        Eq. (12)-(13) of the article are the case m0 = 0, k0 = 1, unit variances.
        """
        cfg, s = self.cfg, self.state
        K = cfg.K
        cnt = np.bincount(z_seed, minlength=K).astype(np.float64)
        sy = np.bincount(z_seed, weights=Y_seed, minlength=K)
        prior_var = cfg.b0 / max(cfg.a0 - 1.0, 1e-3)
        out = np.empty(y.size, dtype=np.int64)
        for i, x in enumerate(np.asarray(y, dtype=np.float64)):
            ntot = cnt.sum()
            occ = cnt > 0
            kn = cfg.k0 + cnt
            mk = (cfg.k0 * cfg.m0 + sy) / kn
            vk = s.sig2 * (1.0 + 1.0 / kn)
            lw = np.full(K, -np.inf)
            lw[occ] = (np.log(cnt[occ] / (ntot + s.alpha)) - 0.5 * np.log(2 * np.pi * vk[occ])
                       - 0.5 * (x - mk[occ]) ** 2 / vk[occ])
            free = np.flatnonzero(~occ)
            if free.size:
                v0 = prior_var * (1.0 + 1.0 / cfg.k0)
                lw[free[0]] = (np.log(s.alpha / (ntot + s.alpha)) - 0.5 * np.log(2 * np.pi * v0)
                               - 0.5 * (x - cfg.m0) ** 2 / v0)
            k = sample_log_categorical(self.rng, lw)
            out[i] = k
            cnt[k] += 1.0
            sy[k] += x
        return out

    def snapshot(self) -> HDPCPPState:
        return self.state.copy()
