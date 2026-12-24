"""Inter-scale phase: an HDP mixture of Gaussian operators that predicts the level-0 sub-bands.

"In the subsequent phase, the method addresses the inter-scale dependence
between two MRA levels by employing the HDP" (Sect. 2); "a mixture model
consisting of Gaussian operators, capable of adjusting the count of clusters,
was employed to capture the inter-scale dependencies"; "the primary foundation
of the HDP involves a single prior distribution and two distinct sets of data".

Scale relations (the two data sets of the HDP)
-----------------------------------------------
A relation pairs a *fine* image F with its *coarse* image C (the LL sub-band
of F divided by s).  The LL path reconstructs ``WZP_s(C)``; the residual
``F - WZP_s(C)`` is carried by the detail sub-bands of F, which the relation
predicts from the neighbourhood of every coarse pixel:

    relation 1->0 (group 0):  F = HR image Y,  C = LR image X       (gallery pairs; the task)
    relation 2->1 (group 1):  F = LR image X,  C = LL_1(X) / s      (inside every LR image)

Relation 2->1 is observable from the LR image alone through its two-level
decomposition; the HDP ties it to relation 1->0 by sharing the operators.

Model (weak-limit truncation with K atoms)
------------------------------------------
For coarse pixel i of group g with mean-removed patch p_i (P x P), gating
features f_i = [p_i / (|p_i| + eps), log(eps + |p_i|)] (standardised) and
regressors x_i = [p_i, 1]:

    beta ~ Dir(gamma/K),  pi_g ~ Dir(alpha beta)                      HDP over the two relations
    z_i | g ~ pi_g                                                     latent state of the finer scale
    f_i | z = k ~ N(m_k, diag v_k)                                     observed coarse-scale pattern
    w_ib | x_i, z = k ~ N(x_i^T b_kb, s2_kb),  b = 1..s^2-1            Gaussian operator per sub-band
    (b_kb, s2_kb) ~ NIG(0, lam0 I, c0, d0),  (m_kd, v_kd) ~ NG(0, kf0, af0, bf0)

w_ib are the level-0 sub-band coefficients of the residual (least-squares
coefficients of the detail synthesis, so that the targets stay correct when
the learned filter bank is not a tight frame).  Prediction is Bayesian model
averaging over the kept posterior samples, with the gating of group 0:

    w_hat_ib = (1/S) sum_s sum_k P_s(k | f_i) x_i^T b_kb^(s),   P_s(k | f) ∝ pi_0k N(f; m_k, v_k).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.cluster.vq import kmeans2

from .dwt import detail_analysis, detail_keys, detail_synthesis, wzp
from .hdp import (crt, dirichlet, dirichlet_log, sample_alpha, sample_gamma, sample_gamma_weak_limit,
                  sample_rows_log_categorical)

LOG2PI = float(np.log(2.0 * np.pi))


# --------------------------------------------------------------------------- data
def fit_detail_targets(R: np.ndarray, bank, scale: int, iters: int = 20) -> dict:
    """Least-squares detail coefficients T: min ||R - S_det(T)||^2 by conjugate gradients.

    Starts from the analysis coefficients (the exact answer for a tight frame).
    """
    keys = detail_keys(scale)
    shp = (R.shape[0] // scale, R.shape[1] // scale)
    n = shp[0] * shp[1]

    def pack(T):
        return np.concatenate([T[k].ravel() for k in keys])

    def unpack(v):
        return {k: v[i * n:(i + 1) * n].reshape(shp) for i, k in enumerate(keys)}

    def A(img):
        return pack(detail_analysis(img, bank, scale))

    def S(v):
        return detail_synthesis(unpack(v), bank, scale, R.shape)

    b = A(R)
    x = b.copy()
    if iters <= 0:
        return unpack(x)
    r = b - A(S(x))
    p = r.copy()
    rs = float(r @ r)
    for _ in range(iters):
        if rs <= 1e-20:
            break
        Ap = A(S(p))
        al = rs / float(p @ Ap)
        x += al * p
        r -= al * Ap
        rsn = float(r @ r)
        p = r + (rsn / rs) * p
        rs = rsn
    return unpack(x)


def patches(C: np.ndarray, P: int) -> np.ndarray:
    """Mean-removed P x P neighbourhood of every pixel (symmetric border) -> (N, P*P)."""
    return next(iter_patches(C, P, C.size))


def iter_patches(C: np.ndarray, P: int, chunk: int):
    """The rows of ``patches(C, P)``, ``chunk`` pixels at a time."""
    off = np.arange(P) - P // 2
    Cp = np.pad(np.asarray(C, dtype=np.float64), P, mode="symmetric")
    Cc = C.shape[1]
    for i0 in range(0, C.size, chunk):
        r, c = np.divmod(np.arange(i0, min(i0 + chunk, C.size)), Cc)
        Z = np.stack([Cp[r + P + dy, c + P + dx] for dy in off for dx in off], axis=-1)
        yield Z - Z.mean(axis=1, keepdims=True)


def coarse_of(F: np.ndarray, h, scale: int) -> np.ndarray:
    """Coarse image of F: its LL sub-band divided by s."""
    from .dwt import analysis_matrix
    Ar = analysis_matrix(h, F.shape[0], scale)
    Ac = analysis_matrix(h, F.shape[1], scale)
    return np.asarray(Ar @ np.asarray(Ac @ F.T).T) / scale


def relation_data(F: np.ndarray, C: np.ndarray, h, bank, scale: int, P: int, cg_iters: int):
    """(patches, targets (N, nb), base) of one relation."""
    base = wzp(C, h, scale)
    T = fit_detail_targets(F - base, bank, scale, cg_iters)
    keys = detail_keys(scale)
    W = np.stack([T[k].ravel() for k in keys], axis=1)
    return patches(C, P), W, base


# --------------------------------------------------------------------------- model
@dataclass
class InterscaleConfig:
    K: int = 32                     # weak-limit truncation
    patch: int = 5                  # P x P coarse neighbourhood
    eps: float = 4.0                # grey levels: patch-norm floor of the gating pattern
    n_per_relation: int = 200000    # training pixels drawn per relation (all of them for J = 28, x3)
    relations: tuple = ("10", "21")
    sweeps: int = 120
    burn_in: int = 60
    keep: int = 4                   # posterior samples kept for prediction
    cg_iters: int = 20
    alpha: float = 1.0
    gamma: float = 1.0
    lam0: float = 1.0               # prior precision of the operators (normalised units)
    c0: float = 2.0
    d0: float = 0.02
    kf0: float = 0.01
    af0: float = 2.0
    bf0: float = 0.5
    resample_hyper: bool = True
    exact_hyper: bool = True        # concentrations before the weights (docs/11, Theorem 11); False: release 1.0


@dataclass
class InterscaleSample:
    pi0: np.ndarray                 # (K,) weights of group 0 (relation 1->0)
    m: np.ndarray                   # (K, d)
    v: np.ndarray                   # (K, d)
    B: np.ndarray                   # (K, p, nb)
    s2: np.ndarray                  # (K, nb)


@dataclass
class InterscaleModel:
    scale: int
    patch: int
    eps: float
    f_mean: np.ndarray
    f_std: np.ndarray
    x_scale: float
    w_scale: float
    samples: list
    trace: dict = field(default_factory=dict)

    def features(self, Z: np.ndarray):
        nrm = np.linalg.norm(Z, axis=1, keepdims=True)
        F = np.hstack([Z / (nrm + self.eps), np.log(self.eps + nrm)])
        F = (F - self.f_mean) / self.f_std
        Xr = np.hstack([Z / self.x_scale, np.ones((Z.shape[0], 1))])
        return F, Xr

    def predict(self, C: np.ndarray, chunk: int = 40000) -> dict:
        """Level-0 detail sub-bands (coarse size) of the relation C -> F."""
        keys = detail_keys(self.scale)
        out = np.zeros((C.size, len(keys)))
        S = len(self.samples)
        for i0, Z in zip(range(0, C.size, chunk), iter_patches(C, self.patch, chunk)):
            Fc, Xc = self.features(Z)
            acc = np.zeros((Fc.shape[0], len(keys)))
            for smp in self.samples:
                lg = gating_loglik(Fc, smp.m, smp.v) + np.log(np.maximum(smp.pi0, 1e-300))[None, :]
                lg -= lg.max(axis=1, keepdims=True)
                Pk = np.exp(lg)
                Pk /= Pk.sum(axis=1, keepdims=True)
                K, p, nb = smp.B.shape
                pred = (Xc @ smp.B.transpose(1, 0, 2).reshape(p, K * nb)).reshape(-1, K, nb)
                acc += np.einsum("nk,nkb->nb", Pk, pred)
            out[i0:i0 + chunk] = acc / S
        out *= self.w_scale
        shp = C.shape
        return {k: out[:, i].reshape(shp) for i, k in enumerate(keys)}

    def to_arrays(self, prefix: str = "is_") -> dict:
        d = {f"{prefix}scale": self.scale, f"{prefix}patch": self.patch, f"{prefix}eps": self.eps,
             f"{prefix}f_mean": self.f_mean, f"{prefix}f_std": self.f_std,
             f"{prefix}x_scale": self.x_scale, f"{prefix}w_scale": self.w_scale,
             f"{prefix}pi0": np.stack([s.pi0 for s in self.samples]),
             f"{prefix}m": np.stack([s.m for s in self.samples]),
             f"{prefix}v": np.stack([s.v for s in self.samples]),
             f"{prefix}B": np.stack([s.B for s in self.samples]),
             f"{prefix}s2": np.stack([s.s2 for s in self.samples])}
        return d

    @classmethod
    def from_arrays(cls, d, prefix: str = "is_") -> "InterscaleModel":
        S = d[f"{prefix}pi0"].shape[0]
        samples = [InterscaleSample(d[f"{prefix}pi0"][i], d[f"{prefix}m"][i], d[f"{prefix}v"][i],
                                    d[f"{prefix}B"][i], d[f"{prefix}s2"][i]) for i in range(S)]
        return cls(int(d[f"{prefix}scale"]), int(d[f"{prefix}patch"]), float(d[f"{prefix}eps"]),
                   np.asarray(d[f"{prefix}f_mean"]), np.asarray(d[f"{prefix}f_std"]),
                   float(d[f"{prefix}x_scale"]), float(d[f"{prefix}w_scale"]), samples)


def gating_loglik(F: np.ndarray, m: np.ndarray, v: np.ndarray) -> np.ndarray:
    """sum_d log N(f_d; m_kd, v_kd) for every point and atom -> (N, K)."""
    iv = 1.0 / v
    return (-0.5 * (F * F) @ iv.T + F @ (m * iv).T
            - 0.5 * np.sum(m * m * iv + np.log(v), axis=1)[None, :] - 0.5 * F.shape[1] * LOG2PI)


def train_interscale(data, scale: int, cfg: InterscaleConfig, rng: np.random.Generator,
                     verbose: bool = False) -> InterscaleModel:
    """Blocked Gibbs sampling of the inter-scale HDP mixture.

    ``data`` is a list of (group, patches Z, targets W) arrays; group 0 is the
    relation 1->0 that prediction uses.
    """
    t0 = time.perf_counter()
    g = np.concatenate([np.full(Z.shape[0], grp, dtype=np.int64) for grp, Z, W in data])
    Z = np.vstack([Z for _, Z, _ in data])
    W = np.vstack([W for _, _, W in data])
    G = int(g.max()) + 1
    eps = cfg.eps
    nrm = np.linalg.norm(Z, axis=1, keepdims=True)
    Fraw = np.hstack([Z / (nrm + eps), np.log(eps + nrm)])
    f_mean, f_std = Fraw.mean(axis=0), Fraw.std(axis=0) + 1e-9
    F = (Fraw - f_mean) / f_std
    x_scale = float(np.sqrt(np.mean(Z * Z))) + 1e-9
    w_scale = float(np.sqrt(np.mean(W * W))) + 1e-9
    Xr = np.hstack([Z / x_scale, np.ones((Z.shape[0], 1))])
    Wn = W / w_scale
    N, d = F.shape
    p = Xr.shape[1]
    nb = Wn.shape[1]
    K = cfg.K

    # ---- initial assignment: k-means++ on the gating features with all K atoms; the sampler
    #      then keeps, empties or re-opens atoms (the count of clusters is inferred)
    sub = rng.choice(N, size=min(N, 20000), replace=False)
    cent, _ = kmeans2(F[sub], K, seed=int(rng.integers(1 << 30)), minit="++")
    z = np.empty(N, dtype=np.int64)
    for i0 in range(0, N, 50000):
        z[i0:i0 + 50000] = (((F[i0:i0 + 50000, None, :] - cent[None]) ** 2).sum(-1)).argmin(1)

    beta = np.full(K, 1.0 / K)
    pis = np.full((G, K), 1.0 / K)
    alpha, gamma = cfg.alpha, cfg.gamma
    m = np.zeros((K, d))
    v = np.ones((K, d))
    B = np.zeros((K, p, nb))
    s2 = np.ones((K, nb))
    kept = []
    trace = {"n_states": [], "alpha": [], "gamma": [], "loglik": []}
    keep_every = max(1, (cfg.sweeps - cfg.burn_in) // max(cfg.keep, 1))
    for it in range(cfg.sweeps):
        # ---- parameters given the assignment (empty atoms: prior draws)
        for k in range(K):
            sel = z == k
            nk = int(sel.sum())
            Fk = F[sel]
            # gating: Normal-Gamma per dimension
            sx = Fk.sum(axis=0)
            sxx = (Fk * Fk).sum(axis=0)
            kn = cfg.kf0 + nk
            mn = sx / kn
            an = cfg.af0 + 0.5 * nk
            bn = cfg.bf0 + 0.5 * np.maximum(sxx - kn * mn * mn, 0.0)
            v[k] = bn / rng.gamma(an, size=d)
            m[k] = mn + np.sqrt(v[k] / kn) * rng.standard_normal(d)
            # operators: NIG regression per sub-band, shared design matrix
            Xk = Xr[sel]
            Wk = Wn[sel]
            Ln = cfg.lam0 * np.eye(p) + Xk.T @ Xk
            Lc = np.linalg.cholesky(Ln)
            XtW = Xk.T @ Wk
            mu = np.linalg.solve(Ln, XtW)                       # (p, nb)
            cn = cfg.c0 + 0.5 * nk
            dn = cfg.d0 + 0.5 * np.maximum((Wk * Wk).sum(axis=0) - np.sum(XtW * mu, axis=0), 0.0)
            s2[k] = dn / rng.gamma(cn, size=nb)
            eps_n = rng.standard_normal((p, nb))
            B[k] = mu + np.linalg.solve(Lc.T, eps_n) * np.sqrt(s2[k])[None, :]
        # ---- assignment given the parameters
        lg = gating_loglik(F, m, v)
        pred = (Xr @ B.transpose(1, 0, 2).reshape(p, K * nb)).reshape(N, K, nb)
        res = Wn[:, None, :] - pred
        lr = -0.5 * np.sum(np.log(2 * np.pi * s2)[None, :, :] + res * res / s2[None, :, :], axis=2)
        logpost = lg + lr + np.log(np.maximum(pis[g], 1e-300))
        z = sample_rows_log_categorical(rng, logpost)
        trace["loglik"].append(float(np.sum(np.take_along_axis(lg + lr, z[:, None], axis=1))))
        # ---- weights: tables, beta, group weights
        counts = np.zeros((G, K))
        np.add.at(counts, (g, z), 1.0)
        mt = crt(rng, counts, alpha * beta[None, :])
        if cfg.exact_hyper:
            if cfg.resample_hyper:
                gamma = sample_gamma_weak_limit(rng, gamma, mt.sum(axis=0))
                alpha = sample_alpha(rng, alpha, counts.sum(axis=1), float(mt.sum()))
            beta = dirichlet_log(rng, gamma / K + mt.sum(axis=0))
            for gg in range(G):
                pis[gg] = dirichlet_log(rng, alpha * beta + counts[gg])
        else:
            beta = dirichlet(rng, gamma / K + mt.sum(axis=0))
            for gg in range(G):
                pis[gg] = dirichlet(rng, alpha * beta + counts[gg])
            if cfg.resample_hyper:
                alpha = sample_alpha(rng, alpha, counts.sum(axis=1), float(mt.sum()))
                gamma = sample_gamma(rng, gamma, float(mt.sum()), float(np.count_nonzero(mt.sum(axis=0) > 0)))
        trace["n_states"].append(int(np.unique(z).size))
        trace["alpha"].append(alpha)
        trace["gamma"].append(gamma)
        if it >= cfg.burn_in and (it - cfg.burn_in) % keep_every == 0 and len(kept) < cfg.keep:
            kept.append(InterscaleSample(pis[0].copy(), m.copy(), v.copy(), B.copy(), s2.copy()))
        if verbose and it % 20 == 0:
            print(f"    sweep {it:4d}: occupied {trace['n_states'][-1]:3d}, alpha {alpha:.2f}, gamma {gamma:.2f}")
    if not kept:
        kept.append(InterscaleSample(pis[0].copy(), m.copy(), v.copy(), B.copy(), s2.copy()))
    trace["seconds"] = time.perf_counter() - t0
    trace["occupancy"] = np.bincount(z, minlength=K)
    trace["group_occupancy"] = counts
    return InterscaleModel(scale, cfg.patch, eps, f_mean, f_std, x_scale, w_scale, kept, trace)


def collect_training_data(pairs, h, bank, scale: int, cfg: InterscaleConfig, rng: np.random.Generator):
    """Draw the training pixels of both relations from the gallery pairs."""
    per = {r: [] for r in cfg.relations}
    for X, Y in pairs:
        if "10" in cfg.relations:
            Z, W, _ = relation_data(Y, X, h, bank, scale, cfg.patch, cfg.cg_iters)
            per["10"].append((Z, W))
        if "21" in cfg.relations:
            C1 = coarse_of(X, h, scale)
            Z, W, _ = relation_data(X, C1, h, bank, scale, cfg.patch, cfg.cg_iters)
            per["21"].append((Z, W))
    data = []
    for gi, r in enumerate(cfg.relations):
        Z = np.vstack([a for a, _ in per[r]])
        W = np.vstack([b for _, b in per[r]])
        n = min(cfg.n_per_relation, Z.shape[0])
        idx = rng.choice(Z.shape[0], size=n, replace=False)
        data.append((0 if r == "10" else 1, Z[idx], W[idx]))
    # group 0 must be relation 1->0; with only relation 2->1 (ablation) it becomes group 0
    if all(grp == 1 for grp, _, _ in data):
        data = [(0, Z, W) for _, Z, W in data]
    return data


def oracle_details(Y: np.ndarray, X: np.ndarray, h, bank, scale: int, cg_iters: int = 20) -> dict:
    """True level-0 detail coefficients (least squares) - the bound of any detail predictor."""
    return fit_detail_targets(Y - wzp(X, h, scale), bank, scale, cg_iters)
