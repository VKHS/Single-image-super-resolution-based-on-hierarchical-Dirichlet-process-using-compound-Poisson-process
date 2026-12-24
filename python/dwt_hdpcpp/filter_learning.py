"""Learning the wavelet filter bank with the HDP-CPP (intra-scale phase, Fig. 2 training stage).

Per LR-HR pair ("image-bank" entry) j, processed sequentially:

1. **Highest-PSNR filter of the pair** (Fig. 2, steps 5-8).  The free
   frequency-domain coefficients of the half filter ``c`` maximise the PSNR of

        Y_hat(c) = A_c^T (s X_j) A_c            (LR image as the LL_0 sub-band, inverse DWT),

   found by Levenberg-Marquardt; ``Y_hat`` is bilinear in ``c`` so the
   Jacobian is exact.  The Gauss-Newton (Laplace) covariance gives the
   reliability of every coefficient: a smooth image says little about the
   high-frequency bins, and its estimate there gets a small weight.
2. **Frequency-domain coefficients** ``a_j = A_j / sqrt(s)`` of the free bins
   form the observation sequence of the HDP-CPP (central/passband
   coefficients large - blue state, marginal/stopband ones small - red).
3. **Blocked Gibbs sampling** of the HDP-CPP over all pairs seen so far
   (Fig. 2 step 9): one shared segmentation of the frequency axis ties the
   coefficients to clusters, the Poisson steps lambda_k set the distances
   between clusters, and the posterior means of the cluster values are
   averaged over the kept sweeps.
4. **Symmetrising** (step 10): the posterior amplitude is mapped back to a
   symmetric FIR filter (the free bins learned, DC and alias zeros enforced),
   which is the starting point of the next pair ("the algorithm considers the
   output as the initial distribution for the subsequent LR-HR image set").
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .dwt import analysis_matrix, wzp
from .filters import FilterSpec, daub8_start, two_state_seed
from .hdpcpp import HDPCPP, HDPCPPConfig, NodeStats, path_from_segments


# --------------------------------------------------------------------- per-pair fit
def _basis(spec: FilterSpec, n: int):
    out = []
    for m in range(spec.M):
        e = np.zeros(spec.M)
        e[m] = 1.0
        out.append(analysis_matrix(spec.half_to_full(e), n, spec.scale))
    return out


def wzp_and_jacobian(X: np.ndarray, spec: FilterSpec, c: np.ndarray):
    """Y_hat = A^T (s X) A and its Jacobian with respect to the half filter c -> (Y_hat, J)."""
    s = spec.scale
    h = spec.half_to_full(c)
    R, C = s * X.shape[0], s * X.shape[1]
    Ar = analysis_matrix(h, R, s)
    Ac = analysis_matrix(h, C, s)
    Xs = s * np.asarray(X, dtype=np.float64)
    P = np.asarray(Ac.T @ Xs.T).T          # (r, C) = Xs @ Ac
    Q = np.asarray(Ar.T @ Xs)              # (R, c)
    Yh = np.asarray(Ar.T @ P)
    Br, Bc = _basis(spec, R), _basis(spec, C)
    J = np.empty((R * C, spec.M))
    for m in range(spec.M):
        J[:, m] = (np.asarray(Br[m].T @ P) + np.asarray(Bc[m].T @ Q.T).T).ravel()
    return Yh, J


def laplace_covariance(JTJ: np.ndarray, sigma2: float, energy: float) -> np.ndarray:
    """sigma^2 (J^T J)^{-1}, with an infinite variance for coefficients about which the pair says nothing.

    An image without an edge has neither curvature nor residual: its precision is 0 / 0, and a pseudo-inverse alone
    would turn that into a variance of 0, an infinite weight.  ``energy``: squared norm of the HR image, which sets
    the scale of J^T J.
    """
    cov = sigma2 * np.linalg.pinv(JTJ)
    blind = np.diag(JTJ) <= 1e-12 * energy
    cov[blind, :] = 0.0
    cov[:, blind] = 0.0
    cov[blind, blind] = np.inf
    return cov


def polish(a: np.ndarray, normal_equations, largest: float = 1e-4, steps: int = 6) -> np.ndarray:
    """Gauss-Newton steps from a converged least-squares solution, without a test of the error.

    Close to the minimum the squared error changes by less than its own rounding error.  A test "is the error smaller?"
    is then decided by rounding, and the last digits of the solution (from the eighth on) differ from processor to
    processor; in the training that is enough to send the chain of the second phase on another path.  The gradient has
    no such limit: the steps shrink by a factor of about 100 until they reach 1e-14.  ``normal_equations(a)`` returns
    (J^T J, J^T r).  The first step must be small and every step smaller than the last, otherwise ``a`` stays.
    """
    last = largest
    for _ in range(steps):
        H, g = normal_equations(a)
        try:
            d = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:                    # a coefficient about which the image says nothing
            break
        size = float(np.max(np.abs(d)))
        if not size < 0.5 * last:
            break
        a, last = a + d, size
    return a


def lm_fit(X: np.ndarray, Y: np.ndarray, spec: FilterSpec, c0: np.ndarray, n_iter: int = 8,
           lam: float = 1e-3):
    """Levenberg-Marquardt highest-PSNR filter of one pair.

    The search runs over the free normalised amplitudes a_k = A_k / sqrt(s);
    DC and the alias zeros stay fixed.  Returns (c, sse, cov) with cov the
    Laplace covariance sigma^2 (J^T J)^{-1} of the free normalised amplitudes
    (``laplace_covariance``).
    """
    free = spec.free
    a = spec.normalised(c0)
    a_free = a[free].copy()
    G = spec.Dinv[:, free] * np.sqrt(spec.scale)        # dc / da_free

    def to_c(af):
        return spec.from_normalised(_fill(spec, af))

    c = to_c(a_free)
    Yh, Jc = wzp_and_jacobian(X, spec, c)
    J = Jc @ G
    r = (Y - Yh).ravel()
    E = float(r @ r)
    energy = float(np.sum(np.asarray(Y, dtype=np.float64) ** 2))
    if np.all(np.sum(J * J, axis=0) <= 1e-12 * energy):       # no edge in the image: every filter fits, keep c0
        return c, E, laplace_covariance(J.T @ J, 0.0, energy)
    for _ in range(n_iter):
        JTJ = J.T @ J
        g = J.T @ r
        Dg = np.diag(np.maximum(np.diag(JTJ), 1e-12))
        improved = False
        for _trial in range(12):
            delta = np.linalg.solve(JTJ + lam * Dg, g)
            an = a_free + delta
            rn = (Y - wzp(X, spec.half_to_full(to_c(an)), spec.scale)).ravel()
            En = float(rn @ rn)
            if En < E:
                a_free, E = an, En
                lam = max(lam / 3.0, 1e-12)
                improved = True
                break
            lam *= 4.0
        if not improved:
            break
        c = to_c(a_free)
        Yh, Jc = wzp_and_jacobian(X, spec, c)
        J = Jc @ G
        r = (Y - Yh).ravel()

    def normal_equations(af):
        nonlocal J, r
        Yh, Jc = wzp_and_jacobian(X, spec, to_c(af))
        J, r = Jc @ G, (Y - Yh).ravel()
        return J.T @ J, J.T @ r

    a_free = polish(a_free, normal_equations)
    E = min(E, float(r @ r))
    sigma2 = E / max(r.size - free.size, 1)
    return to_c(a_free), E, laplace_covariance(J.T @ J, sigma2, energy)


def _fill(spec: FilterSpec, a_free) -> np.ndarray:
    a = np.empty(spec.M)
    for k, v in spec.fixed.items():
        a[k] = v / np.sqrt(spec.scale)
    a[spec.free] = a_free
    return a


def pooled_lm(pairs, spec: FilterSpec, c0: np.ndarray, n_iter: int = 10) -> np.ndarray:
    """Least-squares filter over all pairs jointly (ablation baseline without the Bayesian model)."""
    free = spec.free
    G = spec.Dinv[:, free] * np.sqrt(spec.scale)
    a_free = spec.normalised(c0)[free].copy()
    to_c = lambda af: spec.from_normalised(_fill(spec, af))

    def total(af):
        h = spec.half_to_full(to_c(af))
        return sum(float(np.sum((Y - wzp(X, h, spec.scale)) ** 2)) for X, Y in pairs)

    E = total(a_free)
    lam = 1e-3
    for _ in range(n_iter):
        JTJ = np.zeros((free.size, free.size))
        g = np.zeros(free.size)
        for X, Y in pairs:
            Yh, Jc = wzp_and_jacobian(X, spec, to_c(a_free))
            Jm = Jc @ G
            r = (Y - Yh).ravel()
            JTJ += Jm.T @ Jm
            g += Jm.T @ r
        Dg = np.diag(np.maximum(np.diag(JTJ), 1e-12))
        improved = False
        for _trial in range(12):
            an = a_free + np.linalg.solve(JTJ + lam * Dg, g)
            En = total(an)
            if En < E:
                a_free, E = an, En
                lam = max(lam / 3.0, 1e-12)
                improved = True
                break
            lam *= 4.0
        if not improved:
            break
    return to_c(a_free)


# --------------------------------------------------------------------- sequential learning
@dataclass
class FilterLearningConfig:
    lm_iters: int = 8
    sweeps_per_pair: int = 8000          # article: posterior sampled 8000 times per iteration
    burn_in_frac: float = 0.5
    hdp: HDPCPPConfig = field(default_factory=HDPCPPConfig)
    method: str = "hdpcpp"               # "hdpcpp" | "pooled_ls" | "start"
    precision_weights: bool = True
    pair_variance: str = "own"            # residual variance in the Laplace precision of a pair: "own" (the method:
    #                                       aims at the highest mean PSNR) or "common" (one for all pairs: aims at
    #                                       the lowest pooled error; docs/11, Theorem 15 d)
    seed_blue: tuple = (9.0, 8.0)         # N_BLUE(9, 8): (mean, variance) on the 16-point grid
    seed_red: tuple = (9.0, 21.0)         # N_RED(9, 21)
    crp_init: bool = True                 # CRP seating of the first pair, Eqs. (10)-(13)
    engine: str = "python"                # "python" | "native": the pairs through their DCT statistics
    #                                       (theory.risk, Theorem 15) and the sweeps in C (dwt_hdpcpp.native)

    def release1(self) -> "FilterLearningConfig":
        """The concentration update of release 1.0, with which the bundled filters were trained."""
        self.hdp.exact_hyper = False
        return self


@dataclass
class FilterLearningResult:
    spec: FilterSpec
    c: np.ndarray                         # learned half filter
    c_start: np.ndarray                   # Daub-8 start
    pair_estimates: np.ndarray            # (J, M) highest-PSNR half filters
    pair_amplitudes: np.ndarray           # (J, M) their normalised amplitudes
    pair_variances: np.ndarray            # (J, T) Laplace variances of the free amplitudes
    posterior_amplitude: np.ndarray       # (J, M) posterior amplitude after each pair
    posterior_sd: np.ndarray              # (M,) posterior s.d. of the final amplitude
    boundary_prob: np.ndarray             # (T,) posterior probability that a segment starts at node t
    coassign: np.ndarray                  # (T, T) posterior probability that nodes t, t' share a cluster
    final_path: np.ndarray                # (T,) last sampled state path
    n_states_trace: list
    n_segments_trace: list
    loglik_trace: list
    alpha_trace: list
    gamma_trace: list
    lam_trace: list                       # CPP rates of the occupied states (every 10th sweep)
    final_state: object
    seconds: float


def _start_result(spec, c, c_start, J, t0):
    M, T = spec.M, spec.free.size
    return FilterLearningResult(spec, c, c_start, np.zeros((J, M)), np.zeros((J, M)), np.zeros((J, T)),
                                np.tile(spec.normalised(c), (max(J, 1), 1)), np.zeros(M), np.zeros(T),
                                np.eye(T), np.zeros(T, dtype=np.int64), [], [], [], [], [], [], None,
                                time.perf_counter() - t0)


def _pair_fit(X, Y, spec: FilterSpec, c0: np.ndarray, cfg: FilterLearningConfig):
    """Highest-PSNR half filter of one pair and the Laplace covariance of its free amplitudes."""
    if cfg.engine == "native":
        from .theory.risk import least_squares_filter, pair_statistics
        a, sse, cov = least_squares_filter(pair_statistics(X, Y, spec), spec, spec.normalised(c0))
        c = spec.from_normalised(a)
    else:
        c, sse, cov = lm_fit(X, Y, spec, c0, cfg.lm_iters)
    if cfg.pair_variance == "common":                    # (J^T J)^-1: the scale is common and drops out
        cov = cov / max(sse / max(np.size(Y) - spec.free.size, 1), 1e-300)
    return c, cov


def _chain_python(model: HDPCPP, st: NodeStats, n_sw: int, burn: int, lam_trace: list) -> dict:
    """``n_sw`` sweeps with ``HDPCPP.sweep``; posterior summaries of the node values after ``burn``."""
    T = st.T
    acc, acc2, bacc, cacc, cnt = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros((T, T)), 0
    for it in range(n_sw):
        segs = model.sweep(st)
        if it >= burn:
            z = path_from_segments(segs, T)
            a_s = model.state.mu[z]
            acc += a_s
            acc2 += a_s * a_s
            for (t, _d, _k, _c) in segs[1:]:
                bacc[t] += 1.0
            cacc += (z[:, None] == z[None, :])
            cnt += 1
        if it % 10 == 0:
            zz = path_from_segments(segs, T)
            lam_trace.append(model.state.lam[np.unique(zz)].tolist())
    mean = acc / cnt
    return {"mean": mean, "sd": np.sqrt(np.maximum(acc2 / cnt - mean ** 2, 0.0)), "boundary": bacc / cnt,
            "coassign": cacc / cnt, "path": path_from_segments(segs, T)}


def _chain_native(model: HDPCPP, st: NodeStats, n_sw: int, burn: int, lam_trace: list) -> dict:
    """The same chain with the C kernel (its own random numbers, seeded from the generator of the model)."""
    from . import native
    out = None
    for sweeps in (burn, n_sw - burn):
        if sweeps <= 0:
            continue
        out = native.run(model, st, sweeps, 0, 1)
        for name in ("n_states", "n_segments"):
            getattr(model.log, name).extend(out["scalars"][name].astype(int).tolist())
        for name in ("loglik", "alpha", "gamma"):
            getattr(model.log, name).extend(out["scalars"][name].tolist())
        for z, lam in zip(out["paths"][::10], out["lam"][::10]):
            lam_trace.append(lam[np.unique(z, return_index=True)[1]].tolist())
    return {"mean": out["mean"], "sd": out["sd"], "boundary": out["boundary"], "coassign": out["coassign"],
            "path": out["paths"][-1].astype(np.int64)}


def learn_filter(pairs, spec: FilterSpec, cfg: FilterLearningConfig, rng: np.random.Generator,
                 verbose: bool = False) -> FilterLearningResult:
    """Sequential HDP-CPP learning of the wavelet filter bank from LR-HR pairs."""
    t0 = time.perf_counter()
    c_start = daub8_start(spec)
    J = len(pairs)
    if cfg.method == "start" or J == 0:
        return _start_result(spec, c_start, c_start, J, t0)
    if cfg.method == "pooled_ls":
        res = _start_result(spec, pooled_lm(pairs, spec, c_start), c_start, J, t0)
        res.seconds = time.perf_counter() - t0
        return res

    free = spec.free
    T, M = free.size, spec.M
    a_start = spec.normalised(c_start)
    model = HDPCPP(cfg.hdp, rng)
    # two-state seed (blue = 0, red = 1) of the free bins, Eq. (2) with N_BLUE / N_RED
    z_seed = two_state_seed(spec, cfg.seed_blue, cfg.seed_red)[free]
    y_seed = a_start[free]
    model.init_from_path(NodeStats.from_data(y_seed[None, :]), z_seed)

    est = np.empty((J, M))
    amps = np.empty((J, M))
    var = np.empty((J, T))
    post = np.empty((J, M))
    Yobs = np.empty((0, T))
    c_cur = c_start.copy()
    path = z_seed.copy()
    sd = np.zeros(M)
    bprob = np.zeros(T)
    coas = np.eye(T)
    lam_trace = []
    started = False
    for j, (X, Y) in enumerate(pairs):
        cj, cov = _pair_fit(X, Y, spec, c_cur, cfg)
        est[j] = cj
        amps[j] = spec.normalised(cj)
        var[j] = np.maximum(np.diag(cov), 1e-300)
        Yobs = np.vstack([Yobs, amps[j][None, free]])
        seen = np.isfinite(var[:j + 1])                 # weight 0: the pair says nothing about the coefficient
        if not seen[j].any():                           # an image without an edge: the filter stays as it is
            amps[j], est[j], post[j] = spec.normalised(c_cur), c_cur, spec.normalised(c_cur)
            continue
        if cfg.precision_weights:
            W = np.median(var[:j + 1][seen]) / var[:j + 1]
        else:
            W = seen.astype(np.float64)
        st = NodeStats.from_data(Yobs, W)
        if not started:
            if cfg.crp_init:
                path = model.crp_seat(amps[j][free], y_seed, z_seed)
            model.init_from_path(st, path)
            started = True
        n_sw = cfg.sweeps_per_pair
        chain = _chain_native if cfg.engine == "native" else _chain_python
        ps = chain(model, st, n_sw, int(cfg.burn_in_frac * n_sw), lam_trace)
        path = ps["path"]
        a_post = spec.normalised(c_start)
        a_post[free] = ps["mean"]
        sd = np.zeros(M)
        sd[free] = ps["sd"]
        bprob, coas = ps["boundary"], ps["coassign"]
        post[j] = a_post
        c_cur = spec.from_normalised(a_post)           # symmetrising step
        if verbose:
            print(f"  pair {j + 1:3d}/{J}: states {model.log.n_states[-1]:2d}, segments "
                  f"{model.log.n_segments[-1]:2d}, alpha {model.state.alpha:.2f}, gamma {model.state.gamma:.2f}")
    return FilterLearningResult(
        spec=spec, c=c_cur, c_start=c_start, pair_estimates=est, pair_amplitudes=amps, pair_variances=var,
        posterior_amplitude=post, posterior_sd=sd, boundary_prob=bprob, coassign=coas, final_path=path,
        n_states_trace=list(model.log.n_states), n_segments_trace=list(model.log.n_segments),
        loglik_trace=list(model.log.loglik), alpha_trace=list(model.log.alpha),
        gamma_trace=list(model.log.gamma), lam_trace=lam_trace, final_state=model.snapshot(),
        seconds=time.perf_counter() - t0)
