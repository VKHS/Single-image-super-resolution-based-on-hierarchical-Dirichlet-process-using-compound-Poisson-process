"""Exact risk of every separable linear up-scaler, and the filters that minimise it (docs/11, Sects. 11.5-11.7).

**Folding theorem (Theorem 13).**  Let N = s n and E_N the orthonormal DCT-II.  A symmetric filter followed by
pixel-centre decimation, and its transpose (zero padding followed by a symmetric filter), are diagonal between
E_n and E_N up to *folding*: DCT index u of the HR image meets exactly one LR index v(u),

    u = 2 n j + v  ->  v(u) = v, sign (-1)^j ;      u = 2 n (j + 1) - v  ->  v(u) = v, sign (-1)^(j+1),

with weight 1, except sqrt(2) for the images u = 2 n j (j >= 1) of v = 0 and 0 for u = n (2 j + 1).  With
g(w), a(w) the normalised amplitudes (g(0) = a(0) = 1) of the degradation and of the interpolator, 2-D index
u = (u1, u2) and y = DCT(Y), x = s DCT(X):

    x_v  = sum_{u -> v} sgn(u) wt(u) g(w_u1) g(w_u2) y_u          (degradation: ideal, bicubic, ...)
    y^_u = sgn(u) wt(u) a(w_u1) a(w_u2) x_{v(u)}                  (WZP with any filter, bicubic, Lanczos, DCT)

**Exact risk (Theorem 14).**  The expected squared error is therefore a sum over the folding classes of small
quadratic forms in the class covariance E[y_u y_u'].  ``ClassCovariance`` holds that covariance for a stationary
field (exact on the finite grid, with the correlation between the images of one class) or for a field with
independent DCT coefficients; ``risk`` evaluates it for any amplitudes, degradation and LR noise.

**Sufficient statistics (Theorem 15).**  For a(w) = sum_k a_k K_k(w) the squared error of a pair is

    SSE(a) = yy - 2 sum_kl a_k a_l B_kl + sum a_k a_k' a_l a_l' Q_kk'll' ,

so (yy, B, Q) - 1361 numbers at x2 - replace the pair in every least-squares computation: the highest-PSNR filter
of a pair, its Laplace covariance, the pooled filter of any image bank, and (with expected statistics) the filter
of a population.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.fft import dct, dctn, idct
from scipy.optimize import minimize

from ..filter_learning import laplace_covariance, polish
from ..filters import FilterSpec, daub8_start
from ..resize import KERNELS


# ======================================================================== folding
@dataclass(frozen=True)
class Folding:
    """Folding of the N = s n DCT-II indices onto n LR indices."""

    N: int
    s: int
    v: np.ndarray                # (N,) LR index of every HR index
    sign: np.ndarray             # (N,)
    weight: np.ndarray           # (N,) 1, sqrt(2) or 0
    images: np.ndarray           # (n, s) HR indices of every class (-1: none)

    @property
    def n(self) -> int:
        return self.N // self.s

    @property
    def omega(self) -> np.ndarray:
        return np.pi * np.arange(self.N) / self.N


@lru_cache(maxsize=128)
def folding(N: int, s: int) -> Folding:
    if N % s:
        raise ValueError("N must be a multiple of s")
    n = N // s
    u = np.arange(N)
    r, j = u % (2 * n), u // (2 * n)
    v = np.where(r < n, r, 2 * n - r)
    sign = np.where(r < n, (-1.0) ** j, (-1.0) ** (j + 1))
    weight = np.ones(N)
    weight[(v == 0) & (u > 0)] = np.sqrt(2.0)
    weight[v == n] = 0.0
    v = np.where(v == n, 0, v)
    images = np.full((n, s), -1, dtype=np.int64)
    fill = np.zeros(n, dtype=np.int64)
    for k in u:
        if weight[k] > 0:
            images[v[k], fill[v[k]]] = k
            fill[v[k]] += 1
    return Folding(N, s, v, sign, weight, images)


def _dct_matrix(n: int) -> np.ndarray:
    return dct(np.eye(n), axis=0, norm="ortho")


def amplitude_of_upsampler(U: np.ndarray, s: int) -> tuple[np.ndarray, float]:
    """(a(w_u), leakage) of an (N x n) interpolation matrix: leakage is the largest entry off the folding."""
    N, n = U.shape
    f = folding(N, s)
    G = _dct_matrix(N) @ np.asarray(U) @ _dct_matrix(n).T
    a = G[np.arange(N), f.v] * f.sign / np.sqrt(s)
    a = np.divide(a, f.weight, out=np.zeros(N), where=f.weight > 0)
    off = G.copy()
    off[np.arange(N), f.v] = 0.0
    off[f.weight == 0] = 0.0
    return a, float(np.abs(off).max())


def response_of_degradation(D: np.ndarray, s: int) -> tuple[np.ndarray, float]:
    """(g(w_u), leakage) of an (n x N) degradation matrix."""
    a, leak = amplitude_of_upsampler(np.asarray(D).T * s, s)
    return a, leak / s


def kernel_amplitude(kernel: str, omega: np.ndarray, s: int, per_phase: bool = False) -> np.ndarray:
    """Amplitude of an ``imresize`` kernel stretched by s: sum_t w_t cos(w t), w_t = k(t / s) normalised.

    ``per_phase=False``: antialiased down-scaling (one normalisation, sum w = 1); ``per_phase=True``: up-scaling,
    where the weights of every HR pixel sum to 1 (each of the s phases of t is normalised to 1 / s).
    """
    fn, width = KERNELS[kernel]
    r = int(np.ceil(0.5 * width * s)) + 1
    m = np.arange(-r, r + 1)
    t = m + (0.5 if s % 2 == 0 else 0.0)
    w = np.asarray(fn(t / s), dtype=np.float64)
    if per_phase:
        for p in range(s):
            q = np.mod(m, s) == p
            w[q] /= s * w[q].sum()
    else:
        w /= w.sum()
    return np.cos(np.multiply.outer(np.asarray(omega, dtype=np.float64), t)) @ w


def degradation_response(kind: str, omega: np.ndarray, s: int) -> np.ndarray:
    """g(w) of the degradation: 1 on [0, pi/s) for ``ideal``, the antialiased cubic for ``bicubic``."""
    omega = np.asarray(omega, dtype=np.float64)
    if kind == "ideal":
        return (omega < np.pi / s - 1e-12).astype(np.float64)
    return kernel_amplitude(kind, omega, s)


def interpolation_amplitude(method, omega: np.ndarray, s: int) -> np.ndarray:
    """a(w) of an up-scaler: ``bicubic``, ``lanczos3``, ``bilinear``, ``ideal`` (DCT), ``start`` (Daub-8),
    or a tuple (FilterSpec, half filter c) for the LL path of any filter bank."""
    omega = np.asarray(omega, dtype=np.float64)
    if isinstance(method, tuple):
        spec, c = method
        return spec.amplitude(c, omega) / np.sqrt(spec.scale)
    if method == "ideal":
        return (omega < np.pi / s - 1e-12).astype(np.float64)
    if method == "start":
        spec = FilterSpec.for_scale(s)
        return spec.amplitude(daub8_start(spec), omega) / np.sqrt(s)
    return kernel_amplitude(method, omega, s, per_phase=True)


# ======================================================================== covariances
def basis_correlation(N: int, u: np.ndarray, u2: np.ndarray) -> np.ndarray:
    """R_uu'(d) = sum_x e_u(x) e_u'(x + d), d = 0..N-1, symmetrised over +-d, for pairs of DCT indices."""
    E = np.vstack([_dct_matrix(N), np.zeros((1, N))])
    Fu, Fv = np.fft.rfft(E[u], 2 * N, axis=1), np.fft.rfft(E[u2], 2 * N, axis=1)
    R = np.fft.irfft(np.conj(Fu) * Fv, 2 * N, axis=1)
    out = R[:, :N].copy()
    out[:, 1:] += R[:, :N:-1]                                    # d and -d (C is even in each coordinate)
    return out


def dct_variance(N: int) -> np.ndarray:
    """Closed form of R_uu (Lemma 14.1): (1 - d/N) cos(pi u d/N) - sin(pi u d/N) / (N sin(pi u/N))."""
    d = np.arange(N, dtype=np.float64)
    R = np.empty((N, N))
    R[0] = 1.0 - d / N
    u = np.arange(1, N, dtype=np.float64)[:, None]
    th = np.pi * u / N
    R[1:] = (1.0 - d / N) * np.cos(th * d) - np.sin(th * d) / (N * np.sin(th))
    R[:, 1:] *= 2.0
    return R


def stationary_spectrum(cov, shape) -> np.ndarray:
    """Var of every orthonormal DCT-II coefficient of a stationary field with covariance cov(dx, dy)."""
    N1, N2 = shape
    C = cov(np.arange(N2)[None, :], np.arange(N1)[:, None])
    return dct_variance(N1) @ C @ dct_variance(N2).T


@dataclass
class ClassCovariance:
    """E[y_u y_u'] for the images u, u' of every folding class: array (n1, n2, s, s, s, s)."""

    shape: tuple
    s: int
    C: np.ndarray                # C[v1, v2, j1, j1', j2, j2'], signs and weights of the folding included
    white: bool = False
    S: np.ndarray | None = None  # (N1, N2) variances of the coefficients

    @classmethod
    def stationary(cls, cov, shape, s: int) -> "ClassCovariance":
        """Stationary field with covariance cov(dx, dy), exact on the finite grid (DC removed from the mean)."""
        N1, N2 = shape
        f1, f2 = folding(N1, s), folding(N2, s)
        K = cov(np.arange(N2)[None, :], np.arange(N1)[:, None])

        def pairs(f):
            out = np.empty((f.n, s, s, f.N))
            for j in range(s):
                for k in range(s):
                    a, b = f.images[:, j], f.images[:, k]
                    w = np.where((a >= 0) & (b >= 0), f.sign[a] * f.weight[a] * f.sign[b] * f.weight[b], 0.0)
                    out[:, j, k] = basis_correlation(f.N, a, b) * w[:, None]
            return out

        P1, P2 = pairs(f1), pairs(f2)
        T = np.tensordot(P1, K, axes=(3, 0))                                       # (n1, s, s, N2)
        C = np.einsum("aijd,bkld->abijkl", T, P2, optimize=True)
        return cls((N1, N2), s, C, False, stationary_spectrum(cov, shape))

    @classmethod
    def diagonal(cls, S: np.ndarray, s: int) -> "ClassCovariance":
        """Field with uncorrelated DCT coefficients of variances S (N1 x N2)."""
        N1, N2 = S.shape
        f1, f2 = folding(N1, s), folding(N2, s)
        C = np.zeros((f1.n, f2.n, s, s, s, s))
        S0 = np.zeros((N1 + 1, N2 + 1))
        S0[:N1, :N2] = S * (f1.weight ** 2)[:, None] * (f2.weight ** 2)[None, :]
        for j in range(s):
            for k in range(s):
                C[:, :, j, j, k, k] = S0[np.ix_(f1.images[:, j], f2.images[:, k])]
        return cls((N1, N2), s, C, True, S)


# ======================================================================== risk
def _class_vectors(amp1, amp2, f1: Folding, f2: Folding):
    a = np.append(np.asarray(amp1, dtype=np.float64), 0.0)[f1.images]
    b = np.append(np.asarray(amp2, dtype=np.float64), 0.0)[f2.images]
    return a, b


def _amplitudes(x, f: Folding, s: int, fn) -> np.ndarray:
    return np.asarray(x, dtype=np.float64) if isinstance(x, np.ndarray) else fn(x, f.omega, s)


def risk(cc: ClassCovariance, method, degradation="ideal", noise: float = 0.0) -> float:
    """Exact mean squared error per HR pixel of the up-scaler ``method`` (float images, no rounding).

    ``method``: name, (spec, c) or amplitude function of w; ``noise``: variance of white noise on the LR image
    (1/12 for rounding).
    """
    (N1, N2), s = cc.shape, cc.s
    f1, f2 = folding(N1, s), folding(N2, s)
    amp = method if callable(method) else (lambda w: interpolation_amplitude(method, w, s))
    g1, g2 = degradation_response(degradation, f1.omega, s), degradation_response(degradation, f2.omega, s)
    A1, A2 = _class_vectors(amp(f1.omega), amp(f2.omega), f1, f2)
    G1, G2 = _class_vectors(g1, g2, f1, f2)
    # y is written with the signs and weights of the folding in cc.C: y~_u = sgn wt y_u ; y^_u = a_u x, x = g.y~
    xx = np.einsum("abijkl,ai,aj,bk,bl->ab", cc.C, G1, G1, G2, G2, optimize=True)
    W1, W2 = _class_vectors(f1.weight ** 2, f2.weight ** 2, f1, f2)
    P1, P2 = (A1 ** 2 * W1).sum(1), (A2 ** 2 * W2).sum(1)
    yx = np.einsum("abijkl,ai,aj,bk,bl->ab", cc.C, A1, G1, A2, G2, optimize=True)
    total = float(cc.S.sum()) - 2.0 * float(yx.sum()) + float((xx * P1[:, None] * P2[None, :]).sum())
    total += noise * s * s * float(P1.sum() * P2.sum())
    return total / (N1 * N2)


def lmmse_risk(cc: ClassCovariance, degradation="ideal", noise: float = 0.0) -> float:
    """Risk of the best linear estimate of every class from its LR coefficient (class-wise LMMSE).

    For uncorrelated DCT coefficients this is the LMMSE from the whole LR image, and for Gaussian fields the
    minimum mean squared error of *any* estimator (Theorem 16).
    """
    (N1, N2), s = cc.shape, cc.s
    f1, f2 = folding(N1, s), folding(N2, s)
    G1, G2 = _class_vectors(degradation_response(degradation, f1.omega, s),
                            degradation_response(degradation, f2.omega, s), f1, f2)
    xx = np.einsum("abijkl,ai,aj,bk,bl->ab", cc.C, G1, G1, G2, G2, optimize=True) + noise * s * s
    # Cov(y~_u, x) for every image u of the class; divide by the weight to return to y_u
    cx = np.einsum("abijkl,aj,bl->abik", cc.C, G1, G2, optimize=True)
    W1, W2 = _class_vectors(f1.weight ** 2, f2.weight ** 2, f1, f2)
    iw = np.divide(1.0, W1[:, None, :, None] * W2[None, :, None, :], out=np.zeros(cx.shape),
                   where=(W1[:, None, :, None] * W2[None, :, None, :]) > 0)
    expl = (cx ** 2 * iw).sum((2, 3)) / np.maximum(xx, 1e-300)
    return (float(cc.S.sum()) - float(expl.sum())) / (N1 * N2)


def psnr_of(mse: float, peak: float = 255.0) -> float:
    return float(10.0 * np.log10(peak * peak / mse))


def pointwise_optimum(S1: np.ndarray, degradation: str, s: int) -> np.ndarray:
    """a*(w_u) = g_u S_u / sum_{u' -> v(u)} g_u'^2 S_u' for a 1-D field with independent coefficients."""
    N = S1.size
    f = folding(N, s)
    g = degradation_response(degradation, f.omega, s)
    den = np.zeros(f.n)
    np.add.at(den, f.v, f.weight ** 2 * g * g * S1)
    return np.divide(g * S1, den[f.v], out=np.zeros(N), where=den[f.v] > 0)


# ======================================================================== sufficient statistics
@dataclass
class PairStatistics:
    """(yy, B, Q) of one LR-HR pair, or of a population: everything least squares needs."""

    yy: float
    B: np.ndarray                # (M, M)
    Q: np.ndarray                # (M, M, M, M): Q[k, k', l, l'] = <row part k, k'><column part l, l'>
    pixels: float = 0.0

    def __add__(self, o: "PairStatistics") -> "PairStatistics":
        return PairStatistics(self.yy + o.yy, self.B + o.B, self.Q + o.Q, self.pixels + o.pixels)

    def scaled(self, w: float) -> "PairStatistics":
        return PairStatistics(self.yy * w, self.B * w, self.Q * w, self.pixels * w)

    def sse(self, a: np.ndarray) -> float:
        a = np.asarray(a, dtype=np.float64)
        aa = np.outer(a, a)
        return float(self.yy - 2.0 * np.sum(self.B * aa) + np.einsum("ij,ijkl,kl->", aa, self.Q, aa, optimize=True))

    def gradient(self, a: np.ndarray) -> np.ndarray:
        q = np.einsum("ijkl,kl->ij", self.Q, np.outer(a, a), optimize=True)
        q2 = np.einsum("ijkl,ij->kl", self.Q, np.outer(a, a), optimize=True)
        return -2.0 * (self.B @ a + self.B.T @ a) + 2.0 * (q @ a + q2 @ a)

    def gauss_newton(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(J^T J, J^T r) of the residual Y - Y^(a)."""
        aa = np.outer(a, a)
        JTJ = (np.einsum("kmlp,lp->km", self.Q, aa, optimize=True) + np.einsum("kplm,lp->km", self.Q, aa, optimize=True)
               + np.einsum("lmkp,lp->km", self.Q, aa, optimize=True) + np.einsum("lpkm,lp->km", self.Q, aa, optimize=True))
        return JTJ, -0.5 * self.gradient(a)

    def hessian(self, a: np.ndarray) -> np.ndarray:
        """Exact Hessian of the SSE (quartic in a)."""
        aa = np.outer(a, a)
        JTJ, _ = self.gauss_newton(a)
        curv = (np.einsum("klpq,pq->kl", np.einsum("kplq->klpq", self.Q), aa, optimize=True)
                + np.einsum("lpkq,pq->kl", self.Q, aa, optimize=True))
        return 2.0 * JTJ - 2.0 * (self.B + self.B.T) + 2.0 * curv


@lru_cache(maxsize=256)
def _amplitude_basis(scale: int, M: int, N: int) -> tuple[np.ndarray, np.ndarray]:
    """(K, T): K[k, u] = amplitude at w_u of the unit sample a = e_k, with sign and weight of the folding;
    T[v, k, k'] = sum over the images of class v of K_k K_k'."""
    spec = FilterSpec(scale, M)
    f = folding(N, scale)
    K = ((np.cos(np.outer(f.omega, spec.tap_offsets)) * spec.weights) @ spec.Dinv).T
    Kw = K * f.weight
    T = np.zeros((f.n, M, M))
    np.add.at(T, f.v, np.einsum("ku,lu->ukl", Kw, Kw))
    K = K * f.sign * f.weight
    K.setflags(write=False)
    T.setflags(write=False)
    return K, T


def pair_statistics(X: np.ndarray, Y: np.ndarray, spec: FilterSpec) -> PairStatistics:
    """Sufficient statistics of one LR-HR pair (images of any size)."""
    s = spec.scale
    X, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)
    N1, N2 = Y.shape
    f1, f2 = folding(N1, s), folding(N2, s)
    y, x = dctn(Y, norm="ortho"), s * dctn(X, norm="ortho")
    K1, T1 = _amplitude_basis(s, spec.M, N1)
    K2, T2 = _amplitude_basis(s, spec.M, N2)
    B = K1 @ (y * x[np.ix_(f1.v, f2.v)]) @ K2.T
    M = spec.M
    Q = (T1.reshape(f1.n, -1).T @ (x * x) @ T2.reshape(f2.n, -1)).reshape(M, M, M, M)
    return PairStatistics(float(np.sum(y * y)), B, Q, float(Y.size))


def population_statistics(cc: ClassCovariance, spec: FilterSpec, degradation="ideal", noise: float = 0.0) -> PairStatistics:
    """Expected statistics of a pair drawn from the field: SSE(a) / pixels is the exact risk."""
    (N1, N2), s, M = cc.shape, cc.s, spec.M
    f1, f2 = folding(N1, s), folding(N2, s)
    G1, G2 = _class_vectors(degradation_response(degradation, f1.omega, s),
                            degradation_response(degradation, f2.omega, s), f1, f2)
    xx = np.einsum("abijkl,ai,aj,bk,bl->ab", cc.C, G1, G1, G2, G2, optimize=True) + noise * s * s
    cx = np.einsum("abijkl,aj,bl->abik", cc.C, G1, G2, optimize=True)
    _, T1 = _amplitude_basis(s, M, N1)
    _, T2 = _amplitude_basis(s, M, N2)

    def plain(f, N):                                             # amplitude basis of the class images, no sign/weight
        sp = FilterSpec(s, M)
        K = ((np.cos(np.outer(f.omega, sp.tap_offsets)) * sp.weights) @ sp.Dinv).T
        return np.append(K, np.zeros((M, 1)), axis=1)[:, f.images]        # (M, n, s)

    B = np.einsum("abik,mai,nbk->mn", cx, plain(f1, N1), plain(f2, N2), optimize=True)
    Q = (T1.reshape(f1.n, -1).T @ xx @ T2.reshape(f2.n, -1)).reshape(M, M, M, M)
    return PairStatistics(float(cc.S.sum()), B, Q, float(N1 * N2))


def _fixed_amplitude(spec: FilterSpec, a_free: np.ndarray) -> np.ndarray:
    a = np.empty(spec.M)
    for k, v in spec.fixed.items():
        a[k] = v / np.sqrt(spec.scale)
    a[spec.free] = a_free
    return a


def least_squares_filter(st: PairStatistics, spec: FilterSpec, a0: np.ndarray | None = None, tol: float = 1e-13,
                         iters: int = 200):
    """Minimiser of the SSE over the free amplitudes by damped Gauss-Newton on the statistics.

    Returns (a (M,), sse, Laplace covariance of the free amplitudes) - the quantities of
    ``filter_learning.lm_fit``, without touching the images.  An image without an edge returns the start and
    infinite variances.
    """
    free = spec.free
    a = _fixed_amplitude(spec, (spec.normalised(daub8_start(spec)) if a0 is None else np.asarray(a0, float))[free])
    E, lam = st.sse(a), 1e-3
    JTJ, g = st.gauss_newton(a)
    if np.all(np.diag(JTJ)[free] <= 1e-12 * st.yy):              # no edge in the image: every filter fits, keep a0
        return a, E, laplace_covariance(JTJ[np.ix_(free, free)], 0.0, st.yy)
    for _ in range(iters):
        H, b = JTJ[np.ix_(free, free)], g[free]
        done = False
        for _t in range(30):
            d = np.linalg.solve(H + lam * np.diag(np.maximum(np.diag(H), 1e-12)), b)
            an = a.copy()
            an[free] += d
            En = st.sse(an)
            if En <= E:
                done = np.max(np.abs(d)) < tol
                a, E, lam = an, En, max(lam / 5.0, 1e-14)
                JTJ, g = st.gauss_newton(a)
                break
            lam *= 4.0
        else:
            break
        if done:
            break

    def normal_equations(af):
        nonlocal JTJ
        JTJ, g = st.gauss_newton(_fixed_amplitude(spec, af))
        return JTJ[np.ix_(free, free)], g[free]

    a = _fixed_amplitude(spec, polish(a[free], normal_equations))
    sigma2 = E / max(st.pixels - free.size, 1.0)
    return a, E, laplace_covariance(JTJ[np.ix_(free, free)], sigma2, st.yy)


def mean_psnr_filter(stats: list[PairStatistics], spec: FilterSpec, weights=None, tol: float = 1e-11, iters: int = 200) -> np.ndarray:
    """Filter with the highest mean PSNR over the pairs: the minimiser of sum_j w_j log SSE_j(a).

    With w_j = pixels (default) it is the maximum-likelihood filter when every pair has a noise level of its own
    (Theorem 15 d); the pooled least-squares filter is the one for a common noise level.  Since
    log S <= log S_t + S / S_t - 1, least squares with the weights w_j / SSE_j(a_t) improves in every step.  The result
    is the local maximum next to the least-squares filter: a pair that some filter reproduces exactly makes the
    likelihood unbounded at that filter.
    """
    J, M = len(stats), spec.M
    px, yy = np.array([q.pixels for q in stats]), np.array([q.yy for q in stats])
    B, Q = np.array([q.B for q in stats]).reshape(J, M * M), np.array([q.Q for q in stats]).reshape(J, M * M, M * M)
    w = px if weights is None else np.asarray(weights, dtype=np.float64)
    a = least_squares_filter(sum(stats[1:], stats[0]), spec)[0]
    for _ in range(iters):
        v = np.outer(a, a).ravel()
        u = w / np.maximum(yy - 2.0 * (B @ v) + (Q @ v) @ v, 1e-12 * np.maximum(yy, 1e-300))
        st = PairStatistics(float(u @ yy), (u @ B).reshape(M, M), np.tensordot(u, Q, 1).reshape(M, M, M, M), float(u @ px))
        b = least_squares_filter(st, spec, a)[0]
        step, a = float(np.max(np.abs(b - a))), b
        if step < tol:
            break
    return a


def mean_psnr(stats: list[PairStatistics], a: np.ndarray, weights=None, peak: float = 255.0) -> float:
    """Mean PSNR of the up-scaler with amplitudes a over the pairs, weighted by their pixels (default) or by ``weights``."""
    w = np.array([q.pixels for q in stats]) if weights is None else np.asarray(weights, dtype=np.float64)
    return float(np.average([psnr_of(q.sse(a) / q.pixels, peak) for q in stats], weights=w))


def optimal_filter(cc: ClassCovariance, spec: FilterSpec, degradation="ideal", noise: float = 0.0):
    """(a, risk): the filter of the family with the smallest exact risk for the field."""
    st = population_statistics(cc, spec, degradation, noise)
    a, E, _ = least_squares_filter(st, spec)
    free = spec.free
    r = minimize(lambda z: st.sse(_fixed_amplitude(spec, z)) / st.yy, a[free], method="BFGS",
                 jac=lambda z: st.gradient(_fixed_amplitude(spec, z))[free] / st.yy, options={"gtol": 1e-12})
    b = _fixed_amplitude(spec, r.x)
    if st.sse(b) < E:
        a = b
    return a, st.sse(a) / st.pixels


# ======================================================================== learning curve
def gradient_covariance(cc: ClassCovariance, spec: FilterSpec, a: np.ndarray, degradation="ideal",
                        noise: float = 0.0) -> np.ndarray:
    """Cov of the SSE gradient of one pair (free amplitudes) for a Gaussian field (Theorem 15).

    In class v the gradient is a quadratic form y^T M_k y of the class vector, and
    Cov(y^T M y, y^T M' y) = 2 tr(M C M' C).  Classes of a stationary field are treated as independent.
    """
    (N1, N2), s = cc.shape, cc.s
    f1, f2 = folding(N1, s), folding(N2, s)
    G1, G2 = _class_vectors(degradation_response(degradation, f1.omega, s),
                            degradation_response(degradation, f2.omega, s), f1, f2)

    def plain(f):
        sp = FilterSpec(s, spec.M)
        K = ((np.cos(np.outer(f.omega, sp.tap_offsets)) * sp.weights) @ sp.Dinv).T
        return np.append(K, np.zeros((spec.M, 1)), axis=1)[:, f.images]

    P1, P2 = plain(f1), plain(f2)                                # (M, n, s)
    A1, A2 = np.einsum("m,mvj->vj", a, P1), np.einsum("m,mvj->vj", a, P2)
    W1, W2 = _class_vectors(f1.weight ** 2, f2.weight ** 2, f1, f2)
    q1, q2 = (A1 ** 2 * W1).sum(1), (A2 ** 2 * W2).sum(1)
    n1, n2, m = f1.n, f2.n, s * s
    g = np.einsum("ai,bk->abik", G1, G2).reshape(n1 * n2, m)
    C = cc.C.transpose(0, 1, 2, 4, 3, 5).reshape(n1 * n2, m, m)
    if noise > 0:                                                # the LR noise as one more coordinate of the class
        g = np.concatenate([g, np.ones((n1 * n2, 1))], axis=1)
        Cn = np.zeros((n1 * n2, m + 1, m + 1))
        Cn[:, :m, :m] = C
        Cn[:, m, m] = noise * s * s
        C = Cn
    free = spec.free
    V = np.zeros((free.size, free.size))
    MC = []
    for k in free:
        db = (np.einsum("ai,bk->abik", P1[k], A2) + np.einsum("ai,bk->abik", A1, P2[k])).reshape(n1 * n2, m)
        dq = 2.0 * ((A1 * P1[k] * W1).sum(1)[:, None] * q2[None, :] + q1[:, None] * (A2 * P2[k] * W2).sum(1)[None, :])
        if noise > 0:
            db = np.concatenate([db, np.zeros((n1 * n2, 1))], axis=1)
        Mk = -(db[:, :, None] * g[:, None, :] + g[:, :, None] * db[:, None, :]) + \
            dq.reshape(-1)[:, None, None] * g[:, :, None] * g[:, None, :]
        MC.append(Mk @ C)
    for i in range(free.size):
        for j in range(i, free.size):
            V[i, j] = V[j, i] = 2.0 * float(np.einsum("nab,nba->", MC[i], MC[j]))
    return V


def excess_risk_rate(cc: ClassCovariance, spec: FilterSpec, degradation="ideal", noise: float = 0.0) -> dict:
    """First-order learning curve of pooled least squares: E R(a_J) - R* = tr(H^-1 V) / (2 J pixels)."""
    a, R = optimal_filter(cc, spec, degradation, noise)
    st = population_statistics(cc, spec, degradation, noise)
    free = spec.free
    H = st.hessian(a)[np.ix_(free, free)]
    V = gradient_covariance(cc, spec, a, degradation, noise)
    Hi = np.linalg.inv(H)
    return {"a": a, "risk": R, "H": H, "V": V, "covariance": Hi @ V @ Hi,
            "rate": float(np.trace(Hi @ V)) / (2.0 * st.pixels)}


# ======================================================================== helpers for data
def lr_from_dct(y: np.ndarray, s: int, degradation="ideal") -> np.ndarray:
    """LR image from the HR DCT coefficients by the folding theorem (used by the tests)."""
    N1, N2 = y.shape
    f1, f2 = folding(N1, s), folding(N2, s)
    g1 = degradation_response(degradation, f1.omega, s) * f1.sign * f1.weight
    g2 = degradation_response(degradation, f2.omega, s) * f2.sign * f2.weight
    x = np.zeros((f1.n, f2.n))
    np.add.at(x, (f1.v[:, None], f2.v[None, :]), g1[:, None] * y * g2[None, :])
    return idct(idct(x, axis=0, norm="ortho"), axis=1, norm="ortho") / s
