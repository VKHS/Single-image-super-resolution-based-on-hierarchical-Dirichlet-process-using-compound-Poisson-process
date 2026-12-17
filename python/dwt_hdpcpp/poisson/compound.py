"""The compound Poisson process and its mark families (scenario S5 of docs/10).

    Y(t) = sum_{i=1}^{N(t)} D_i ,   N(t) ~ Poisson(lambda t),   D_i i.i.d. (the marks)

Every law below is the law of Y = Y(1) with lambda events on average.

cumulants      kappa_m = lambda E[D^m]  (all orders), so mean = lambda E[D],
               variance = lambda E[D^2], skewness = kappa_3 / kappa_2^{3/2},
               excess kurtosis = kappa_4 / kappa_2^2;
               characteristic function exp(lambda (phi_D(u) - 1)).

Mark families and the classical laws they give
----------------------------------------------
degenerate     D = alpha             -> alpha Poisson(lambda)       (scaled Poisson noise)
gaussian       D ~ N(mu, s^2)        -> Poisson mixture of N(n mu, n s^2)  (the article's CPP)
gamma          D ~ Gamma(k, theta)   -> compound Poisson-gamma = Tweedie law with power
                                        p = (k + 2) / (k + 1) in (1, 2); k = 1 is the
                                        exponential gain of an EMCCD register
geometric      D ~ Geom(theta) on 1, 2, ..  -> Polya-Aeppli law
logarithmic    D ~ Log(q)            -> negative binomial NB(r = -lambda / ln(1 - q), p = 1 - q)
rademacher     D = +1 (prob p) or -1 -> Skellam(lambda p, lambda (1 - p)) (difference of
                                        two independent Poisson counts, by thinning)

For marks on the non-negative integers the law of Y is computed exactly by the
Panjer recursion (Panjer 1981),

    g_0 = exp(-lambda (1 - f_0)),   g_s = (lambda / s) sum_{j=1}^{s} j f_j g_{s-j},

and by the FFT of the characteristic function, g = IFFT(exp(lambda (FFT(f) - 1))),
which also handles marks of both signs (negative values wrap around the circle).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.special import gammaln, logsumexp

LATTICE_TAIL = 1e-17


@dataclass
class Mark:
    """A mark law: sampler, raw moments, characteristic function and (lattice laws) pmf."""
    name: str
    label: str
    params: dict = field(default_factory=dict)

    # -------------------------------------------------------------- per-family methods
    def sample(self, size, rng: np.random.Generator) -> np.ndarray:
        p, n = self.params, self.name
        if n == "degenerate":
            return np.full(size, float(p["alpha"]))
        if n == "gaussian":
            return rng.normal(p["mu"], p["sd"], size)
        if n == "gamma":
            return rng.gamma(p["k"], p["theta"], size)
        if n == "geometric":
            return rng.geometric(p["theta"], size).astype(np.float64)
        if n == "logarithmic":
            return rng.logseries(p["q"], size).astype(np.float64)
        if n == "rademacher":
            return np.where(rng.random(size) < p["p"], 1.0, -1.0)
        raise ValueError(n)

    def pmf(self, nmax: int | None = None) -> np.ndarray | None:
        """pmf on 0..nmax for marks on the non-negative integers (None otherwise)."""
        p, n = self.params, self.name
        if nmax is None:
            nmax = self.support_max()
        d = np.arange(nmax + 1, dtype=np.float64)
        if n == "degenerate":
            a = float(p["alpha"])
            if a != round(a) or a < 0:
                return None
            f = np.zeros(nmax + 1)
            f[int(a)] = 1.0
            return f
        if n == "geometric":
            th = p["theta"]
            return np.where(d >= 1, th * (1.0 - th) ** np.maximum(d - 1, 0), 0.0)
        if n == "logarithmic":
            q = p["q"]
            with np.errstate(divide="ignore"):
                return np.where(d >= 1, -q ** d / (np.maximum(d, 1) * np.log1p(-q)), 0.0)
        return None

    def support_max(self) -> int:
        p, n = self.params, self.name
        if n == "degenerate":
            return int(round(float(p["alpha"])))
        if n == "geometric":
            return int(np.ceil(np.log(LATTICE_TAIL) / np.log1p(-p["theta"]))) + 1
        if n == "logarithmic":
            return int(np.ceil(np.log(LATTICE_TAIL) / np.log(p["q"]))) + 1
        return 0

    def raw_moment(self, m: int) -> float:
        p, n = self.params, self.name
        if n == "degenerate":
            return float(p["alpha"]) ** m
        if n == "gaussian":
            # E[D^m] = sum_j C(m, 2j) mu^{m-2j} s^{2j} (2j - 1)!!
            mu, s = p["mu"], p["sd"]
            tot = 0.0
            for j in range(m // 2 + 1):
                dfac = float(np.prod(np.arange(2 * j - 1, 0, -2))) if j else 1.0
                tot += _comb(m, 2 * j) * mu ** (m - 2 * j) * s ** (2 * j) * dfac
            return tot
        if n == "gamma":
            return float(p["theta"] ** m * np.exp(gammaln(p["k"] + m) - gammaln(p["k"])))
        if n == "rademacher":
            return 1.0 if m % 2 == 0 else 2.0 * p["p"] - 1.0
        f = self.pmf()
        d = np.arange(f.size, dtype=np.float64)
        return float(np.sum(f * d ** m))

    def cf(self, u: np.ndarray) -> np.ndarray:
        """Characteristic function E[exp(i u D)]."""
        p, n = self.params, self.name
        u = np.asarray(u, dtype=np.float64)
        if n == "degenerate":
            return np.exp(1j * u * p["alpha"])
        if n == "gaussian":
            return np.exp(1j * u * p["mu"] - 0.5 * (u * p["sd"]) ** 2)
        if n == "gamma":
            return (1.0 - 1j * u * p["theta"]) ** (-p["k"])
        if n == "rademacher":
            return p["p"] * np.exp(1j * u) + (1.0 - p["p"]) * np.exp(-1j * u)
        f = self.pmf()
        d = np.arange(f.size, dtype=np.float64)
        return np.exp(1j * np.outer(u.ravel(), d)) @ f


def _comb(n: int, k: int) -> float:
    return float(np.exp(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)))


def degenerate(alpha: float) -> Mark:
    return Mark("degenerate", f"D = {alpha:g} (scaled Poisson)", {"alpha": alpha})


def gaussian(mu: float, sd: float) -> Mark:
    return Mark("gaussian", f"D ~ N({mu:g}, {sd:g}²) (the article)", {"mu": mu, "sd": sd})


def gamma(k: float, theta: float) -> Mark:
    lab = "exponential" if k == 1 else "gamma"
    return Mark("gamma", f"D ~ {lab}, k = {k:g}, θ = {theta:g} (Tweedie)", {"k": k, "theta": theta})


def geometric(theta: float) -> Mark:
    return Mark("geometric", f"D ~ Geom({theta:g}) on 1, 2, … (Pólya–Aeppli)", {"theta": theta})


def logarithmic(q: float) -> Mark:
    return Mark("logarithmic", f"D ~ Log({q:g}) (negative binomial)", {"q": q})


def rademacher(p: float) -> Mark:
    return Mark("rademacher", f"D = ±1, P(+1) = {p:g} (Skellam)", {"p": p})


# ------------------------------------------------------------------------- sampling
def cpp_values(lam: float, mark: Mark, size: int, rng: np.random.Generator) -> np.ndarray:
    """``size`` independent draws of Y = sum_{i <= N} D_i, N ~ Poisson(lam), by the definition."""
    N = rng.poisson(lam, size)
    D = mark.sample(int(N.sum()), rng)
    return np.bincount(np.repeat(np.arange(size), N), weights=D, minlength=size)


def cpp_path(rate: float, T: float, mark: Mark, rng: np.random.Generator):
    """One path on [0, T] -> (jump times, value after each jump)."""
    n = rng.poisson(rate * T)
    times = np.sort(rng.uniform(0.0, T, n))
    return times, np.cumsum(mark.sample(n, rng))


def path_on_grid(times: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(times, grid, side="right")
    return np.concatenate([[0.0], values])[idx]


# ---------------------------------------------------------------------- the moments
def cumulants(lam: float, mark: Mark, orders=(1, 2, 3, 4)) -> np.ndarray:
    return np.array([lam * mark.raw_moment(m) for m in orders])


def summary_from_cumulants(k: np.ndarray) -> dict:
    return {"mean": k[0], "variance": k[1], "skewness": k[2] / k[1] ** 1.5, "excess kurtosis": k[3] / k[1] ** 2}


def summary_of_sample(y: np.ndarray) -> dict:
    return {"mean": float(np.mean(y)), "variance": float(np.var(y)), "skewness": float(stats.skew(y)),
            "excess kurtosis": float(stats.kurtosis(y))}


def dispersion(mark: Mark) -> float:
    """Variance-to-mean ratio of the CPP, E[D^2] / E[D] (the 'a' of the noise model)."""
    return mark.raw_moment(2) / mark.raw_moment(1)


# ------------------------------------------------------------------ exact lattice laws
def panjer(lam: float, f: np.ndarray, smax: int) -> np.ndarray:
    """Law of Y on 0..smax for marks with pmf f on 0, 1, 2, .. (Panjer recursion)."""
    f = np.asarray(f, dtype=np.float64)
    fj = np.zeros(smax + 1)
    fj[:min(f.size, smax + 1)] = f[:smax + 1]
    j = np.arange(smax + 1, dtype=np.float64)
    jf = j * fj
    g = np.zeros(smax + 1)
    g[0] = np.exp(-lam * (1.0 - fj[0]))
    for s in range(1, smax + 1):
        g[s] = lam / s * np.dot(jf[1:s + 1], g[s - 1::-1])
    return g


def fft_law(lam: float, f: np.ndarray, n: int, offset: int = 0) -> np.ndarray:
    """Law of Y on a circle of n points from the mark pmf f on offset, offset + 1, ..

    Index i of the result is the value i (mod n); with marks of both signs set
    ``offset`` to the smallest mark and read negative values at the end.
    """
    fc = np.zeros(n)
    for i, v in enumerate(np.asarray(f, dtype=np.float64)):
        fc[(i + offset) % n] += v
    g = np.real(np.fft.ifft(np.exp(lam * (np.fft.fft(fc) - 1.0))))
    return np.maximum(g, 0.0)


def polya_aeppli_pmf(k: np.ndarray, lam: float, theta: float) -> np.ndarray:
    """P(Y = k) for geometric marks on 1, 2, ..: e^-lam sum_j lam^j/j! C(k-1, j-1) theta^j (1-theta)^(k-j)."""
    k = np.atleast_1d(np.asarray(k, dtype=np.int64))
    out = np.empty(k.size)
    for i, kk in enumerate(k):
        if kk == 0:
            out[i] = np.exp(-lam)
            continue
        j = np.arange(1, kk + 1, dtype=np.float64)
        lt = (-lam + j * np.log(lam) - gammaln(j + 1) + gammaln(kk) - gammaln(j) - gammaln(kk - j + 1)
              + j * np.log(theta) + (kk - j) * np.log1p(-theta))
        out[i] = np.exp(logsumexp(lt))
    return out


def negbin_from_logarithmic(lam: float, q: float):
    """Exact law of the CPP with Log(q) marks: scipy nbinom(r, p) with r = -lam / ln(1 - q), p = 1 - q."""
    return stats.nbinom(-lam / np.log1p(-q), 1.0 - q)


def skellam_from_rademacher(lam: float, p: float):
    return stats.skellam(lam * p, lam * (1.0 - p))


def gaussian_cpp_density(y: np.ndarray, lam: float, mu: float, sd: float, nmax: int | None = None):
    """Density of the continuous part (y != 0) and the atom e^-lam at 0, Gaussian marks."""
    nmax = nmax or int(lam + 12 * np.sqrt(lam) + 20)
    n = np.arange(1, nmax + 1, dtype=np.float64)[:, None]
    y = np.asarray(y, dtype=np.float64)[None, :]
    lt = (-lam + n * np.log(lam) - gammaln(n + 1) - 0.5 * np.log(2 * np.pi * n * sd * sd)
          - (y - n * mu) ** 2 / (2 * n * sd * sd))
    return np.exp(logsumexp(lt, axis=0)), float(np.exp(-lam))


def tweedie_density(y: np.ndarray, lam: float, k: float, theta: float, nmax: int | None = None):
    """Compound Poisson-gamma (Tweedie): density for y > 0 and the atom e^-lam at 0."""
    nmax = nmax or int(lam + 12 * np.sqrt(lam) + 20)
    n = np.arange(1, nmax + 1, dtype=np.float64)[:, None]
    y = np.maximum(np.asarray(y, dtype=np.float64), 1e-300)[None, :]
    lt = -lam + n * np.log(lam) - gammaln(n + 1) + stats.gamma.logpdf(y, n * k, scale=theta)
    return np.exp(logsumexp(lt, axis=0)), float(np.exp(-lam))


def tweedie_parameters(lam: float, k: float, theta: float) -> dict:
    """(mean mu, power p, dispersion phi) of the compound Poisson-gamma law: Var = phi mu^p."""
    mu = lam * k * theta
    p = (k + 2.0) / (k + 1.0)
    var = lam * k * (k + 1.0) * theta ** 2
    return {"mu": mu, "p": p, "phi": var / mu ** p}
