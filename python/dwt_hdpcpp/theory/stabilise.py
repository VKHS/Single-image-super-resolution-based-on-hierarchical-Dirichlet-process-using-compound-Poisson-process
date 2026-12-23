"""Second-order variance stabilisation of compound Poisson noise (docs/11, Sect. 11.3, Theorem 6).

A pixel of mean x holds Y = sum_{i<=N} D_i + N(0, sigma^2), N ~ Poisson(x / E D), with cumulants a_m x,
a_m = E[D^m] / E[D] (a = a_2 the dispersion; sigma^2 is added to the second).  For the square-root transform

    f_c(y) = (2 / sqrt(a)) sqrt(max(y + sigma^2 / a + c, 0))

the variance is

    Var f_c(Y) = 1 + (7 a / 8 - a_3 / (2 a) - c) / x + O(x^-2),

so the offset that removes the first-order term depends on the third moment of the marks:

    c* = 7 a / 8 - a_3 / (2 a) .

Poisson counts give Anscombe's 3/8; the generalised Anscombe transform uses 3 a / 8 for every law, which is
c* only when a_3 = a^2, i.e. for marks of a single size.

law                 marks D                      a               a_3 / a              c*
------------------  ---------------------------  --------------  -------------------  --------------------------
poisson             alpha                        alpha           alpha                3 alpha / 8
exponential         Exp(g) (EMCCD register)      2 g             3 g                  g / 4
gaussian            N(alpha, s^2), r = s^2/alpha^2   alpha (1 + r)   alpha (1 + 3 r) / (1 + r)  see formula
borel               Borel(n) (afterpulses)       1 / (1 - n)^2   (1 + 2 n) / (1 - n)^2   (3/8 - n) / (1 - n)^2
geometric           Geom(theta) on 1, 2, ..      (2 - theta) / theta   ...            see formula

``MatchedVST`` applies f_{c*} and inverts it with the **exact unbiased inverse**: x -> E[f(Y) | x] is computed
from the law itself (lattice laws by the FFT of the characteristic function, the exponential law from its Bessel
density, Gaussian marks as a Poisson mixture) and tabulated.  The read noise enters through

    E sqrt((z + xi)_+) = int_0^inf 2 r^2 phi(r^2 - z) dr ,   xi ~ N(0, 1),

whose integrand is smooth, unlike the square root itself at its zero (``root_mean``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammaln, i1e
from scipy.stats import norm

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(48)
_GH_W = _GH_W / _GH_W.sum()
_GL_X, _GL_W = np.polynomial.legendre.leggauss(96)


def root_mean(z) -> np.ndarray:
    """E sqrt(max(z + xi, 0)) for xi ~ N(0, 1)."""
    z = np.asarray(z, dtype=np.float64)
    lo, hi = np.sqrt(np.maximum(z - 9.0, 0.0)), np.sqrt(np.maximum(z + 9.0, 0.0))
    h, m = 0.5 * (hi - lo)[..., None], 0.5 * (hi + lo)[..., None]
    r = m + h * _GL_X
    return np.sum(h * _GL_W * 2.0 * r * r * np.exp(-0.5 * (r * r - z[..., None]) ** 2), axis=-1) / np.sqrt(2.0 * np.pi)


# ------------------------------------------------------------------------ the laws
@dataclass(frozen=True)
class CompoundNoise:
    """Compound Poisson noise with mean x: marks of the family ``key`` and Gaussian read noise ``sigma``."""

    key: str
    params: dict = field(default_factory=dict)
    sigma: float = 0.0

    # ---------------------------------------------------------------- marks
    def mark_moments(self) -> tuple:
        """E D^m, m = 1..4."""
        p, k = self.params, self.key
        if k == "poisson":
            al = p.get("alpha", 1.0)
            return al, al ** 2, al ** 3, al ** 4
        if k == "exponential":
            g = p["g"]
            return g, 2 * g ** 2, 6 * g ** 3, 24 * g ** 4
        if k == "gaussian":
            m, v = p["alpha"], p["sd"] ** 2
            return m, m * m + v, m ** 3 + 3 * m * v, m ** 4 + 6 * m * m * v + 3 * v * v
        if k == "borel":
            n = p["n"]
            c1, c2, c3, c4 = 1 / (1 - n), n / (1 - n) ** 3, n * (1 + 2 * n) / (1 - n) ** 5, \
                n * (1 + 8 * n + 6 * n * n) / (1 - n) ** 7                        # cumulants of Borel(n)
            return c1, c2 + c1 ** 2, c3 + 3 * c2 * c1 + c1 ** 3, \
                c4 + 4 * c3 * c1 + 3 * c2 ** 2 + 6 * c2 * c1 ** 2 + c1 ** 4
        if k == "geometric":
            t = p["theta"]
            return 1 / t, (2 - t) / t ** 2, (6 - 6 * t + t * t) / t ** 3, (2 - t) * (12 - 12 * t + t * t) / t ** 4
        raise ValueError(k)

    @property
    def ratios(self) -> tuple:
        """(a, a_3, a_4) = E D^m / E D."""
        m = self.mark_moments()
        return m[1] / m[0], m[2] / m[0], m[3] / m[0]

    def variance(self, x):
        return self.ratios[0] * np.asarray(x, dtype=np.float64) + self.sigma ** 2

    def lattice_pmf(self, dmax: int):
        """pmf of the marks on 0..dmax (lattice laws; the scaled Poisson law in units of alpha)."""
        d = np.arange(dmax + 1, dtype=np.float64)
        if self.key == "poisson":
            return (d == 1).astype(np.float64)
        if self.key == "borel":
            n = self.params["n"]
            with np.errstate(divide="ignore", invalid="ignore"):
                lp = -n * d + (d - 1) * np.log(np.maximum(n * d, 1e-300)) - gammaln(d + 1)
            return np.where(d >= 1, np.exp(lp), 0.0)
        if self.key == "geometric":
            t = self.params["theta"]
            return np.where(d >= 1, t * (1 - t) ** np.maximum(d - 1, 0), 0.0)
        return None

    # ---------------------------------------------------------------- sampling
    def sample(self, x, rng: np.random.Generator) -> np.ndarray:
        x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
        m1, p, k = self.mark_moments()[0], self.params, self.key
        N = rng.poisson(x / m1)
        if k == "poisson":
            y = m1 * N.astype(np.float64)
        elif k == "exponential":
            y = np.where(N > 0, rng.gamma(np.maximum(N, 1), p["g"]), 0.0)
        elif k == "gaussian":
            y = p["alpha"] * N + p["sd"] * np.sqrt(N) * rng.standard_normal(x.shape)
        elif k == "borel":                                  # total progeny: generations of Poisson(n) offspring
            y = gen = N.astype(np.int64)
            while np.any(gen > 0):
                gen = rng.poisson(p["n"] * gen)
                y = y + gen
            y = y.astype(np.float64)
        elif k == "geometric":                              # sum of N geometric marks = N + NB(N, theta)
            y = N + np.where(N > 0, rng.negative_binomial(np.maximum(N, 1), p["theta"]), 0)
        else:
            raise ValueError(k)
        return y + self.sigma * rng.standard_normal(x.shape) if self.sigma > 0 else np.asarray(y, dtype=np.float64)

    # ---------------------------------------------------------------- exact expectations
    def expect(self, fn, x: np.ndarray) -> np.ndarray:
        """E[fn(Y) | x] for every x, from the law of Y (fn vectorised and smooth; may return several rows)."""
        def g(m, sd):
            sd = np.broadcast_to(sd, np.shape(m))
            return np.tensordot(np.asarray(fn(np.asarray(m)[..., None] + sd[..., None] * _GH_X)), _GH_W, axes=(-1, 0))
        return self.expect_normal(g, x)

    def expect_normal(self, g, x: np.ndarray) -> np.ndarray:
        """E[g(m, sd) | x], where Y given its events is N(m, sd^2): g is the expectation of a function over that law."""
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        a, m1 = self.ratios[0], self.mark_moments()[0]
        s = self.sigma
        out = []
        if self.key == "exponential":
            b = self.params["g"]
            t, w = np.polynomial.legendre.leggauss(400)
            zero = np.asarray(g(np.zeros(1), s))[..., 0]
            for xi in x:
                lam = xi / b
                sd = np.sqrt(a * xi)
                r0, r1 = np.sqrt(max(xi - 11 * sd - 10 * b, 0.0)), np.sqrt(xi + 14 * sd + 40 * b)
                r = 0.5 * (r1 - r0) * t + 0.5 * (r1 + r0)     # y = r^2; density 2 sqrt(lam/b) e^{..} I_1
                z = 2 * r * np.sqrt(lam / b)
                p = 2 * np.sqrt(lam / b) * i1e(z) * np.exp(z - lam - r * r / b)
                out.append(np.asarray(g(r * r, s)) @ (0.5 * (r1 - r0) * w * p) + np.exp(-lam) * zero)
        elif self.key == "gaussian":
            al, v = self.params["alpha"], self.params["sd"] ** 2
            for xi in x:
                lam = xi / al
                n = np.arange(0, int(lam + 14 * np.sqrt(lam + 1) + 30))
                p = np.exp(-lam + n * np.log(max(lam, 1e-300)) - gammaln(n + 1)) if lam > 0 else (n == 0).astype(float)
                out.append(np.asarray(g(al * n, np.sqrt(n * v + s * s))) @ p)
        else:
            unit = m1 if self.key == "poisson" else 1.0
            xm = float(x.max())
            top = int((xm + 14 * np.sqrt(a * xm + 1) + 60 * a) / unit) + 8
            n = 1 << int(np.ceil(np.log2(2 * top)))
            phi = np.fft.rfft(self.lattice_pmf(n - 1))
            F = np.asarray(g(unit * np.arange(n, dtype=np.float64), s))
            for xi in x:
                p = np.maximum(np.fft.irfft(np.exp(xi / m1 * (phi - 1.0)), n), 0.0)
                out.append(F @ (p / p.sum()))
        return np.moveaxis(np.asarray(out), 0, -1)

    @property
    def label(self) -> str:
        p = self.params
        txt = {"poisson": f"Poisson, α = {p.get('alpha', 1.0):g}", "exponential": f"EMCCD, g = {p.get('g', 0):g}",
               "gaussian": f"Gaussian marks, α = {p.get('alpha', 0):g}, σ_D = {p.get('sd', 0):g}",
               "borel": f"afterpulsing, n = {p.get('n', 0):g}", "geometric": f"geometric marks, θ = {p.get('theta', 0):g}"}
        return txt[self.key] + (f", σ_r = {self.sigma:g}" if self.sigma else "")


# ------------------------------------------------------------------------ the transform
def matched_offset(a: float, a3: float) -> float:
    """c* = 7 a / 8 - a_3 / (2 a): the offset that makes the variance 1 + O(x^-2)."""
    return 0.875 * a - 0.5 * a3 / a


def second_order_coefficient(a: float, a3: float, a4: float, sigma: float = 0.0) -> float:
    """Coefficient of x^-2 in the variance at c* (1/16 for Poisson counts, Anscombe 1948)."""
    return (13 * a ** 4 - 13 * a * a * a3 + 5 * a * a4 - 4 * a3 * a3 + 8 * a3 * sigma * sigma) / (16 * a * a)


@dataclass
class MatchedVST:
    """f_c for a compound law with the exact unbiased inverse; c = None takes c*, c = "gat" takes 3 a / 8."""

    law: CompoundNoise
    c: float | str | None = None
    xmax: float = 400.0
    _tab: tuple | None = field(default=None, repr=False)

    @property
    def offset(self) -> float:
        a, a3, _ = self.law.ratios
        if self.c is None:
            return matched_offset(a, a3)
        return 0.375 * a if self.c == "gat" else float(self.c)

    @property
    def _shift(self) -> float:
        return self.law.sigma ** 2 / self.law.ratios[0] + self.offset

    def forward(self, y) -> np.ndarray:
        return 2.0 / np.sqrt(self.law.ratios[0]) * np.sqrt(np.maximum(np.asarray(y, dtype=np.float64) + self._shift, 0.0))

    def _mean_normal(self, m, sd):
        """E f(Y) for Y ~ N(m, sd^2), sd >= 0."""
        m, sd = np.broadcast_arrays(np.asarray(m, dtype=np.float64), np.asarray(sd, dtype=np.float64))
        t = np.where(sd > 0, sd, 1.0)
        return np.where(sd > 0, 2.0 / np.sqrt(self.law.ratios[0]) * np.sqrt(t) * root_mean((m + self._shift) / t), self.forward(m))

    def _square_normal(self, m, sd):
        """E f(Y)^2 for Y ~ N(m, sd^2)."""
        m, sd = np.broadcast_arrays(np.asarray(m, dtype=np.float64), np.asarray(sd, dtype=np.float64))
        t = np.where(sd > 0, sd, 1.0)
        z = (m + self._shift) / t
        return np.where(sd > 0, 4.0 / self.law.ratios[0] * t * (z * norm.cdf(z) + norm.pdf(z)), self.forward(m) ** 2)

    def mean(self, x) -> np.ndarray:
        """E[f(Y) | x]."""
        return self.law.expect_normal(self._mean_normal, x)

    def moments(self, x) -> tuple[np.ndarray, np.ndarray]:
        """Mean and variance of f(Y) given x."""
        m = self.mean(x)
        return m, self.law.expect_normal(self._square_normal, x) - m ** 2

    def table(self) -> tuple:
        if self._tab is None:
            a = self.law.ratios[0]
            x = a * np.concatenate([np.linspace(0.0, 1.0, 41)[:-1], np.geomspace(1.0, max(self.xmax / a, 2.0), 260)])
            self._tab = (x, self.mean(x))
        return self._tab

    def asymptotic_inverse(self, D) -> np.ndarray:
        """a D^2 / 4 + a / 4 - c - sigma^2 / a: unbiased up to O(1/x) (Theorem 6)."""
        a = self.law.ratios[0]
        return 0.25 * a * np.asarray(D, dtype=np.float64) ** 2 + 0.25 * a - self.offset - self.law.sigma ** 2 / a

    def inverse(self, D) -> np.ndarray:
        """Exact unbiased inverse E[f(Y) | x] -> x: the asymptotic inverse plus its tabulated correction."""
        x, Ef = self.table()
        D = np.asarray(D, dtype=np.float64)
        corr = np.interp(D, Ef, x - self.asymptotic_inverse(Ef))
        return np.where(D <= Ef[0], 0.0, np.maximum(self.asymptotic_inverse(D) + corr, 0.0))

    @property
    def label(self) -> str:
        return f"f_c, c = {self.offset:.3g}"
