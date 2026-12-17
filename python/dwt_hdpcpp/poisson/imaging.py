"""Image-formation noise from the Poisson family, and its variance-stabilising transforms (S11 of docs/10).

A pixel of mean grey level x (one count = one grey level) is observed through one
of six members of the Poisson family:

key               model                                              variance V(x)
poisson           y ~ Poisson(x)                                      x
poisson_gaussian  y = Poisson(x) + N(0, s_r^2)                        x + s_r^2
emccd             N ~ Poisson(x / g), y = sum_{i<=N} D_i, D ~ Exp(g)    2 g x        (compound Poisson-gamma)
negbin            y ~ Poisson(x G), G ~ Gamma(L, 1/L)                  x + x^2 / L  (mixed Poisson)
afterpulse        N ~ Poisson(x (1 - n)), each with a Borel(n) cluster  x / (1 - n)^2 (Hawkes / CPP with Borel marks)
correlated_shot   y = x + h * (aN - x), N ~ Poisson(x / a)             a sum(h^2) x, correlated (filtered shot noise)

The first five are compound or mixed Poisson counts of independent pixels; the
variance is linear in x for the compound laws (dispersion a = E[D^2] / E[D]) and
quadratic for the mixed law.  The method's denoiser (``denoise.denoise``)
stabilises the variance, shrinks the learned wavelet coefficients and inverts the
transform.  The matching transforms are

* the generalised Anscombe transform (GAT) with the model's dispersion a and
  read noise s_r - every compound law, whatever its marks, because only the
  variance function enters;
* for the negative binomial f(y) = 2 sqrt(L - 1/2) asinh(sqrt((y + 3/8) / (L - 3/4)))
  (Anscombe 1948), whose variance is within 0.6 % of 1 from a mean of 5 counts
  on and within 0.1 % from 20 counts (L = 10 and 50), with the exact unbiased inverse E[f(y) | x] -> x tabulated
  from the negative-binomial pmf (the construction of Makitalo and Foi for Poisson
  noise);
* for the filtered shot noise the GAT with dispersion a sum(h^2) makes the variance 1, but
  the noise stays correlated, (h * w) / ||h||: its matched denoiser also uses the
  noise power of that covariance in every sub-band (``denoise.subband_noise_power``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from ..degradation import compound_poisson_noise
from ..denoise import gat, inverse_gat
from .hawkes import afterpulse_counts
from .shot_noise import correlated_shot_noise, gaussian_psf


# ----------------------------------------------------------------------------- VSTs
@dataclass
class GAT:
    """Generalised Anscombe transform for Var = a x + s_r^2, closed-form unbiased inverse."""
    a: float = 1.0
    sigma_r: float = 0.0

    def forward(self, y):
        return gat(y, self.a, self.sigma_r)

    def inverse(self, D):
        return inverse_gat(D, self.a, self.sigma_r)

    @property
    def label(self) -> str:
        return f"GAT a = {self.a:.3g}" + (f", σr = {self.sigma_r:g}" if self.sigma_r else "")


@dataclass
class NegBinVST:
    """Anscombe's transform of the negative binomial with the exact unbiased inverse (tabulated)."""
    L: float
    xmax: float = 2000.0
    _tab: tuple = field(default=None, repr=False)

    def forward(self, y):
        L = self.L
        y = np.maximum(np.asarray(y, dtype=np.float64), 0.0)
        return 2.0 * np.sqrt(L - 0.5) * np.arcsinh(np.sqrt((y + 0.375) / (L - 0.75)))

    def expected(self, x: np.ndarray) -> np.ndarray:
        """E[f(y) | x] under the negative binomial of mean x."""
        out = np.empty(x.size)
        for i, m in enumerate(x):
            if m <= 0:
                out[i] = float(self.forward(0.0))
                continue
            law = stats.nbinom(self.L, self.L / (self.L + m))
            k = np.arange(0, int(law.ppf(1.0 - 1e-13)) + 2)
            out[i] = float(np.sum(law.pmf(k) * self.forward(k)))
        return out

    def table(self):
        if self._tab is None:
            x = np.concatenate([np.linspace(0.0, 1.0, 41)[:-1], np.geomspace(1.0, self.xmax, 360)])
            self._tab = (x, self.expected(x))
        return self._tab

    def inverse(self, D):
        x, Ef = self.table()
        D = np.asarray(D, dtype=np.float64)
        return np.interp(D, Ef, x, left=0.0, right=None)

    @property
    def label(self) -> str:
        return f"NB VST L = {self.L:g}"


# ---------------------------------------------------------------------- noise models
@dataclass
class NoiseModel:
    key: str
    label: str
    params: dict

    def sample(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        p, k = self.params, self.key
        x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
        if k == "poisson":
            return compound_poisson_noise(x, 1.0, 0.0, 0.0, rng)
        if k == "poisson_gaussian":
            return compound_poisson_noise(x, 1.0, 0.0, p["sigma_r"], rng)
        if k == "emccd":
            N = rng.poisson(x / p["g"])
            return np.where(N > 0, rng.gamma(np.maximum(N, 1), p["g"]), 0.0)
        if k == "negbin":
            return rng.poisson(x * rng.gamma(p["L"], 1.0 / p["L"], x.shape)).astype(np.float64)
        if k == "afterpulse":
            return afterpulse_counts(x * (1.0 - p["n"]), p["n"], rng)
        if k == "correlated_shot":
            return correlated_shot_noise(x, gaussian_psf(p["psf_sigma"]), rng, p["alpha"])
        raise ValueError(k)

    def variance(self, x: np.ndarray) -> np.ndarray:
        p, k = self.params, self.key
        x = np.asarray(x, dtype=np.float64)
        if k == "poisson":
            return x
        if k == "poisson_gaussian":
            return x + p["sigma_r"] ** 2
        if k == "emccd":
            return 2.0 * p["g"] * x
        if k == "negbin":
            return x + x * x / p["L"]
        if k == "afterpulse":
            return x / (1.0 - p["n"]) ** 2
        if k == "correlated_shot":
            h = gaussian_psf(p["psf_sigma"])
            return p["alpha"] * np.sum(h * h) * x
        raise ValueError(k)

    @property
    def dispersion(self) -> float | None:
        """a of Var = a x + s_r^2 (None for the quadratic law)."""
        p, k = self.params, self.key
        if k in ("poisson", "poisson_gaussian"):
            return 1.0
        if k == "emccd":
            return 2.0 * p["g"]
        if k == "afterpulse":
            return 1.0 / (1.0 - p["n"]) ** 2
        if k == "correlated_shot":
            h = gaussian_psf(p["psf_sigma"])
            return float(p["alpha"] * np.sum(h * h))
        return None

    def matched_vst(self):
        if self.key == "negbin":
            return NegBinVST(self.params["L"])
        return GAT(self.dispersion, self.params.get("sigma_r", 0.0))

    def noise_kernel(self) -> np.ndarray | None:
        """h of noise correlated across pixels ((h * w) / ||h|| after the transform), None if white."""
        return gaussian_psf(self.params["psf_sigma"]) if self.key == "correlated_shot" else None


def noise_models() -> list[NoiseModel]:
    """The six noise models of the noise-family study (docs/10, Sect. 10.13)."""
    return [
        NoiseModel("poisson", "Poisson", {}),
        NoiseModel("poisson_gaussian", "Poisson–Gaussian, σr = 4", {"sigma_r": 4.0}),
        NoiseModel("emccd", "EMCCD: compound Poisson–exponential, g = 1", {"g": 1.0}),
        NoiseModel("negbin", "mixed Poisson (gamma), L = 50", {"L": 50.0}),
        NoiseModel("afterpulse", "afterpulsing: Hawkes / Borel clusters, n = 0.3", {"n": 0.3}),
        NoiseModel("correlated_shot", "filtered shot noise, a = 4, Gaussian h of σ = 0.7 px",
                   {"alpha": 4.0, "psf_sigma": 0.7}),
    ]
