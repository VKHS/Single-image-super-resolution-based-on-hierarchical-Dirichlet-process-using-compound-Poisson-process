"""Mixed Poisson laws and Cox (doubly stochastic) processes (scenario S6 of docs/10).

Mixed Poisson   N | Lambda ~ Poisson(Lambda) with a random mean Lambda:
                E N = E Lambda,  Var N = E Lambda + Var Lambda  (over-dispersion).
                Lambda = m G, G ~ Gamma(L, 1/L) gives the negative binomial NB(L, L / (L + m)),
                Var N = m + m^2 / L - the quadratic variance of a fluctuating source.
Cox process     a Poisson process whose intensity is itself random (Cox 1955); the
                log-Gaussian Cox process (LGCP, Moller, Syversveen and Waagepetersen 1998)
                takes lambda(u) = exp(mu + sigma Z(u)) with Z a unit Gaussian field of
                correlation C(r):  E lambda = exp(mu + sigma^2 / 2), pair correlation
                g(r) = exp(sigma^2 C(r)), and the counts of a window W have
                Var N(W) = E N(W) + E[lambda]^2 sum_{u, v in W} (g(u - v) - 1).
Compound Cox    marks on the events of a Cox process,
                E Y = E Lambda E D,   Var Y = E Lambda E D^2 + Var Lambda (E D)^2 .
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .compound import Mark


# --------------------------------------------------------------------- mixed Poisson
def gamma_mixed_poisson(mean, L: float, rng: np.random.Generator, size=None) -> np.ndarray:
    """N ~ Poisson(mean G), G ~ Gamma(L, 1/L): the negative binomial with Var = mean + mean^2 / L."""
    mean = np.asarray(mean, dtype=np.float64)
    shape = mean.shape if size is None else size
    G = rng.gamma(L, 1.0 / L, shape)
    return rng.poisson(mean * G).astype(np.float64)


def negbin_law(mean: float, L: float):
    """scipy law of the gamma-mixed Poisson count."""
    return stats.nbinom(L, L / (L + mean))


# ------------------------------------------------------------------- Gaussian fields
def gaussian_kernel_spectrum(shape, corr_len: float) -> np.ndarray:
    """Fourier transform of a periodic Gaussian smoothing kernel normalised to sum(h^2) = 1."""
    H, W = shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    S = np.exp(-2.0 * (np.pi * corr_len) ** 2 * (fx * fx + fy * fy))     # FT of exp(-r^2 / (2 l^2))
    return S / np.sqrt(np.sum(np.abs(S) ** 2) / (H * W))                   # Parseval: sum h^2 = 1


def gaussian_field(shape, corr_len: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary unit-variance Gaussian field (periodic), correlation exactly ``field_correlation``."""
    S = gaussian_kernel_spectrum(shape, corr_len)
    return np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal(shape)) * S))


def field_correlation(shape, corr_len: float) -> np.ndarray:
    """C(r) of ``gaussian_field`` on the periodic grid: the autocorrelation of the kernel."""
    S = gaussian_kernel_spectrum(shape, corr_len)
    return np.real(np.fft.ifft2(np.abs(S) ** 2))


def lgcp(shape, mu: float, sigma: float, corr_len: float, rng: np.random.Generator):
    """Log-Gaussian Cox process on a pixel grid -> (intensity per pixel, counts per pixel)."""
    lam = np.exp(mu + sigma * gaussian_field(shape, corr_len, rng))
    return lam, rng.poisson(lam).astype(np.float64)


def lgcp_window_variance(shape, mu: float, sigma: float, corr_len: float, w: int) -> tuple[float, float]:
    """(E N, Var N) of the count of a w x w window of the LGCP."""
    C = field_correlation(shape, corr_len)
    m = np.exp(mu + 0.5 * sigma * sigma)
    lags = np.arange(-(w - 1), w)
    mult = (w - np.abs(lags))                        # number of pixel pairs at each lag (per axis)
    Cl = C[np.ix_(lags % shape[0], lags % shape[1])]
    pairs = np.sum(np.outer(mult, mult) * (np.exp(sigma * sigma * Cl) - 1.0))
    EN = m * w * w
    return EN, EN + m * m * pairs


def window_counts(counts: np.ndarray, w: int) -> np.ndarray:
    """Sums of non-overlapping w x w windows."""
    H, W = (counts.shape[0] // w) * w, (counts.shape[1] // w) * w
    c = counts[:H, :W]
    return c.reshape(H // w, w, W // w, w).sum(axis=(1, 3)).ravel()


# ---------------------------------------------------------------------- compound Cox
def compound_cox(Lambda: np.ndarray, mark: Mark, rng: np.random.Generator) -> np.ndarray:
    """Y = sum_{i <= N} D_i with N | Lambda ~ Poisson(Lambda), one value per entry of Lambda."""
    Lambda = np.asarray(Lambda, dtype=np.float64).ravel()
    N = rng.poisson(Lambda)
    D = mark.sample(int(N.sum()), rng)
    return np.bincount(np.repeat(np.arange(Lambda.size), N), weights=D, minlength=Lambda.size)


def compound_cox_moments(E_lam: float, Var_lam: float, mark: Mark) -> tuple[float, float]:
    m1, m2 = mark.raw_moment(1), mark.raw_moment(2)
    return E_lam * m1, E_lam * m2 + Var_lam * m1 * m1


def fano(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.var(x) / np.mean(x))
