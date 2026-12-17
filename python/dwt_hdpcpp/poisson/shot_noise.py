"""Shot noise: the filtered (compound) Poisson process (scenario S7 of docs/10).

    X(t) = sum_i D_i h(t - tau_i) ,   tau_i an HPP of rate lambda, D_i i.i.d. marks

Campbell's theorem (Rice 1944) gives every cumulant, kappa_m = lambda E[D^m] int h^m:

    E X = lambda E[D] int h ,   Var X = lambda E[D^2] int h^2 ,
    Cov(X(t), X(t + s)) = lambda E[D^2] int h(u) h(u + s) du ,

so the skewness kappa_3 / kappa_2^{3/2} falls as lambda^{-1/2} and the shot noise
tends to a Gaussian process at high rates.  With h a box of unit length the
value is the compound Poisson count of the window - shot noise is the CPP seen
through a linear filter.

The discrete version used here bins the arrivals in steps of dt (the counts of
the bins are independent Poisson(lambda dt) variables, the marks of a bin add)
and convolves with the kernel averaged over every bin, h_k; its moments are the
sums lambda dt E[D^m] sum_k h_k^m, which converge to the integrals as dt -> 0
(the mean exactly, the variance to O(dt^2)).

In the image plane the same construction is photon noise blurred by a point
spread function after detection (cross-talk, a scintillator, a blur applied to a
photon-count image):  y = h * (alpha N),  N ~ Poisson(x / alpha) per pixel, so

    E y = h * x ,   Var y = alpha (h^2 * x) ,   Cov(y_u, y_v) = alpha sum_w h(u - w) h(v - w) x(w):

the noise is no longer white, and its variance is alpha sum(h^2) x on flat regions.
``correlated_shot_noise`` keeps the signal and filters only the fluctuation,
y = x + h * (alpha N - x) - the noise of a photon image after resampling or binning.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve

from .compound import Mark


def exponential_kernel(tau: float, dt: float, length: float | None = None) -> np.ndarray:
    """h(t) = exp(-t / tau) (an RC detector response), averaged over every bin [k dt, (k + 1) dt).

    With the bin average sum_k h_k dt = int h exactly, and sum_k h_k^2 dt = int h^2 (1 - dt^2 / (12 tau^2) + ..).
    """
    length = length or 12.0 * tau
    k = np.arange(0.0, length, dt)
    return tau * (1.0 - np.exp(-dt / tau)) / dt * np.exp(-k / tau)


def shot_noise_1d(rate: float, T: float, mark: Mark, kernel: np.ndarray, dt: float,
                  rng: np.random.Generator) -> np.ndarray:
    """X on the grid 0, dt, .. of [0, T) (the kernel's length of history is simulated first)."""
    nk = kernel.size
    nbin = int(round(T / dt)) + nk
    n = rng.poisson(rate * dt, nbin)
    M = np.bincount(np.repeat(np.arange(nbin), n), weights=mark.sample(int(n.sum()), rng), minlength=nbin)
    X = np.convolve(M, kernel)[:nbin]
    return X[nk:]


def campbell_1d(rate: float, mark: Mark, kernel: np.ndarray, dt: float, lags: int = 0) -> dict:
    """Mean, variance, third cumulant and autocovariance (lags 0..lags) of the discrete shot noise."""
    a = rate * dt
    h = kernel
    acov = np.array([a * mark.raw_moment(2) * np.dot(h[:h.size - s], h[s:]) for s in range(lags + 1)])
    return {"mean": a * mark.raw_moment(1) * h.sum(), "variance": a * mark.raw_moment(2) * np.sum(h * h),
            "kappa3": a * mark.raw_moment(3) * np.sum(h ** 3), "acov": acov}


def gaussian_psf(sigma: float, radius: int | None = None) -> np.ndarray:
    radius = radius if radius is not None else int(np.ceil(4 * sigma))
    r = np.arange(-radius, radius + 1)
    g = np.exp(-0.5 * (r / sigma) ** 2)
    h = np.outer(g, g)
    return h / h.sum()


def psf_shot_noise(x: np.ndarray, alpha: float, psf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """y = h * (alpha N), N ~ Poisson(x / alpha): photon noise blurred after detection."""
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    N = rng.poisson(x / alpha).astype(np.float64)
    return convolve(alpha * N, psf, mode="reflect")


def correlated_shot_noise(x: np.ndarray, psf: np.ndarray, rng: np.random.Generator, alpha: float = 1.0) -> np.ndarray:
    """y = x + h * (alpha N - x), N ~ Poisson(x / alpha): photon noise filtered by h around an unchanged signal.

    The noise of a photon-count image after resampling or binning: mean x,
    Var y = alpha sum_w h(u - w)^2 x(w) (alpha sum(h^2) x on flat regions), correlation (h * h~)(r) / sum(h^2).
    """
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    return x + convolve(alpha * rng.poisson(x / alpha).astype(np.float64) - x, psf, mode="reflect")


def psf_shot_moments(x: np.ndarray, alpha: float, psf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(E y, Var y) of ``psf_shot_noise`` (Campbell's theorem in the plane)."""
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    return convolve(x, psf, mode="reflect"), alpha * convolve(x, psf * psf, mode="reflect")


def psf_correlation(psf: np.ndarray) -> np.ndarray:
    """Correlation of the blurred noise on a flat region: (h * h~)(r) / sum(h^2)."""
    from scipy.signal import fftconvolve
    c = fftconvolve(psf, psf[::-1, ::-1])
    return c / np.sum(psf * psf)
