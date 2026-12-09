"""Quality metrics of the super-resolution benchmarks (PSNR, SSIM on the 0..255 scale).

* PSNR - 10 log10(255^2 / MSE).
* SSIM - Wang et al. 2004: 11 x 11 Gaussian window (sigma 1.5), K = (0.01, 0.03),
         mean over the 'valid' region (MATLAB ``ssim_index`` of the benchmarks).
* ``shave`` - the s-pixel border that the benchmark protocol excludes.

``matlab/core/hc_psnr.m`` and ``hc_ssim.m`` implement the same definitions.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

PEAK = 255.0


def shave(img: np.ndarray, border: int) -> np.ndarray:
    if border <= 0:
        return img
    return img[border:-border, border:-border]


def mse(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.mean(d * d))


def psnr(ref: np.ndarray, test: np.ndarray, border: int = 0, peak: float = PEAK) -> float:
    e = mse(shave(ref, border), shave(test, border))
    return float("inf") if e == 0 else 10.0 * np.log10(peak * peak / e)


def gaussian_window(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    r = (size - 1) / 2.0
    x = np.arange(-r, r + 1)
    g = np.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / (2.0 * sigma * sigma))
    return g / g.sum()


def ssim(ref: np.ndarray, test: np.ndarray, border: int = 0, peak: float = PEAK) -> float:
    x = shave(np.asarray(ref, dtype=np.float64), border)
    y = shave(np.asarray(test, dtype=np.float64), border)
    w = gaussian_window()
    C1 = (0.01 * peak) ** 2
    C2 = (0.03 * peak) ** 2

    def f(a):
        return fftconvolve(a, w[::-1, ::-1], mode="valid")

    mx, my = f(x), f(y)
    sxx = f(x * x) - mx * mx
    syy = f(y * y) - my * my
    sxy = f(x * y) - mx * my
    m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
    return float(m.mean())
