"""Image formation: LR degradations and the compound-Poisson noise model.

Degradations (HR -> LR, factor s)
---------------------------------
``ideal``   "LR images are derived using ideal LPF at pi/2 then down-sampled by
            factor of two" (Sect. 2 of the article), generalised to pi/s and s.
            Under the half-sample symmetric extension the ideal low-pass filter
            followed by pixel-centre decimation is exact in the DCT-II domain:
            the s-fold decimated band-limited image is

                X = (1/s) IDCT2_{n/s}( DCT2_n(Y)[:n/s, :n/s] )        (orthonormal DCTs),

            because the DCT-II basis vectors of length n, evaluated at the LR
            pixel centres s k + (s-1)/2, are the basis vectors of length n/s.
            :func:`ideal_upsample` is the exact inverse on the retained band
            (zero padding of the DCT spectrum), the best linear reconstruction
            for this degradation.
``bicubic`` MATLAB ``imresize(Y, 1/s, 'bicubic')`` (antialiased) - the
            degradation of the standard benchmark LR images.

LR images are rounded to 8 bits (``quantize``) like stored images.

Compound-Poisson image formation
--------------------------------
A pixel of mean value ``x`` collects ``N ~ Poisson(x / alpha)`` events, each
contributing a Gaussian amount ``D_i ~ N(alpha, sigma_D^2)``, plus read-out
noise ``N(0, sigma_r^2)``:

    y = sum_{i=1}^{N} D_i + n_r ,

the compound Poisson process of the article ("Y(n) = sum_{i=1}^{N(n)} D_i ...
D has Gaussian distribution").  ``E[y] = x`` and
``Var[y] = x (alpha + sigma_D^2 / alpha) + sigma_r^2`` - brighter regions are
noisier, the signature of Poisson noise.  ``sigma_D = sigma_r = 0`` gives the
scaled Poisson noise ``alpha Poisson(x / alpha)``.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn

from .resize import imresize


def modcrop(img: np.ndarray, s: int) -> np.ndarray:
    """Crop the bottom/right border so that both sides are multiples of s."""
    R, C = img.shape[:2]
    return img[: R - R % s, : C - C % s, ...]


def quantize(x: np.ndarray) -> np.ndarray:
    """Round half away from zero and clip to 0..255 (MATLAB ``uint8`` conversion)."""
    x = np.asarray(x, dtype=np.float64)
    return np.clip(np.sign(x) * np.floor(np.abs(x) + 0.5), 0.0, 255.0)


def ideal_degrade(Y: np.ndarray, s: int) -> np.ndarray:
    """Ideal low-pass at pi/s and pixel-centre decimation by s (float, not rounded)."""
    Y = np.asarray(Y, dtype=np.float64)
    R, C = Y.shape
    if R % s or C % s:
        raise ValueError("HR size must be a multiple of the scale (use modcrop)")
    Cf = dctn(Y, type=2, norm="ortho")
    return idctn(Cf[: R // s, : C // s], type=2, norm="ortho") / s


def ideal_upsample(X: np.ndarray, s: int) -> np.ndarray:
    """Band-limited (DCT zero-padding) interpolation: exact inverse of the ideal degradation."""
    X = np.asarray(X, dtype=np.float64)
    R, C = X.shape
    F = np.zeros((s * R, s * C))
    F[:R, :C] = dctn(X, type=2, norm="ortho")
    return idctn(F, type=2, norm="ortho") * s


def bicubic_degrade(Y: np.ndarray, s: int) -> np.ndarray:
    """MATLAB ``imresize(Y, 1/s, 'bicubic')`` with antialiasing (float, not rounded)."""
    return imresize(Y, 1.0 / s, "bicubic", antialias=True)


DEGRADATIONS = {"ideal": ideal_degrade, "bicubic": bicubic_degrade}


def degrade(Y: np.ndarray, s: int, kind: str = "ideal", rounding: bool = True) -> np.ndarray:
    """HR (2-D, size multiple of s) -> LR with the named degradation."""
    X = DEGRADATIONS[kind](Y, s)
    return quantize(X) if rounding else X


# ------------------------------------------------------------------------- noise
def compound_poisson_noise(x: np.ndarray, alpha: float, sigma_d: float = 0.0, sigma_r: float = 0.0,
                           rng: np.random.Generator | None = None) -> np.ndarray:
    """Draw y = sum_{i<=N} D_i + n_r with N ~ Poisson(x / alpha), D_i ~ N(alpha, sigma_d^2)."""
    rng = np.random.default_rng(0) if rng is None else rng
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    N = rng.poisson(x / alpha).astype(np.float64)
    y = alpha * N
    if sigma_d > 0:
        y = y + sigma_d * np.sqrt(N) * rng.standard_normal(x.shape)
    if sigma_r > 0:
        y = y + sigma_r * rng.standard_normal(x.shape)
    return y


def cpp_dispersion(alpha: float, sigma_d: float = 0.0) -> float:
    """Variance-to-mean ratio of the compound Poisson part, E[D^2] / E[D]."""
    return alpha + sigma_d * sigma_d / alpha


# ------------------------------------------------------------------------- colour
def rgb_to_y(rgb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma of MATLAB ``rgb2ycbcr`` on the 0..255 scale (not rounded)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    return 16.0 + (65.481 * rgb[..., 0] + 128.553 * rgb[..., 1] + 24.966 * rgb[..., 2]) / 255.0


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    y = rgb_to_y(rgb)
    cb = 128.0 + (-37.797 * rgb[..., 0] - 74.203 * rgb[..., 1] + 112.0 * rgb[..., 2]) / 255.0
    cr = 128.0 + (112.0 * rgb[..., 0] - 93.786 * rgb[..., 1] - 18.214 * rgb[..., 2]) / 255.0
    return np.stack([y, cb, cr], axis=-1)


def ycbcr_to_rgb(ycc: np.ndarray) -> np.ndarray:
    ycc = np.asarray(ycc, dtype=np.float64)
    T = np.array([[65.481, 128.553, 24.966],
                  [-37.797, -74.203, 112.0],
                  [112.0, -93.786, -18.214]]) / 255.0
    off = np.array([16.0, 128.0, 128.0])
    return (ycc - off) @ np.linalg.inv(T).T
