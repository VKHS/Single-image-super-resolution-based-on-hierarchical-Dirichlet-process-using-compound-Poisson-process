"""Blind estimation of the compound Poisson noise of one image (docs/11, Sect. 11.7, Proposition 17).

Model: independent pixels with Var y = V(x) = sigma^2 + a x (compound Poisson counts of dispersion a plus read
noise), optionally + b x^2 (mixed Poisson).  Every 4 x 4 block is written in the orthonormal DCT; its coefficients
split into the block mean m, twelve *activity* coefficients and the three highest frequencies w_1, w_2, w_3
(indices (3,3), (2,3), (3,2)).

* Because sum_ij e_k(i,j)^2 = 1, E w_k^2 = sigma^2 + a sum_ij e_k(i,j)^2 x_ij + (clean w_k)^2: on a flat block it is
  V(m) exactly, for any marks;
* the transform is orthonormal, so for Gaussian noise the activity coefficients are independent of the w_k: blocks
  can be *selected* by a small activity without biasing w_k^2, and edges and textures fail the selection.

The estimator iterates (i) the variance function V(m) = z^T theta, z = (1, m[, m^2]), theta >= 0, (ii) the selection
activity / V < q-quantile of chi^2_12, and (iii) a least-squares fit of theta to the Winsorised squares
min(w^2 / V, c2) V / E min(chi^2_1, c2), which is consistent for Gaussian w and bounds the influence of the edges
that pass.  Structure that is not removed can only raise w^2: the estimate errs on the side of too much noise.

The Cramer-Rao bound of theta from the three coefficients of all blocks is (3/2 sum_i z_i z_i^T / V_i^2)^-1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import dct
from scipy.optimize import nnls
from scipy.stats import chi2

BLOCK, HIGH = 4, 5                                 # block side; noise coefficients i + j >= HIGH
NO_NOISE = (1e-3, 1e-2, 1e-5)                      # a, sigma^2 and b, all below these: an image without noise


@dataclass
class NoiseEstimate:
    a: float                     # dispersion of the compound Poisson part (grey levels)
    sigma2: float                # variance of the read noise
    b: float = 0.0               # quadratic coefficient (mixed Poisson)
    blocks: int = 0              # blocks selected in the last iteration
    share: float = 0.0           # their share of all blocks

    @property
    def sigma_r(self) -> float:
        return float(np.sqrt(self.sigma2))

    def variance(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return self.sigma2 + self.a * x + self.b * x * x


def block_statistics(X: np.ndarray, B: int = BLOCK, high: int = HIGH) -> tuple:
    """(mean (n,), activity (n,), noise coefficients (n, 3), degrees of freedom of the activity)."""
    X = np.asarray(X, dtype=np.float64)
    R, C = X.shape[0] // B, X.shape[1] // B
    P = X[:R * B, :C * B].reshape(R, B, C, B).transpose(0, 2, 1, 3)
    E = dct(np.eye(B), axis=0, norm="ortho")
    Z = np.einsum("ai,xyij,bj->xyab", E, P, E, optimize=True).reshape(-1, B, B)
    i, j = np.meshgrid(np.arange(B), np.arange(B), indexing="ij")
    H = i + j >= high
    A = ~H
    A[0, 0] = False
    return Z[:, 0, 0] / B, (Z[:, A] ** 2).sum(axis=1), Z[:, H], int(A.sum())


def _winsorised_mean(c2: float) -> float:
    """E min(chi^2_1, c2)."""
    return float(chi2.cdf(c2, 3) + c2 * chi2.sf(c2, 1))


def estimate_noise(X: np.ndarray, quadratic: bool = False, q: float = 0.5, c2: float = 4.0,
                   iters: int = 60) -> NoiseEstimate:
    """(a, sigma^2[, b]) of the noise of one image; needs neither the clean image nor a flat field.

    On an image without noise the iteration runs towards zero and stops at a value that rounding decides about, such as
    a = 1e-5.  Estimates below ``NO_NOISE``, less than the rounding of an image to grey levels, are returned as 0.
    """
    m, act, W, df = block_statistics(X)
    m = np.maximum(m, 0.0)
    Z = np.stack([np.ones_like(m), m] + ([m * m] if quadratic else []), axis=1)
    scale = np.maximum(Z.mean(axis=0), 1e-12)
    W2 = W * W
    V = np.full(m.size, max(float(np.median(W2)) / float(chi2.ppf(0.5, 1)), 1e-6))
    beta, cut = _winsorised_mean(c2), float(chi2.ppf(q, df))
    floor = min(max(30, m.size // 100), m.size)
    th, keep = np.zeros(Z.shape[1]), np.ones(m.size, dtype=bool)
    for _ in range(iters):
        r = act / V
        keep = r < cut
        if keep.sum() < floor:                                  # textured image: the least active blocks
            keep = r <= np.partition(r, floor - 1)[floor - 1]
        Zk, Vk = Z[keep] / scale, V[keep]
        t = (np.minimum(W2[keep] / Vk[:, None], c2) / beta).mean(axis=1)
        new = nnls(Zk / Vk[:, None], t)[0] / scale
        V = np.maximum(Z @ new, 1e-6)
        done = np.all(np.abs(new - th) <= 1e-6 * (np.abs(th) + 1e-9))
        th = new
        if done:
            break
    a, sigma2, b = float(th[1]), float(th[0]), float(th[2]) if quadratic else 0.0
    if a < NO_NOISE[0] and sigma2 < NO_NOISE[1] and b < NO_NOISE[2]:       # less than the rounding to grey levels
        a = sigma2 = b = 0.0
    return NoiseEstimate(a, sigma2, b, int(keep.sum()), float(keep.mean()))


def cramer_rao(means: np.ndarray, a: float, sigma2: float, b: float = 0.0, quadratic: bool = False) -> np.ndarray:
    """Lower bound of the covariance of (sigma^2, a[, b]) from three Gaussian coefficients per block of mean m."""
    x = np.asarray(means, dtype=np.float64).ravel()
    Z = np.stack([np.ones_like(x), x] + ([x * x] if quadratic else []), axis=1)
    V = sigma2 + a * x + b * x * x
    return np.linalg.inv(1.5 * (Z / V[:, None] ** 2).T @ Z)
