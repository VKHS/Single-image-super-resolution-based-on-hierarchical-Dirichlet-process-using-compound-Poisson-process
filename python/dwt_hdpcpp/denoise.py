"""Removal of compound-Poisson (Poisson-Gaussian) noise in the learned wavelet domain, and the post-filter.

"It defines a compound Poisson process (CPP) to model the DWT coefficients ...
granting the ability to ... remove the Poisson noise of the image at the same
time during the process"; "post processing steps is also needed for
smoothening the unprocessed Gaussian and Poisson noises ... a Gaussian filter as
low pass filter" (abstract, Sect. 3).

1. **Variance stabilisation.**  For y = sum_{i<=N} D_i + n_r with
   N ~ Poisson(x / alpha), D_i ~ N(alpha, sigma_D^2), n_r ~ N(0, sigma_r^2) the
   variance is a_eff x + sigma_r^2 with the dispersion a_eff = alpha + sigma_D^2/alpha
   (``degradation.cpp_dispersion``).  The generalised Anscombe transform

        f(y) = (2 / a) sqrt(max(a y + 3/8 a^2 + sigma_r^2, 0))

   makes the noise approximately N(0, 1).
2. **Two-state shrinkage.**  Every detail sub-band of the two-level learned
   decomposition is modelled with the two-state mixture of Eq. (2): red
   (small, marginal) and blue (large, central) coefficients,

        c ~ P(red) N(0, s_red^2 + s_n^2) + P(blue) N(0, s_blue^2 + s_n^2),

   fitted by EM; the posterior mean
   E[w | c] = sum_S P(S | c) s_S^2 / (s_S^2 + s_n^2) c removes the noise.
   Only the removed part is synthesised and subtracted, so the operation does
   not depend on the learned filter bank being a perfect-reconstruction bank.
3. **Inverse transform** - the closed-form approximation of the exact unbiased
   inverse (Makitalo and Foi, IEEE TIP 2013).
4. **Post-filter** - a Gaussian low-pass of standard deviation ``sigma`` (HR
   pixels) on the output; sigma = 0 switches it off ("if sigma takes a larger
   value than it should ... we have erased the fruit of our entire process").
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from .dwt import wavedec2, waverec2

SQRT32 = float(np.sqrt(1.5))


def gat(y: np.ndarray, a: float, sigma_r: float = 0.0) -> np.ndarray:
    return (2.0 / a) * np.sqrt(np.maximum(a * np.asarray(y, dtype=np.float64) + 0.375 * a * a + sigma_r ** 2, 0.0))


def inverse_gat(D: np.ndarray, a: float, sigma_r: float = 0.0) -> np.ndarray:
    D = np.maximum(np.asarray(D, dtype=np.float64), 1e-3)
    s = sigma_r / a
    z = (0.25 * D ** 2 + 0.25 * SQRT32 / D - 1.375 / D ** 2 + 0.625 * SQRT32 / D ** 3 - 0.125 - s * s)
    return a * np.maximum(z, 0.0)


def two_state_fit(c: np.ndarray, sn2: float, iters: int = 30):
    """EM fit of the zero-mean two-state mixture to noisy coefficients -> (p_blue, s2_red, s2_blue)."""
    c2 = np.asarray(c, dtype=np.float64).ravel() ** 2
    tot = max(float(c2.mean()), sn2 * 1.01)
    p, s2r, s2b = 0.3, max(0.1 * (tot - sn2), 1e-6), max(2.0 * (tot - sn2), 1e-4)
    for _ in range(iters):
        vr, vb = s2r + sn2, s2b + sn2
        lr = np.log(1 - p) - 0.5 * np.log(vr) - 0.5 * c2 / vr
        lb = np.log(p) - 0.5 * np.log(vb) - 0.5 * c2 / vb
        m = np.maximum(lr, lb)
        rb = np.exp(lb - m) / (np.exp(lr - m) + np.exp(lb - m))
        p = float(np.clip(rb.mean(), 1e-4, 1 - 1e-4))
        s2b = max(float((rb * c2).sum() / max(rb.sum(), 1e-12)) - sn2, 1e-6)
        s2r = max(float(((1 - rb) * c2).sum() / max((1 - rb).sum(), 1e-12)) - sn2, 0.0)
        if s2r > s2b:
            s2r, s2b = s2b, s2r
            p = 1 - p
    return p, s2r, s2b


def two_state_shrink(c: np.ndarray, sn2: float) -> np.ndarray:
    """Posterior-mean estimate of the clean coefficients under the two-state model."""
    p, s2r, s2b = two_state_fit(c, sn2)
    c = np.asarray(c, dtype=np.float64)
    vr, vb = s2r + sn2, s2b + sn2
    lr = np.log(1 - p) - 0.5 * np.log(vr) - 0.5 * c * c / vr
    lb = np.log(p) - 0.5 * np.log(vb) - 0.5 * c * c / vb
    m = np.maximum(lr, lb)
    rb = np.exp(lb - m) / (np.exp(lr - m) + np.exp(lb - m))
    return (rb * s2b / vb + (1 - rb) * s2r / vr) * c


def denoise(X: np.ndarray, bank, scale: int, a: float, sigma_r: float = 0.0, levels: int = 2) -> np.ndarray:
    """Remove compound-Poisson noise from an LR image with the learned bank."""
    X = np.asarray(X, dtype=np.float64)
    R0, C0 = X.shape
    q = scale ** levels
    pr, pc = (-R0) % q, (-C0) % q
    Xp = np.pad(X, ((0, pr), (0, pc)), mode="symmetric")
    D = gat(Xp, a, sigma_r)
    coeffs = wavedec2(D, bank, scale, levels)
    removed = {"LL": np.zeros_like(coeffs["LL"])}
    gains = [float(np.sum(f * f)) for f in bank]
    for lev in range(1, levels + 1):
        removed[lev] = {}
        for (i, j), B in coeffs[lev].items():
            # white unit noise after GAT, propagated through the analysis filters
            sn2 = gains[i] * gains[j] * (gains[0] ** (2 * (lev - 1)))
            removed[lev][(i, j)] = B - two_state_shrink(B, sn2)
    Dd = D - waverec2(removed, bank, scale)
    return inverse_gat(Dd, a, sigma_r)[:R0, :C0]


def post_filter(Y: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.asarray(Y, dtype=np.float64)
    return gaussian_filter(np.asarray(Y, dtype=np.float64), sigma, mode="reflect")
