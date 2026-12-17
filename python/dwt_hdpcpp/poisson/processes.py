"""Poisson processes on the line and in the image plane (scenarios S1-S4 of docs/10).

S1  homogeneous Poisson process (HPP) of rate lambda on [0, T]
        two constructions: exponential gaps (the renewal view) and
        N ~ Poisson(lambda T) followed by N sorted uniforms (conditional uniformity);
        N(t) ~ Poisson(lambda t), gaps ~ Exp(lambda), independent increments.
S2  inhomogeneous Poisson process (IPP) of intensity lambda(t)
        thinning (Lewis and Shedler 1979): an HPP of rate lambda_max, each point
        kept with probability lambda(t) / lambda_max;
        time change: a unit-rate HPP on [0, Lambda(T)] mapped through Lambda^{-1},
        Lambda(t) = int_0^t lambda(s) ds;  N(t) ~ Poisson(Lambda(t)).
S3  spatial Poisson process / photon-limited imaging
        points in a rectangle with intensity lambda(u, v); the counts of disjoint
        pixels are independent Poisson variables with means int_pixel lambda -
        a photon-limited image is one realisation of the counts.
S4  operations that keep the Poisson property
        superposition (rates add), independent p-thinning (two independent
        processes of rates p lambda and (1 - p) lambda) and marking/colouring
        (a marked Poisson process is a Poisson process on the product space).
"""

from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------------------- S1
def hpp_gaps(rate: float, T: float, rng: np.random.Generator) -> np.ndarray:
    """Arrival times of an HPP on [0, T] by cumulating exponential gaps."""
    out, t = [], 0.0
    block = max(int(rate * T * 1.2) + 16, 16)
    while True:
        times = t + np.cumsum(rng.exponential(1.0 / rate, block))
        keep = times[times <= T]
        out.append(keep)
        if keep.size < block:
            break
        t = float(times[-1])
    return np.concatenate(out)


def hpp_uniform(rate: float, T: float, rng: np.random.Generator) -> np.ndarray:
    """Arrival times of an HPP on [0, T]: N ~ Poisson(rate T), then N sorted uniform points."""
    return np.sort(rng.uniform(0.0, T, rng.poisson(rate * T)))


def counts(times: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Number of points in every interval [edges[i], edges[i + 1])."""
    return np.histogram(times, bins=edges)[0]


def counting_path(times: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """N(t) = #{arrivals <= t} on a grid."""
    return np.searchsorted(np.sort(times), grid, side="right")


# ------------------------------------------------------------------------------- S2
def ipp_thinning(intensity, lam_max: float, T: float, rng: np.random.Generator,
                 return_candidates: bool = False):
    """IPP on [0, T] by thinning an HPP of rate lam_max >= sup intensity (Lewis and Shedler)."""
    cand = hpp_uniform(lam_max, T, rng)
    lam = np.asarray(intensity(cand), dtype=np.float64)
    if np.any(lam > lam_max * (1 + 1e-12)):
        raise ValueError("lam_max is below the intensity")
    keep = rng.random(cand.size) * lam_max < lam
    return (cand[keep], cand) if return_candidates else cand[keep]


def ipp_time_change(Lambda_inv, Lambda_T: float, rng: np.random.Generator) -> np.ndarray:
    """IPP by the time change t = Lambda^{-1}(s) of a unit-rate HPP on [0, Lambda(T)]."""
    return np.asarray(Lambda_inv(hpp_uniform(1.0, Lambda_T, rng)), dtype=np.float64)


def cumulative_intensity(intensity, T: float, n: int = 4001):
    """(grid, Lambda on the grid, Lambda^{-1} by interpolation) for a positive intensity."""
    t = np.linspace(0.0, T, n)
    lam = np.asarray(intensity(t), dtype=np.float64)
    L = np.concatenate([[0.0], np.cumsum(0.5 * (lam[1:] + lam[:-1]) * np.diff(t))])
    return t, L, (lambda s: np.interp(s, L, t))


# ------------------------------------------------------------------------------- S3
def spp_homogeneous(rate: float, width: float, height: float, rng: np.random.Generator) -> np.ndarray:
    """Points (u, v) of a homogeneous spatial Poisson process on [0, width] x [0, height]."""
    n = rng.poisson(rate * width * height)
    return np.column_stack([rng.uniform(0, width, n), rng.uniform(0, height, n)])


def spp_from_image(intensity: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Points of a spatial Poisson process whose intensity is constant on every pixel.

    ``intensity[i, j]`` is the expected number of points in pixel (i, j); the
    pixel counts are drawn first and the points placed uniformly inside the pixels.
    """
    lam = np.maximum(np.asarray(intensity, dtype=np.float64), 0.0)
    n = rng.poisson(lam)
    ii, jj = np.nonzero(n)
    reps = n[ii, jj]
    r = np.repeat(ii, reps) + rng.random(reps.sum())
    c = np.repeat(jj, reps) + rng.random(reps.sum())
    return np.column_stack([c, r])           # (x, y) = (column, row)


def photon_image(x: np.ndarray, photons_per_unit: float, rng: np.random.Generator) -> np.ndarray:
    """Photon-limited image: Poisson counts with mean ``photons_per_unit * x`` per pixel."""
    return rng.poisson(np.maximum(np.asarray(x, dtype=np.float64), 0.0) * photons_per_unit).astype(np.float64)


def pixel_counts(points: np.ndarray, shape) -> np.ndarray:
    """Counts of points (x, y) per pixel of an image of the given shape."""
    H, W = shape
    return np.histogram2d(points[:, 1], points[:, 0], bins=[np.arange(H + 1), np.arange(W + 1)])[0]


# ------------------------------------------------------------------------------- S4
def superpose(*processes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Union of point sets -> (sorted times, index of the process each point came from)."""
    times = np.concatenate(processes)
    label = np.concatenate([np.full(p.size, i) for i, p in enumerate(processes)])
    order = np.argsort(times, kind="stable")
    return times[order], label[order]


def thin(times: np.ndarray, p, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Independent thinning: keep each point with probability p (a number or a function of t)."""
    pk = p(times) if callable(p) else np.full(times.size, float(p))
    keep = rng.random(times.size) < pk
    return times[keep], times[~keep]


def colour(times: np.ndarray, probs, rng: np.random.Generator) -> np.ndarray:
    """Independent marks (colours) with probabilities ``probs`` -> one label per point."""
    probs = np.asarray(probs, dtype=np.float64)
    return rng.choice(probs.size, size=times.size, p=probs / probs.sum())
