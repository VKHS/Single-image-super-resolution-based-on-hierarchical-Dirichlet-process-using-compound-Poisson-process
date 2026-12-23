"""Synthetic images whose generating law is known: random fields built from Poisson processes.

Every stochastic family is a stationary random field on the plane, sampled at the pixel centres, with a
**closed-form covariance** ``C(dx, dy)`` in grey levels squared.  The marks (grey values) are uniform on
``mean +- sqrt(3) sd``, so the piecewise-constant families never leave 0..255.

family     construction                                             covariance C(r) / variance
---------  -------------------------------------------------------  ---------------------------------------------
lines      Poisson line process of intensity tau (mean length per   exp(-2 tau r / pi)
           unit area); one grey value per cell
grid       Poisson processes of cuts of rate lam on both axes; one   exp(-lam (|dx| + |dy|))
           grey value per rectangle
leaves     dead leaves: discs fall one after the other and hide     g(r) / (2 g(0) - g(r))
           each other, one grey value per disc
boolean    Boolean model: a Poisson number of discs on a            (exp(theta g(r)) - 1) / (exp(theta g(0)) - 1)
           background, two grey values
shot       shot noise: Gaussian blobs of width s at Poisson         exp(-r^2 / (4 s^2))
           points with random marks (compound Poisson field)
cluster    shot noise on a Poisson cluster (Thomas) process         two-term Gaussian mixture
gauss      Gaussian field with the covariance of any other family   that covariance
           (the *twin* of the family: same spectrum, no edges)
power      Gaussian field with independent DCT coefficients and     spectrum (w0^2 + |w|^2)^(-beta/2)
           a power-law spectrum

g(r) = E |A and (A + r)| is the geometric covariogram of the random disc A.

Proofs of the covariances are in docs/12, Sect. 12.2.  ``chart`` images (zone plate, Siemens star,
slanted edge, gratings) are deterministic: their frequency content is known instead of their law.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.fft import idctn

MEAN, SD = 128.0, 160.0 / np.sqrt(12.0)            # uniform grey values on [48, 208]


# ------------------------------------------------------------------------ disc covariogram
def disc_covariogram(r: np.ndarray, R: float) -> np.ndarray:
    """|A and (A + r)| for a disc of radius R."""
    r = np.abs(np.asarray(r, dtype=np.float64))
    q = np.clip(r / (2.0 * R), 0.0, 1.0)
    return 2.0 * R * R * np.arccos(q) - 0.5 * r * np.sqrt(np.maximum(4.0 * R * R - r * r, 0.0))


def _radius_nodes(rmin: float, rmax: float, n: int = 200):
    """Nodes and weights of the radius law f(R) proportional to R^-3 on [rmin, rmax]."""
    if rmax <= rmin:
        return np.array([rmin]), np.array([1.0])
    x, w = np.polynomial.legendre.leggauss(n)
    lr = 0.5 * (np.log(rmax) + np.log(rmin)) + 0.5 * (np.log(rmax) - np.log(rmin)) * x
    R = np.exp(lr)
    p = w * R * R ** -3.0
    return R, p / p.sum()


def _draw_radius(rng, rmin, rmax, n):
    """Inverse CDF of f(R) proportional to R^-3."""
    if rmax <= rmin:
        return np.full(n, rmin)
    u = rng.random(n)
    a, b = rmin ** -2.0, rmax ** -2.0
    return (a - u * (a - b)) ** -0.5


def mean_covariogram(r: np.ndarray, rmin: float, rmax: float) -> np.ndarray:
    R, p = _radius_nodes(rmin, rmax)
    r = np.asarray(r, dtype=np.float64)
    out = np.zeros(r.shape)
    for Ri, pi in zip(R, p):
        out += pi * disc_covariogram(r, Ri)
    return out


# ------------------------------------------------------------------------ the families
@dataclass(frozen=True)
class Field:
    """A stationary random field: ``sample`` draws it, ``covariance`` is its exact second-order law."""

    family: str
    params: dict = field(default_factory=dict)
    mean: float = MEAN
    sd: float = SD

    # ---------------------------------------------------------------- exact second-order law
    def correlation(self, dx, dy) -> np.ndarray:
        dx, dy = np.broadcast_arrays(np.asarray(dx, dtype=np.float64), np.asarray(dy, dtype=np.float64))
        r = np.hypot(dx, dy)
        p, f = self.params, self.family
        if f == "lines":
            return np.exp(-2.0 * p["tau"] * r / np.pi)
        if f == "grid":
            return np.exp(-p["lam"] * (np.abs(dx) + np.abs(dy)))
        if f == "leaves":
            g0 = float(mean_covariogram(np.zeros(1), p["rmin"], p["rmax"])[0])
            g = _radial(r, lambda q: mean_covariogram(q, p["rmin"], p["rmax"]))
            return g / (2.0 * g0 - g)
        if f == "boolean":
            th = p["theta"]
            g0 = float(mean_covariogram(np.zeros(1), p["rmin"], p["rmax"])[0])
            g = _radial(r, lambda q: mean_covariogram(q, p["rmin"], p["rmax"]))
            return np.expm1(th * g) / np.expm1(th * g0)
        if f == "shot":
            return np.exp(-r * r / (4.0 * p["s"] ** 2))
        if f == "cluster":
            a, b = _cluster_terms(p)
            s2, t2 = p["s"] ** 2, p["s"] ** 2 + p["spread"] ** 2
            return (a * np.exp(-r * r / (4.0 * s2)) + b * np.exp(-r * r / (4.0 * t2))) / (a + b)
        if f == "gauss":
            return Field(p["twin"], p["twin_params"]).correlation(dx, dy)
        raise ValueError(f"no closed-form covariance on the plane for family {f!r}")

    def covariance(self, dx, dy) -> np.ndarray:
        """C(dx, dy) in grey levels squared."""
        return self.sd ** 2 * self.correlation(dx, dy)

    # ---------------------------------------------------------------- simulation
    def sample(self, shape, rng: np.random.Generator) -> np.ndarray:
        """One realisation at the pixel centres (float grey levels, not rounded)."""
        return _SAMPLERS[self.family](self, tuple(shape), rng)

    @property
    def law(self) -> str:
        return LAWS[self.family]


LAWS = {
    "lines": "Poisson line mosaic, one uniform grey value per cell",
    "grid": "Poisson grid mosaic (Poisson cuts on both axes), one uniform grey value per rectangle",
    "leaves": "dead leaves with discs of radius density R^-3, one uniform grey value per disc",
    "boolean": "Boolean model of discs, two grey values",
    "shot": "shot noise: Gaussian blobs with uniform marks at Poisson points",
    "cluster": "shot noise on a Thomas cluster process",
    "gauss": "Gaussian field with the covariance of another family",
    "power": "Gaussian field with independent DCT coefficients, power-law spectrum",
}


def _radial(r: np.ndarray, fn) -> np.ndarray:
    """Evaluate a radial function on an array of distances through its distinct values."""
    u, inv = np.unique(np.round(r, 9), return_inverse=True)
    return fn(u)[inv].reshape(r.shape)


def _marks(field_: Field, n: int, rng) -> np.ndarray:
    return field_.mean + field_.sd * np.sqrt(3.0) * (2.0 * rng.random(n) - 1.0)


def _label_values(key: np.ndarray, field_: Field, rng) -> np.ndarray:
    _, inv = np.unique(key, return_inverse=True)
    return _marks(field_, int(inv.max()) + 1, rng)[inv].reshape(key.shape)


def _sample_lines(f: Field, shape, rng) -> np.ndarray:
    H, W = shape
    R = 0.5 * np.hypot(H - 1, W - 1) + 1.0
    n = rng.poisson(f.params["tau"] / np.pi * 2.0 * np.pi * R)       # lines hitting the disc: tau/pi * perimeter
    y, x = np.mgrid[0:H, 0:W]
    y, x = y - 0.5 * (H - 1), x - 0.5 * (W - 1)
    th, p = rng.uniform(0.0, np.pi, n), rng.uniform(-R, R, n)
    keys = rng.integers(1, 1 << 63, size=n, dtype=np.uint64)
    key = np.zeros(shape, dtype=np.uint64)
    for t, q, k in zip(th, p, keys):
        key[x * np.cos(t) + y * np.sin(t) > q] ^= k
    return _label_values(key, f, rng)


def _sample_grid(f: Field, shape, rng) -> np.ndarray:
    H, W = shape
    lab = []
    for n in (H, W):
        cuts = np.sort(rng.uniform(0.0, n - 1.0, rng.poisson(f.params["lam"] * (n - 1.0))))
        lab.append(np.searchsorted(cuts, np.arange(n)))
    v = _marks(f, (lab[0].max() + 1) * (lab[1].max() + 1), rng).reshape(lab[0].max() + 1, -1)
    return v[np.ix_(lab[0], lab[1])]


def _sample_leaves(f: Field, shape, rng) -> np.ndarray:
    """Perfect simulation: leaves in reversed time (the first one to reach a pixel is visible)."""
    H, W = shape
    a, b = f.params["rmin"], f.params["rmax"]
    out = np.zeros(shape)
    todo = np.ones(shape, dtype=bool)
    left = H * W
    # a leaf of radius R hits the window extended by R: draw centres in the largest extension, keep all
    block = 4096
    while left:
        R = _draw_radius(rng, a, b, block)
        cy, cx = rng.uniform(-b, H - 1 + b, block), rng.uniform(-b, W - 1 + b, block)
        v = _marks(f, block, rng)
        for Ri, yi, xi, vi in zip(R, cy, cx, v):
            y0, y1 = max(int(np.ceil(yi - Ri)), 0), min(int(np.floor(yi + Ri)), H - 1)
            x0, x1 = max(int(np.ceil(xi - Ri)), 0), min(int(np.floor(xi + Ri)), W - 1)
            if y0 > y1 or x0 > x1:
                continue
            t = todo[y0:y1 + 1, x0:x1 + 1]
            if not t.any():
                continue
            yy = np.arange(y0, y1 + 1)[:, None] - yi
            xx = np.arange(x0, x1 + 1)[None, :] - xi
            hit = t & (yy * yy + xx * xx <= Ri * Ri)
            k = int(hit.sum())
            if k:
                out[y0:y1 + 1, x0:x1 + 1][hit] = vi
                t[hit] = False
                left -= k
                if not left:
                    break
    return out


def _sample_boolean(f: Field, shape, rng) -> np.ndarray:
    H, W = shape
    a, b, th = f.params["rmin"], f.params["rmax"], f.params["theta"]
    n = rng.poisson(th * (H - 1 + 2 * b) * (W - 1 + 2 * b))
    R = _draw_radius(rng, a, b, n)
    cy, cx = rng.uniform(-b, H - 1 + b, n), rng.uniform(-b, W - 1 + b, n)
    cov = np.zeros(shape, dtype=bool)
    for Ri, yi, xi in zip(R, cy, cx):
        y0, y1 = max(int(np.ceil(yi - Ri)), 0), min(int(np.floor(yi + Ri)), H - 1)
        x0, x1 = max(int(np.ceil(xi - Ri)), 0), min(int(np.floor(xi + Ri)), W - 1)
        if y0 > y1 or x0 > x1:
            continue
        yy = np.arange(y0, y1 + 1)[:, None] - yi
        xx = np.arange(x0, x1 + 1)[None, :] - xi
        cov[y0:y1 + 1, x0:x1 + 1] |= yy * yy + xx * xx <= Ri * Ri
    p = boolean_coverage(f.params)
    lo, hi = f.mean - f.sd * np.sqrt(p / (1 - p)), f.mean + f.sd * np.sqrt((1 - p) / p)
    return np.where(cov, hi, lo)                                   # mean and variance are exactly mean, sd^2


def boolean_coverage(p: dict) -> float:
    """P(a point is covered) = 1 - exp(-theta E|A|)."""
    return float(-np.expm1(-p["theta"] * mean_covariogram(np.zeros(1), p["rmin"], p["rmax"])[0]))


def _blobs(shape, y, x, amp, s) -> np.ndarray:
    H, W = shape
    out = np.zeros(shape)
    rad = 6.0 * s
    for yi, xi, a in zip(y, x, amp):
        y0, y1 = max(int(np.ceil(yi - rad)), 0), min(int(np.floor(yi + rad)), H - 1)
        x0, x1 = max(int(np.ceil(xi - rad)), 0), min(int(np.floor(xi + rad)), W - 1)
        if y0 > y1 or x0 > x1:
            continue
        gy = np.exp(-0.5 * ((np.arange(y0, y1 + 1) - yi) / s) ** 2)
        gx = np.exp(-0.5 * ((np.arange(x0, x1 + 1) - xi) / s) ** 2)
        out[y0:y1 + 1, x0:x1 + 1] += a * np.outer(gy, gx)
    return out


def _sample_shot(f: Field, shape, rng) -> np.ndarray:
    """X = mean + sum_i D_i h(. - x_i), D uniform on +-d with E D^2 = d^2 / 3, h a Gaussian blob."""
    H, W = shape
    s, th = f.params["s"], f.params["theta"]
    pad = 6.0 * s
    n = rng.poisson(th * (H - 1 + 2 * pad) * (W - 1 + 2 * pad))
    d = f.sd / np.sqrt(th * np.pi * s * s / 3.0)                     # Var X = theta E D^2 pi s^2
    return f.mean + _blobs(shape, rng.uniform(-pad, H - 1 + pad, n), rng.uniform(-pad, W - 1 + pad, n),
                           d * (2.0 * rng.random(n) - 1.0), s)


def _cluster_terms(p: dict):
    """(a, b): variance shares of the two Gaussian terms for unit marks uniform on [0, 1]."""
    th = p["kappa"] * p["mu"]
    m1, m2 = 0.5, 1.0 / 3.0
    s2 = p["s"] ** 2
    a = th * m2 * np.pi * s2
    b = p["kappa"] * p["mu"] ** 2 * m1 ** 2 * (2.0 * np.pi * s2) ** 2 / (4.0 * np.pi * (s2 + p["spread"] ** 2))
    return a, b


def _sample_cluster(f: Field, shape, rng) -> np.ndarray:
    H, W = shape
    p = f.params
    pad = 6.0 * p["s"] + 6.0 * p["spread"]
    n = rng.poisson(p["kappa"] * (H - 1 + 2 * pad) * (W - 1 + 2 * pad))
    py, px = rng.uniform(-pad, H - 1 + pad, n), rng.uniform(-pad, W - 1 + pad, n)
    k = rng.poisson(p["mu"], n)
    y = np.repeat(py, k) + p["spread"] * rng.standard_normal(k.sum())
    x = np.repeat(px, k) + p["spread"] * rng.standard_normal(k.sum())
    a, b = _cluster_terms(p)
    g = f.sd / np.sqrt(a + b)
    m = p["kappa"] * p["mu"] * 0.5 * 2.0 * np.pi * p["s"] ** 2
    return f.mean + g * (_blobs(shape, y, x, rng.random(y.size), p["s"]) - m)


def _sample_gauss(f: Field, shape, rng) -> np.ndarray:
    """Exact simulation by circulant embedding on a torus of at least twice the size."""
    H, W = shape
    twin = Field(f.params["twin"], f.params["twin_params"])
    for grow in (2, 3, 4, 6, 8):
        N1, N2 = grow * H, grow * W
        d1 = np.minimum(np.arange(N1), N1 - np.arange(N1))[:, None]
        d2 = np.minimum(np.arange(N2), N2 - np.arange(N2))[None, :]
        lam = np.real(np.fft.fft2(twin.correlation(d2, d1)))
        if lam.min() > -1e-9 * lam.max():
            break
    neg = float(-np.minimum(lam, 0.0).sum() / lam.sum())             # share of clipped eigenvalues
    if neg > 1e-4:
        raise ValueError(f"circulant embedding of {f.params['twin']} clips {neg:.2e} of the spectrum")
    e = rng.standard_normal((N1, N2)) + 1j * rng.standard_normal((N1, N2))
    x = np.fft.fft2(np.sqrt(np.maximum(lam, 0.0) / (N1 * N2)) * e)
    return f.mean + f.sd * np.real(x[:H, :W])


def power_spectrum(shape, beta: float, w0: float) -> np.ndarray:
    """Variance of every orthonormal DCT-II coefficient, (w0^2 + |w|^2)^(-beta/2), mean pixel variance 1."""
    w1 = np.pi * np.arange(shape[0]) / shape[0]
    w2 = np.pi * np.arange(shape[1]) / shape[1]
    S = (w0 ** 2 + w1[:, None] ** 2 + w2[None, :] ** 2) ** (-0.5 * beta)
    S[0, 0] = 0.0
    return S * (shape[0] * shape[1] / S.sum())


def _sample_power(f: Field, shape, rng) -> np.ndarray:
    S = power_spectrum(shape, f.params["beta"], f.params["w0"])
    return f.mean + f.sd * idctn(np.sqrt(S) * rng.standard_normal(shape), norm="ortho")


_SAMPLERS = {"lines": _sample_lines, "grid": _sample_grid, "leaves": _sample_leaves, "boolean": _sample_boolean,
             "shot": _sample_shot, "cluster": _sample_cluster, "gauss": _sample_gauss, "power": _sample_power}


def twin(f: Field) -> Field:
    """The Gaussian field with exactly the mean and covariance of ``f``."""
    return Field("gauss", {"twin": f.family, "twin_params": dict(f.params)}, f.mean, f.sd)


# ------------------------------------------------------------------------ deterministic charts
def zone_plate(n: int, fmax: float = 0.5) -> np.ndarray:
    """cos(phase) whose local frequency rises linearly with the radius to fmax cycles / pixel in the corners."""
    y, x = np.mgrid[0:n, 0:n] - 0.5 * (n - 1)
    return MEAN + 80.0 * np.cos(np.sqrt(2.0) * np.pi * fmax * (x * x + y * y) / n)


def siemens_star(n: int, spokes: int = 36) -> np.ndarray:
    y, x = np.mgrid[0:n, 0:n] - 0.5 * (n - 1)
    return MEAN + 80.0 * np.sign(np.cos(spokes * np.arctan2(y, x)) + 1e-12)


def slanted_edge(n: int, angle: float = 5.0) -> np.ndarray:
    """Straight edge at ``angle`` degrees from the vertical (edge-response target)."""
    y, x = np.mgrid[0:n, 0:n] - 0.5 * (n - 1)
    a = np.deg2rad(angle)
    return np.where(x * np.cos(a) + y * np.sin(a) > 0, 192.0, 64.0)


def gratings(n: int, freqs=(0.10, 0.18, 0.22, 0.24, 0.26, 0.30)) -> np.ndarray:
    """Horizontal strips of sinusoids of known frequency (cycles per pixel), around the x2 band edge 0.25."""
    out = np.empty((n, n))
    edges = np.linspace(0, n, len(freqs) + 1).astype(int)
    x = np.arange(n)
    for a, b, f in zip(edges[:-1], edges[1:], freqs):
        out[a:b] = MEAN + 80.0 * np.cos(2.0 * np.pi * f * (x + 0.5))
    return out


CHARTS = {"zone_plate": zone_plate, "siemens_star": siemens_star, "slanted_edge": slanted_edge, "gratings": gratings}
